"""QLoRA fine-tuning of PaliGemma 2 (3b-pt-448) for house-interior defect detection.

    python train.py --epochs 5 --bs 2 --accum 4 --lr 2e-4 --gc --out output/lora

Everything printed to the console (including library warnings and progress bars) is also written
to ``--log`` (default ``output/train.log``). At the end of every epoch the adapter is saved to
``<out>/epoch<N>``; the final adapter is also saved to ``<out>``.

The base model is loaded in 4-bit NF4 and frozen. LoRA adapters are added to the attention and MLP
projections of the language model only; the vision tower and projector stay frozen in bfloat16.

The training data folder (default ``train/``) holds ``train.jsonl`` and the images it points to.
Each line is ``{"image": "images/x.jpg", "prefix": "detect a ; b ; ...", "suffix": "<loc..>... a ; ..."}``.
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch
from PIL import Image
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import (BitsAndBytesConfig, PaliGemmaForConditionalGeneration,
                          PaliGemmaProcessor)

MODEL_ID = "google/paligemma2-3b-pt-448"
SEED = 0
WARMUP_STEPS = 100      # micro-steps of linear warm-up
GRAD_CLIP = 1.0
LOG_EVERY = 50
LORA_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"


class Tee:
    """Writes to a console stream and to a log file at the same time."""

    def __init__(self, stream, fh):
        self.stream, self.fh = stream, fh

    def write(self, s):
        self.stream.write(s)
        self.fh.write(s)
        return len(s)

    def flush(self):
        self.stream.flush()
        self.fh.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def start_log(path):
    """Copy stdout and stderr into ``path`` (overwritten) for the rest of the run."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fh = open(path, "w", encoding="utf-8")
    sys.stdout = Tee(sys.stdout, fh)
    sys.stderr = Tee(sys.stderr, fh)


class JsonlDataset(Dataset):
    """Rows of ``<root>/<name>``; yields (RGB image, prefix, suffix)."""

    def __init__(self, root, name):
        self.root = root
        with open(os.path.join(root, name), encoding="utf-8") as f:
            self.rows = [json.loads(line) for line in f if line.strip()]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        image = Image.open(os.path.join(self.root, r["image"])).convert("RGB")
        return image, r["prefix"], r["suffix"]


def load_model():
    """PaliGemma 2 in 4-bit NF4 on GPU 0. Vision tower, projector and lm_head are not quantised
    (lm_head must stay in the skip list: it is tied to the input embeddings)."""
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_skip_modules=["vision_tower", "multi_modal_projector", "lm_head"],
    )
    return PaliGemmaForConditionalGeneration.from_pretrained(
        MODEL_ID, quantization_config=bnb, torch_dtype=torch.bfloat16, device_map={"": 0})


def add_lora(model, rank):
    for p in model.parameters():
        p.requires_grad_(False)
    cfg = LoraConfig(r=rank, lora_alpha=rank * 2, lora_dropout=0.05,
                     target_modules=LORA_TARGETS, task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    return model


def make_collate(processor):
    def collate(batch):
        images, prefixes, suffixes = zip(*batch)
        return processor(text=["<image>" + p for p in prefixes], images=list(images),
                         suffix=list(suffixes), return_tensors="pt", padding="longest")
    return collate


def answer_loss(core, batch):
    """Cross-entropy on the answer tokens only.

    The backbone runs on the whole sequence, but only positions whose next token is part of the
    answer are projected to the 257k-token vocabulary; projecting all ~1,100 positions does not fit
    in 6 GB. ``token_type_ids`` and ``labels`` must both be in ``batch``: they are what make the
    answer part of the attention mask causal, so the model cannot read the tokens it predicts.
    """
    labels = batch["labels"]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = core.model(**batch).last_hidden_state[:, :-1]
        target = labels[:, 1:]
        keep = target != -100
        logits = core.lm_head(hidden[keep])
    return torch.nn.functional.cross_entropy(logits.float(), target[keep])


def accumulation_size(step, total, accum):
    """Number of micro-steps in the optimiser step that micro-step ``step`` (1-based) belongs to;
    the last group is shorter when ``total`` is not a multiple of ``accum``."""
    group_start = (step - 1) // accum * accum
    return min(accum, total - group_start)


def lr_at(step, total, peak, warmup=WARMUP_STEPS):
    """Learning rate after ``step`` of ``total`` micro-steps: linear warm-up to ``peak`` over the
    first ``warmup`` micro-steps, then cosine decay to 0 at ``total``."""
    warmup = min(warmup, total)
    if step < warmup:
        return peak * step / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return peak * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train_dir", default="train", help="folder with train.jsonl and its images")
    ap.add_argument("--epochs", type=float, default=5)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max_steps", type=int, default=0, help="debug: stop after N micro-steps")
    ap.add_argument("--save_every", type=int, default=0,
                    help="also save <out>/checkpoint-<step> every N micro-steps (0: off)")
    ap.add_argument("--out", default="output/lora")
    ap.add_argument("--log", default="output/train.log", help="log file (stdout + stderr)")
    ap.add_argument("--gc", action="store_true", help="gradient checkpointing")
    return ap.parse_args()


def main():
    args = parse_args()
    start_log(args.log)
    torch.manual_seed(SEED)
    random.seed(SEED)

    processor = PaliGemmaProcessor.from_pretrained(MODEL_ID)
    model = add_lora(load_model(), args.rank)
    core = model.base_model.model
    if args.gc:
        core.model.language_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})

    ds = JsonlDataset(args.train_dir, "train.jsonl")
    dl = DataLoader(ds, batch_size=args.bs, shuffle=True, collate_fn=make_collate(processor),
                    num_workers=0)

    params = [p for p in model.parameters() if p.requires_grad]
    total_micro = int(len(dl) * args.epochs)
    if args.max_steps:
        total_micro = min(total_micro, args.max_steps)
    total_opt = math.ceil(total_micro / args.accum)
    # The learning rate follows the micro-step count: it is set after every micro-step and used
    # by the next optimiser step.
    opt = torch.optim.AdamW(params, lr=lr_at(0, total_micro, args.lr), weight_decay=0.0)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "train_args.json"), "w", encoding="utf-8") as fh:
        json.dump({**vars(args), "model_id": MODEL_ID, "seed": SEED, "train_images": len(ds),
                   "micro_steps": total_micro, "optimizer_steps": total_opt,
                   "warmup_micro_steps": min(WARMUP_STEPS, total_micro)}, fh, indent=1)

    model.train()
    step, t0, running = 0, time.time(), 0.0
    while step < total_micro:
        for batch in dl:
            batch = {k: v.to(0) for k, v in batch.items()}
            batch["pixel_values"] = batch["pixel_values"].to(torch.bfloat16)

            loss = answer_loss(core, batch)
            (loss / accumulation_size(step + 1, total_micro, args.accum)).backward()
            running += loss.item()
            step += 1

            if step % args.accum == 0 or step == total_micro:
                torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
                opt.step()
                opt.zero_grad(set_to_none=True)
            lr = lr_at(step, total_micro, args.lr)
            for group in opt.param_groups:
                group["lr"] = lr

            if step % LOG_EVERY == 0 or step == total_micro:
                n = LOG_EVERY if step % LOG_EVERY == 0 else step % LOG_EVERY
                elapsed = time.time() - t0
                print(f"step {step}/{total_micro} ep {step / len(dl):.2f} loss {running / n:.4f} "
                      f"lr {lr:.2e} {elapsed / step:.2f}s/it "
                      f"eta {(total_micro - step) * elapsed / step / 60:.0f}m "
                      f"vram {torch.cuda.max_memory_allocated() / 2**30:.2f}G", flush=True)
                running = 0.0

            if step % len(dl) == 0:
                epoch_dir = f"{args.out}/epoch{step // len(dl)}"
                model.save_pretrained(epoch_dir)
                print(f"epoch {step // len(dl)} done -> saved {epoch_dir}", flush=True)
            if args.save_every and step % args.save_every == 0 and step < total_micro:
                model.save_pretrained(os.path.join(args.out, f"checkpoint-{step}"))
            if step >= total_micro:
                break

    model.save_pretrained(args.out)
    if step % len(dl) != 0:  # run ended mid-epoch: no "epoch N done" line was printed for it
        print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
