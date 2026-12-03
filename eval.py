"""Evaluate the fine-tuned PaliGemma 2 LoRA adapter.

    python eval.py --adapter output/lora --data test_new --out output/test_new_results.json
    python eval.py --rescore output/test_new_results.json --out output/test_new_results.json

``--rescore`` recomputes the metrics from the predictions stored in a results file, without loading
the model.

Metrics
    class accuracy        the set of classes predicted for an image equals the labelled set
    fully correct         every labelled box found and no extra box (right class, IoU >= 0.5)
    box recall/precision  one-to-one same-class matching at IoU >= 0.5
    per class "accuracy"  share of images containing the class in which the class was predicted
    per class "precision" share of images where the class was predicted that contain it

Extended metrics (see "metric_notes" in the output)
    box F1 @IoU0.3, box metrics with same-class fragments merged, surface-agnostic defect type,
    region IoU (union of GT boxes vs union of predicted boxes, per image and class) and GT coverage.

Output: {"<tag>": true, "summary": {original_metrics_reproduced, extended_metrics, per_class,
defect_free_images, defect_free_false_alarm, metric_notes}, "records": [...]} where every record
also carries matched_iou50, gt_boxes, pred_boxes, best_iou_per_gt and error_cause.
"""
import argparse
import hashlib
import json
import os
import re
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BOX = re.compile(r"<loc(\d{4})><loc(\d{4})><loc(\d{4})><loc(\d{4})>\s*([^;<]+)")
FULL_IMAGE = [0, 0, 1023, 1023]
IOU_THRESHOLD = 0.5
LOOSE_IOU_THRESHOLD = 0.3
MERGE_GAP = 20          # same-class boxes this close (in 0..1023 units) count as one region
GRID = 1024
SURFACES = ("floor tile", "ceiling", "window", "door", "wall")
METRIC_NOTES = {
    "box_*_iou50": "Class-aware one-to-one greedy matching, IoU>=0.5.",
    "box_f1_iou30": "Same matching at IoU>=0.3, commonly used for thin / irregular defects.",
    "box_*_fragments_merged": "Same-class boxes that overlap or lie within 20/1024 of each other are merged "
                              "into one enclosing box, identically on GT and predictions.",
    "*_surface_agnostic": "Label reduced to defect type (e.g. 'wall discoloration' -> 'discoloration').",
    "mean_region_iou": "Per image and class: IoU between the union of GT boxes and the union of predicted boxes.",
    "mean_gt_coverage": "Fraction of GT area covered by same-class predictions.",
}


# ---------------------------------------------------------------- parsing and matching

def parse(text):
    """Model text -> list of (label, [y1, x1, y2, x2]) in 0..1023 location units."""
    return [(m.group(5).strip(), [int(m.group(i)) for i in range(1, 5)]) for m in BOX.finditer(text)]


def iou(a, b):
    ih = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iw = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ih * iw
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(gt, pred, thr=IOU_THRESHOLD):
    """Greedy one-to-one same-class matching by decreasing IoU.
    Returns (matched gt indices, matched prediction indices)."""
    pairs = sorted(((iou(gb, pb), i, k) for i, (gl, gb) in enumerate(gt)
                    for k, (pl, pb) in enumerate(pred) if pl == gl), reverse=True)
    mg, mp = set(), set()
    for v, i, k in pairs:
        if v < thr:
            break
        if i not in mg and k not in mp:
            mg.add(i)
            mp.add(k)
    return mg, mp


# ---------------------------------------------------------------- scoring

def pct(a, b):
    return 100.0 * a / b if b else None


def f1(r, p):
    if r is None or p is None:
        return None
    return 2 * r * p / (r + p) if r + p else 0.0


def defect_type(label):
    """'floor tile crack' -> 'crack', 'wall discoloration' -> 'discoloration'."""
    for s in SURFACES:
        if label.startswith(s + " "):
            return label[len(s) + 1:]
    return label


def merge_fragments(boxes, gap=MERGE_GAP):
    """Merge same-class boxes that overlap or lie within `gap` of each other into enclosing boxes."""
    out = [(l, list(b)) for l, b in boxes]
    changed = True
    while changed:
        changed = False
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                (li, a), (lj, b) = out[i], out[j]
                if li != lj:
                    continue
                if (max(a[0], b[0]) - min(a[2], b[2]) <= gap and max(a[1], b[1]) - min(a[3], b[3]) <= gap):
                    out[i] = (li, [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])])
                    del out[j]
                    changed = True
                    break
            if changed:
                break
    return out


def mask(boxes):
    m = np.zeros((GRID, GRID), bool)
    for y1, x1, y2, x2 in boxes:
        m[y1:y2, x1:x2] = True
    return m


def best_iou_per_gt(g, p):
    return [round(max((iou(gb, pb) for pl, pb in p if pl == gl), default=0), 3) for gl, gb in g]


def error_cause(g, p, n_matched):
    if n_matched == len(g) == len(p):
        return "fully correct"
    if any(b == FULL_IMAGE for _, b in p):
        return "whole-image box"
    if {l for l, _ in g} != {l for l, _ in p}:
        return "wrong class"
    if len(p) < len(g):
        return "fewer boxes than GT (fragments merged / missed)"
    if len(p) > len(g):
        return "extra boxes"
    return "box misplaced"


class BoxCounter:
    """Per-class counts of labelled boxes found and predicted boxes that are correct."""

    def __init__(self):
        self.gt, self.gt_ok = defaultdict(int), defaultdict(int)
        self.pr, self.pr_ok = defaultdict(int), defaultdict(int)

    def add(self, g, p, thr):
        mg, mp = match(g, p, thr)
        for i, (gl, _) in enumerate(g):
            self.gt[gl] += 1
            self.gt_ok[gl] += i in mg
        for k, (pl, _) in enumerate(p):
            self.pr[pl] += 1
            self.pr_ok[pl] += k in mp
        return mg, mp

    def rpf(self, c=None):
        tot = lambda d: d[c] if c is not None else sum(d.values())
        r, p = pct(tot(self.gt_ok), tot(self.gt)), pct(tot(self.pr_ok), tot(self.pr))
        return r, p, f1(r, p)


def score(records, classes):
    img_tot, img_ok = defaultdict(int), defaultdict(int)      # class labelled -> class predicted
    pimg_tot, pimg_ok = defaultdict(int), defaultdict(int)    # class predicted -> class labelled
    full_ok = defaultdict(int)                                # images with the class, fully correct
    b50, b30, bmerged, bsurf = BoxCounter(), BoxCounter(), BoxCounter(), BoxCounter()
    region_iou, coverage = defaultdict(list), []
    exact = full = type_exact = 0
    full_image_preds = 0
    negatives = negative_alarms = 0

    for r in records:
        g, p = parse(r["gt"]), parse(r["pred"])
        gset, pset = {l for l, _ in g}, {l for l, _ in p}
        exact += gset == pset
        mg, mp = b50.add(g, p, IOU_THRESHOLD)
        b30.add(g, p, LOOSE_IOU_THRESHOLD)
        bmerged.add(merge_fragments(g), merge_fragments(p), IOU_THRESHOLD)
        gs, ps = [(defect_type(l), b) for l, b in g], [(defect_type(l), b) for l, b in p]
        bsurf.add(gs, ps, IOU_THRESHOLD)
        type_exact += {l for l, _ in gs} == {l for l, _ in ps}
        ok = len(mg) == len(g) == len(p)
        full += ok
        full_image_preds += any(b == FULL_IMAGE for _, b in p)
        if not g:
            negatives += 1
            negative_alarms += bool(p)
        for c in gset:
            img_tot[c] += 1
            img_ok[c] += c in pset
            full_ok[c] += ok
            gm, pm = mask([b for l, b in g if l == c]), mask([b for l, b in p if l == c])
            inter, union, area = (gm & pm).sum(), (gm | pm).sum(), gm.sum()
            region_iou[c].append(inter / union if union else 0.0)
            if area:
                coverage.append(inter / area)
        for c in pset:
            pimg_tot[c] += 1
            pimg_ok[c] += c in gset
        r.update({"matched_iou50": len(mg), "gt_boxes": len(g), "pred_boxes": len(p),
                  "best_iou_per_gt": best_iou_per_gt(g, p), "error_cause": error_cause(g, p, len(mg))})

    rec, prec, f = b50.rpf()
    mrec, mprec, mf = bmerged.rpf()
    all_regions = [v for c in region_iou for v in region_iou[c]]
    mean = lambda xs: 100.0 * float(np.mean(xs)) if xs else None
    per_class = {}
    for c in classes:
        cr, cp, cf = b50.rpf(c)
        per_class[c] = {"images": img_tot[c],
                        "accuracy": pct(img_ok[c], img_tot[c]),
                        "precision": pct(pimg_ok[c], pimg_tot[c]),
                        "fully_correct": pct(full_ok[c], img_tot[c]),
                        "boxes": b50.gt[c],
                        "box_recall_iou50": cr,
                        "box_precision_iou50": cp,
                        "box_f1_iou50": cf,
                        "box_f1_iou30": b30.rpf(c)[2],
                        "box_f1_iou50_fragments_merged": bmerged.rpf(c)[2],
                        "region_iou": mean(region_iou[c])}
    summary = {
        "original_metrics_reproduced": {
            "images": len(records),
            "overall_accuracy": pct(exact, len(records)),
            "overall_fully_correct": pct(full, len(records)),
            "overall_box_recall_iou50": rec,
            "overall_box_precision_iou50": prec,
            "overall_box_f1_iou50": f,
            "images_with_full_image_box": full_image_preds,
            "defect_free_images": negatives,
            "defect_free_false_alarm": pct(negative_alarms, negatives),
        },
        "extended_metrics": {
            "overall_box_recall_iou30": b30.rpf()[0],
            "overall_box_precision_iou30": b30.rpf()[1],
            "overall_box_f1_iou30": b30.rpf()[2],
            "box_f1_iou50_fragments_merged": mf,
            "box_recall_iou50_fragments_merged": mrec,
            "box_precision_iou50_fragments_merged": mprec,
            "defect_type_accuracy_surface_agnostic": pct(type_exact, len(records)),
            "box_f1_iou50_surface_agnostic": bsurf.rpf()[2],
            "mean_region_iou": mean(all_regions),
            "mean_gt_coverage": mean(coverage),
        },
        "per_class": per_class,
        "defect_free_images": negatives,
        "defect_free_false_alarm": pct(negative_alarms, negatives),
        "metric_notes": METRIC_NOTES,
    }
    return summary, exact


# ---------------------------------------------------------------- train/test separation

def source_id(path):
    """Roboflow exports name copies of one photo '<source>.rf.<hash>.jpg': keep '<source>'."""
    return os.path.basename(path).split(".rf.")[0]


def video_id(path):
    """'IMG_0745_f000123_b0_c0.jpg' -> 'IMG_0745'; None for images that are not video frames."""
    m = re.match(r"(.+?)_f\d+", os.path.basename(path))
    return m.group(1) if m else None


def jsonl_images(folder, name):
    with open(os.path.join(folder, name), encoding="utf-8") as fh:
        return [json.loads(line)["image"] for line in fh if line.strip()]


def check_overlap(test_dir, train_dir):
    """Stop if a test image shares a file name, file bytes, source photo or source video with a
    training image."""
    if not os.path.exists(os.path.join(train_dir, "train.jsonl")):
        raise SystemExit(f"{train_dir}/train.jsonl not found: pass --train, or --allow_overlap")
    md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
    train = jsonl_images(train_dir, "train.jsonl")
    names = {os.path.basename(p) for p in train}
    sources = {source_id(p) for p in train}
    videos = {video_id(p) for p in train} - {None}
    sums = {md5(os.path.join(train_dir, p)) for p in train}
    test = jsonl_images(test_dir, "test.jsonl")
    bad = [p for p in test
           if os.path.basename(p) in names or source_id(p) in sources or video_id(p) in videos
           or md5(os.path.join(test_dir, p)) in sums]
    if bad:
        raise SystemExit(f"{len(bad)}/{len(test)} test images share a photo or video with {train_dir}/ "
                         f"(e.g. {bad[0]}). Rebuild the test set, or pass --allow_overlap.")
    print(f"overlap check passed: {len(test)} test images, none shares a photo or video with {train_dir}/",
          flush=True)


# ---------------------------------------------------------------- inference

def predict(args):
    import torch
    from peft import PeftModel
    from transformers import PaliGemmaProcessor
    from train import MODEL_ID, JsonlDataset, load_model

    if not args.allow_overlap:
        check_overlap(args.data, args.train)
    processor = PaliGemmaProcessor.from_pretrained(MODEL_ID)
    model = load_model()
    if args.adapter and args.adapter != "none":
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    ds = JsonlDataset(args.data, "test.jsonl")
    n = min(len(ds), args.limit) if args.limit else len(ds)
    records = []
    for s in range(0, n, args.bs):
        images, prefixes, suffixes = zip(*(ds[i] for i in range(s, min(s + args.bs, n))))
        inp = processor(text=["<image>" + p for p in prefixes], images=list(images),
                        return_tensors="pt", padding="longest").to(0)
        if not bool(inp["attention_mask"].all()):
            raise SystemExit("prompts in a batch have different lengths; run with --bs 1")
        inp["pixel_values"] = inp["pixel_values"].to(torch.bfloat16)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate(**inp, max_new_tokens=args.max_new_tokens, do_sample=False)
        texts = processor.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        for j, (gt, pred) in enumerate(zip(suffixes, texts)):
            records.append({"image": ds.rows[s + j]["image"], "gt": gt, "pred": pred.strip()})
        print(f"{min(s + args.bs, n)}/{n}", flush=True)
    return records


# ---------------------------------------------------------------- report

def fmt(v, width, suffix="%"):
    return f"{v:{width - len(suffix)}.2f}{suffix}" if v is not None else f"{'-':>{width}s}"


def report(summary, exact, classes):
    o, e = summary["original_metrics_reproduced"], summary["extended_metrics"]
    print(f"\nImages: {o['images']}")
    print(f"Class accuracy (predicted classes == labelled classes): {fmt(o['overall_accuracy'], 0)}  ({exact}/{o['images']})")
    print(f"Fully correct (all boxes found @IoU0.5, none extra):  {fmt(o['overall_fully_correct'], 0)}")
    print(f"Box recall @IoU0.5: {fmt(o['overall_box_recall_iou50'], 0)}   "
          f"Box precision @IoU0.5: {fmt(o['overall_box_precision_iou50'], 0)}   "
          f"Box F1: {fmt(o['overall_box_f1_iou50'], 0)}")
    print(f"Images with a whole-image box: {o['images_with_full_image_box']}")
    if o["defect_free_images"]:
        print(f"Defect-free images: {o['defect_free_images']}, false alarm rate {fmt(o['defect_free_false_alarm'], 0)}")
    print(f"\nBox F1 @IoU0.3: {fmt(e['overall_box_f1_iou30'], 0)}   "
          f"Box F1 @IoU0.5, fragments merged: {fmt(e['box_f1_iou50_fragments_merged'], 0)}")
    print(f"Defect type accuracy (surface agnostic): {fmt(e['defect_type_accuracy_surface_agnostic'], 0)}   "
          f"Box F1 surface agnostic: {fmt(e['box_f1_iou50_surface_agnostic'], 0)}")
    print(f"Mean region IoU: {fmt(e['mean_region_iou'], 0)}   Mean GT coverage: {fmt(e['mean_gt_coverage'], 0)}")
    print()
    print(f"{'class':28s}{'images':>7s}{'cls acc':>10s}{'cls prec':>10s}{'full ok':>9s}"
          f"{'boxes':>7s}{'box rec':>9s}{'box prec':>10s}{'box F1':>8s}{'F1@.3':>8s}{'F1 mrg':>8s}{'reg IoU':>9s}")
    for c in classes:
        d = summary["per_class"][c]
        print(f"{c:28s}{d['images']:7d}{fmt(d['accuracy'], 10)}{fmt(d['precision'], 10)}{fmt(d['fully_correct'], 9)}"
              f"{d['boxes']:7d}{fmt(d['box_recall_iou50'], 9)}{fmt(d['box_precision_iou50'], 10)}{fmt(d['box_f1_iou50'], 8)}"
              f"{fmt(d['box_f1_iou30'], 8)}{fmt(d['box_f1_iou50_fragments_merged'], 8)}{fmt(d['region_iou'], 9)}")


def load_classes(previous, records):
    path = os.path.join(HERE, "classes.txt")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            return [c.strip() for c in fh if c.strip()]
    if previous and previous.get("summary", {}).get("per_class"):
        return list(previous["summary"]["per_class"])
    seen = []
    for r in records:
        for l, _ in parse(r["gt"]):
            if l not in seen:
                seen.append(l)
    return seen


def main():
    ap = argparse.ArgumentParser(description="Evaluate the PaliGemma 2 defect-detection adapter.")
    ap.add_argument("--adapter", default="output/lora")
    ap.add_argument("--data", default="test_new", help="folder with test.jsonl and its images")
    ap.add_argument("--train", default="train", help="training folder to check the test set against")
    ap.add_argument("--allow_overlap", action="store_true", help="skip the train/test separation check")
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--rescore", default="", help="results JSON to re-score instead of running the model")
    ap.add_argument("--tag", default="", help="first key of the output file, e.g. results or Results_v1 "
                                              "(default: the rescored file's tag, else 'results')")
    ap.add_argument("--out", default="output/test_new_results.json")
    args = ap.parse_args()

    previous = None
    if args.rescore:
        with open(args.rescore, encoding="utf-8") as fh:
            previous = json.load(fh)
        records = [{k: r[k] for k in ("image", "gt", "pred")} for r in previous["records"]]
    else:
        records = predict(args)
    classes = load_classes(previous, records)

    tag = args.tag or next((k for k in (previous or {}) if k not in ("summary", "records")), "results")
    summary, exact = score(records, classes)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({tag: True, "summary": summary, "records": records}, fh, indent=1)
    report(summary, exact, classes)
    causes = defaultdict(int)
    for r in records:
        causes[r["error_cause"]] += 1
    print("\nError causes: " + ", ".join(f"{k} {v}" for k, v in sorted(causes.items(), key=lambda kv: -kv[1])))


if __name__ == "__main__":
    main()
