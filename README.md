# PaliGemma 2 defect detection fine-tune

QLoRA fine-tune of **PaliGemma 2** (`google/paligemma2-3b-pt-448`) to detect ten house-interior defect classes, trained and evaluated on a 6 GB laptop GPU.

## Classes

door scratch, ceiling discoloration, floor tile discoloration, wall discoloration, window hole, floor tile crack, wall surface damage, ceiling surface damage, door surface damage, wall hole

## Method

PaliGemma has no detection head; detection is done as text. The model gets the image and the prompt

```
detect door scratch ; ceiling discoloration ; ... ; wall hole
```

and writes each box as four location tokens (`y1 x1 y2 x2`, each 0–1023 as a fraction of the image) followed by the class name, with boxes separated by ` ; `:

```
<loc0355><loc0446><loc0414><loc0518> wall hole
```

The 3B base model is loaded in 4-bit and frozen. LoRA matrices are added to the language model and trained; the vision tower and projector stay frozen in bfloat16.

## Training data

The training set has **2,280 images with 3,491 labelled boxes**. Every image has at least one defect; there are no defect-free images. The image files and `train.jsonl` are not in this repository, so the counts and sources below are as recorded when the set was built and cannot be recomputed from the repository.

| Class | Images | Boxes |
|---|---|---|
| door scratch | 205 | 205 |
| ceiling discoloration | 250 | 529 |
| floor tile discoloration | 230 | 294 |
| wall discoloration | 239 | 444 |
| window hole | 235 | 329 |
| floor tile crack | 232 | 350 |
| wall surface damage | 246 | 324 |
| ceiling surface damage | 232 | 367 |
| door surface damage | 232 | 383 |
| wall hole | 230 | 266 |
| **Total** | **2,280** | **3,491** |

The image counts add up to more than 2,280 because 51 images contain two classes.

- **Balance:** each class has 205–250 images.
- **Boxes per image:** 1,576 images have one box, 381 have two, 312 have three or four, and 11 have five or six. Images with more than 6 boxes, or with an answer longer than 363 characters, are left out.
- **Image size:** about half of the images are 640 × 640 px and the rest are mostly between 416 and 800 px square; the video frame crops are 800 × 800 px. All are resized to 448 × 448 px by the model's processor.
- **Label format:** one line per image in `train.jsonl`, as shown under "Data layout".

### Sources

| Source | Images | Classes it supplies |
|---|---|---|
| Roboflow Universe exports of ceiling, door, window and floor defect datasets | 1,018 | ceiling, door, window and floor classes, a few wall |
| Roboflow Universe wall defect datasets: house-defect (270), wall-dataset-training (61), building_defect (58), av-water-damage (42), building-defect-on-walls (41), building-defectv1 (41), building-defect by joe-i4soa (38), building-defect-5yuza (30), building-defect-mmjsi (26) | 607 | wall hole, wall surface damage, wall discoloration, floor tile crack |
| Cracks_and_Drywall (24) and Wall_Damage_kerusakan (24) | 48 | wall surface damage |
| Project images named by class | 404 | door scratch, door surface damage, ceiling surface damage, ceiling discoloration, floor tile crack |
| Crops from 4 of the project's inspection videos, one 800 px crop around a labelled defect | 203 | all ten classes, mostly door scratch |

The labels of the public datasets were mapped to the ten classes (for example ceiling stain, damp and mould to ceiling discoloration; door crack and hole to door surface damage). Check each source's licence before commercial use.

## Training configuration

| Setting | Value |
|---|---|
| Base model | `google/paligemma2-3b-pt-448` (448 px input) |
| Quantisation | 4-bit NF4, double quantisation, bfloat16 compute |
| LoRA | rank 16, alpha 32, dropout 0.05, on q/k/v/o/gate/up/down projections of the language model |
| Trained weights | 20,766,720 (0.68% of the model) |
| Epochs | 5 |
| Batch size | 2, gradients accumulated over 4 steps (effective batch 8) |
| Steps | 5,700 (2,280 images, 1,140 batches of 2 per epoch) |
| Optimiser | AdamW, no weight decay, gradient clipping at 1.0 |
| Learning rate | peak 2e-4, linear warm-up over the first 100 steps, then cosine decay to 0 |
| Seed | 0 |

### Fitting in 6 GB

- **Gradient checkpointing** on the language model.
- **Loss on answer tokens only**: the backbone runs on the full sequence, but only the answer positions are projected to the 257k-token vocabulary, which is what lets training fit in 6 GB.


## Evaluation

Greedy decoding on the whole image at 448 px, up to 128 new tokens.

All metrics are reported per class, separately for each test set. Rows are sorted by box F1.

| Metric | Definition |
|---|---|
| Class recall | of the images that contain the class, the share in which the model predicted that class (stored as `accuracy` in the result files) |
| Class precision | of the images in which the model predicted the class, the share that contain it |
| Box recall @ IoU 0.5 | of the labelled boxes of the class, the share the model found (right class, IoU ≥ 0.5, one-to-one matching) |
| Box precision @ IoU 0.5 | of the boxes the model predicted for the class, the share that are correct |
| Box F1 @ IoU 0.5 | harmonic mean of box recall and box precision |

### Test sets

- **`test_new`** (125 images) is the main test set. It was built with a class mix similar to `test`, from validation and test splits of the same public datasets and from project videos that were not used for training, so it has the same kind of images as the training data. When it was built, images whose photo, Roboflow export, near copy (perceptual hash) or source video is in the training data were left out. The script that built it and the original file names are not in this repository, so this separation cannot be re-checked from the repository; only the byte-identical check in `eval.py` can be rerun.
- **`test`** (125 images) is the development set used while building the pipeline. It is not checked against the training data, so it can share photos or videos with it.

## Results

Both result files were produced with the adapter in `output/lora/` and can be recomputed without a GPU with `eval.py --rescore`. In the result files the test images are listed as `images/sample_0001.jpg` … `images/sample_0125.jpg`.

### Summary

| Metric | `test_new` (main) | `test` (development) |
|---|---|---|
| Images / labelled boxes | 125 / 186 | 125 / 187 |
| Class accuracy (predicted class set = labelled set) | **92.80%** | 94.40% |
| Fully correct images (every box found, no extra box) | **65.60%** | 68.80% |
| Box recall @ IoU 0.5 | **68.28%** | 71.12% |
| Box precision @ IoU 0.5 | **79.87%** | 81.10% |
| Box F1 @ IoU 0.5 | **73.62%** | 75.78% |
| Images with a whole-image box | 7 | 5 |

![Overall results on the main and development test sets](docs/results_summary.png)

![Box F1 at IoU 0.5 per class on the main and development test sets](docs/results_per_class.png)

Both charts are drawn from the result files by `plot_results.py`.

### 1. `test_new` (main test set)

| Class | Images | Boxes | Class recall | Class precision | Box recall | Box precision | Box F1 |
|---|---|---|---|---|---|---|---|
| door scratch | 2 | 2 | 100.00% | 100.00% | 100.00% | 100.00% | **100.00%** |
| wall hole | 14 | 18 | 100.00% | 100.00% | 94.44% | 100.00% | **97.14%** |
| floor tile crack | 14 | 21 | 100.00% | 100.00% | 76.19% | 88.89% | **82.05%** |
| door surface damage | 14 | 23 | 92.86% | 100.00% | 78.26% | 85.71% | **81.82%** |
| wall surface damage | 13 | 18 | 76.92% | 83.33% | 72.22% | 76.47% | **74.29%** |
| floor tile discoloration | 14 | 21 | 100.00% | 100.00% | 66.67% | 82.35% | **73.68%** |
| ceiling surface damage | 14 | 22 | 92.86% | 81.25% | 68.18% | 71.43% | **69.77%** |
| wall discoloration | 13 | 20 | 76.92% | 90.91% | 55.00% | 68.75% | **61.11%** |
| window hole | 14 | 22 | 100.00% | 100.00% | 50.00% | 73.33% | **59.46%** |
| ceiling discoloration | 13 | 19 | 92.31% | 80.00% | 52.63% | 66.67% | **58.82%** |
| **Overall** | **125** | **186** | **92.80%** | – | **68.28%** | **79.87%** | **73.62%** |

The class recall cell of the Overall row is the overall class accuracy: the share of images whose predicted set of classes equals the labelled set (116 of 125). Images with every box found and no extra box: 65.60% (82 of 125). Images where the model predicted a whole-image box: 7.

### 2. `test` (development set)

| Class | Images | Boxes | Class recall | Class precision | Box recall | Box precision | Box F1 |
|---|---|---|---|---|---|---|---|
| door scratch | 2 | 2 | 100.00% | 100.00% | 100.00% | 100.00% | **100.00%** |
| wall hole | 14 | 19 | 100.00% | 100.00% | 84.21% | 94.12% | **88.89%** |
| door surface damage | 14 | 22 | 92.86% | 100.00% | 90.91% | 86.96% | **88.89%** |
| window hole | 14 | 23 | 100.00% | 100.00% | 82.61% | 86.36% | **84.44%** |
| floor tile discoloration | 14 | 19 | 100.00% | 100.00% | 78.95% | 78.95% | **78.95%** |
| floor tile crack | 14 | 17 | 100.00% | 100.00% | 70.59% | 85.71% | **77.42%** |
| wall surface damage | 13 | 18 | 84.62% | 84.62% | 66.67% | 70.59% | **68.57%** |
| ceiling surface damage | 14 | 25 | 92.86% | 86.67% | 60.00% | 78.95% | **68.18%** |
| wall discoloration | 13 | 22 | 84.62% | 91.67% | 54.55% | 75.00% | **63.16%** |
| ceiling discoloration | 13 | 20 | 92.31% | 85.71% | 50.00% | 66.67% | **57.14%** |
| **Overall** | **125** | **187** | **94.40%** | – | **71.12%** | **81.10%** | **75.78%** |

Overall class accuracy (the class recall cell of the Overall row): 118 of 125 images. Images with every box found and no extra box: 68.80% (86 of 125). Images where the model predicted a whole-image box: 5.

### 3. Additional metrics

These are written to the `extended_metrics` block of each result file and are given for context; the IoU 0.5 numbers above are the main result.

| Metric | `test_new` | `test` |
|---|---|---|
| Box F1 @ IoU 0.3 | 79.42% | 83.19% |
| Box F1 @ IoU 0.5, touching same-class boxes merged (GT and prediction alike) | 80.00% | 84.08% |
| Defect type accuracy, ignoring the surface (e.g. "discoloration" for wall and ceiling); every test image has one defect class | 100.00% | 100.00% |
| Mean region IoU (union of GT boxes vs union of predicted boxes, per image and class) | 70.58% | 72.09% |
| Mean share of the GT area covered by predictions | 82.58% | 84.91% |

### Error breakdown

Each image is counted once, under the `error_cause` recorded for it in the result file.

| Outcome | `test_new` | `test` |
|---|---|---|
| Fully correct | 82 | 86 |
| Fewer boxes than labelled (missed, or several labelled boxes predicted as one) | 18 | 15 |
| Wrong class | 9 | 7 |
| Whole-image box | 7 | 5 |
| Box misplaced (right class and count, IoU < 0.5) | 6 | 7 |
| Extra boxes | 3 | 5 |

Box counts:

| | `test_new` | `test` |
|---|---|---|
| Labelled boxes | 186 | 187 |
| Predicted boxes | 159 | 164 |
| Matched at IoU 0.5 | 127 | 133 |

### Findings

- The model recognises the defect type well: class accuracy is 92.80% on `test_new`, and class recall is above 90% for 8 of the 10 classes.
- Every class error is a surface mix-up of the same defect type: wall ↔ ceiling (discoloration or surface damage) in 8 images, door → wall surface damage in 1. Six of the eight wall ↔ ceiling errors are a wall defect predicted as a ceiling defect. With the surface ignored, defect type accuracy is 100% on both sets; since every test image has a single defect class, this shows only that the model does not mistake one defect type for another.
- Box localisation is the weaker part: 127 of the 186 labelled boxes (68.28%) are found at IoU 0.5. The model predicts fewer boxes than are labelled (159 vs 186), and the most common error is one box over several neighbouring labelled boxes; merging touching boxes raises box F1 from 73.62% to 80.00%.
- Wall holes, floor tile cracks and door surface damage are localised best (box F1 82–97%); window holes, wall discoloration and ceiling discoloration worst (59–61%). Door scratch scores 100% but has only 2 test images.
- Each class has 13–14 test images and about 20 boxes (door scratch: 2), so one box moves a per-class box recall by about 5 points. Window hole, for example, scores 59.46% box F1 on `test_new` and 84.44% on `test`.
- Results on `test_new` are close to the development `test` set (box F1 73.62% vs 75.78%). With 125 images per set, both from the same sources, a gap of this size is within sampling noise; it does not show how the model does on images from other sources.
- Every test image carries a single defect class, so images with several defect types are not measured.
- Neither test set contains defect-free images, so the false-alarm rate on clean rooms is not measured.
- There is no validation split, so it is not known whether the later epochs improve detection or overfit the training images.

### Next steps

- Add a validation split and score the adapter saved after each epoch, to select the best epoch and check for overfitting.
- Add defect-free images to training and test data.
- Collect more wall and ceiling examples, especially discoloration, and images where both surfaces are visible.
- Make the labelling rule for neighbouring defects consistent (one box per region or one per defect).

## Files

| Path | What it is |
|---|---|
| `train.py` | QLoRA fine-tune |
| `eval.py` | inference and metrics; stops if a test file is byte-identical to a training file or shares its file name, source photo or source video (with the renamed test images only the byte-identical check applies) |
| `plot_results.py` | draws the two result charts in `docs/` from the result files |
| `classes.txt` | the ten class names |
| `requirements.txt` | Python dependencies |
| `results_summary.pdf` | two-page summary of the results |
| `output/lora/` | the trained LoRA adapter after epoch 5 (the adapters saved after epochs 1–4 are not included) |
| `output/test_new_results.json`, `output/test_results.json` | per-class metrics and the expected / predicted text for every image |

## Data layout

The image data is **not included** in this folder. Put it next to the scripts as below before training or evaluating.
```
train/train.jsonl     train/images/...
test/test.jsonl       test/images/...
test_new/test.jsonl   test_new/images/...
```

Each line: `{"image": "images/x.jpg", "prefix": "detect ...", "suffix": "<loc..><loc..><loc..><loc..> class ; ..."}`.

Test images are renamed to `sample_NNNN.jpg`. The separation check (photo, Roboflow export, near copy, source video) was done on the original file names when the set was built, before renaming; after renaming, `eval.py` still checks that no test file is byte-identical to a training file (MD5).

## Reproduce

Python 3.11 with torch 2.4.1 (CUDA), transformers 4.57.3, peft 0.17.1, bitsandbytes 0.50.2, accelerate 1.15.0, numpy, pillow, matplotlib (charts only).

```bash
pip install -r requirements.txt
python train.py --epochs 5 --bs 2 --accum 4 --lr 2e-4 --gc --out output/lora
python eval.py --adapter output/lora --data test_new --out output/test_new_results.json
python eval.py --adapter output/lora --data test --allow_overlap --out output/test_results.json
```

Recompute the metrics from saved predictions without a GPU:

```bash
python eval.py --rescore output/test_new_results.json --out output/test_new_results.json
```

Load the adapter for inference:

```python
from peft import PeftModel
from transformers import PaliGemmaProcessor
from train import MODEL_ID, load_model

processor = PaliGemmaProcessor.from_pretrained(MODEL_ID)
model = PeftModel.from_pretrained(load_model(), "output/lora").eval()
```

## Implementation notes

- When calling the PaliGemma backbone directly in training, pass both `token_type_ids` and `labels`: they make the answer part of the attention mask causal.
- With a custom `llm_int8_skip_modules` list, keep `lm_head` in it, since its weights are tied to the input embeddings.
- PaliGemma 2 is released under the Gemma terms of use, which also apply to adapters derived from it.
