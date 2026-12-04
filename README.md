# COCO Data Selection for Image–Text Retrieval

Code, data pipeline, experiments and results for the CSCI 5942 (Fall 2026) study **Can Data
Selection and Preprocessing Improve Image–Text Retrieval?** by Andrew Wernersbach and Bill Hsu.
The poster is in [`docs/poster/`](docs/poster/).

We train a small CLIP-style retrieval model from scratch on 15,000 COCO train2017 images per run
and test it on all of val2017. We compare five ways to **select** the 15,000 images (D1–D5) and
five ways to **prepare** them (P1–P5), holding the image budget, the model and the training
schedule fixed. Every number below can be regenerated from the per-epoch metrics committed in
`results/`.

- [Results](#results)
- [Study design](#study-design)
- [How the experiments were run](#how-the-experiments-were-run)
- [Reproducing the study](#reproducing-the-study)
- [Repository layout](#repository-layout)

## Results

Final-epoch text-to-image Recall@10 on val2017 (5,000 images, 25,000 captions): the share of
captions whose own image ranks in the top 10 of 5,000. Random ranking would give 0.2%. D1×P1,
D1×P3 and D3×P1 are means over model seeds (range in brackets); the other arms have one seed.

| Selection | P1 standard RGB | P3 random resized crop |
|---|---:|---:|
| D1 random | 7.43% (3 seeds, 7.02–7.68) | 10.20% (3 seeds, 9.94–10.54) |
| D2 category balanced | 7.66% | 10.55% |
| D3 visual diversity | 6.17% (2 seeds) | 9.57% |
| D4 caption-semantic diversity | 5.72% | 8.79% |
| D5 quality-aware diversity | 7.18% | 9.28% |

| Preprocessing on D1 | Recall@10 |
|---|---:|
| P1 standard RGB (baseline) | 7.43% |
| P2 aspect-ratio-preserving letterbox | 7.19% |
| P3 random resized crop | 10.20% |
| P4 color and contrast normalization | 7.28% |
| P5 RGB + frozen CLIP features | 41.14% |
| P5, CLIP vectors zeroed at evaluation | 1.70% |
| P5, CLIP vectors shuffled across images at evaluation | 0.58% |

### Findings

- **Random resized crop (P3) is the only pixel-only arm that helps: +37% over three seeds.** The
  P1 and P3 seed ranges do not overlap, and P3 improves all five selections. It works by reducing
  overfitting: from epoch 20 to 40, P1's training loss falls from 1.60 to 0.53 while its
  validation Recall@10 only rises from 6.5% to 7.4%. P3's training loss stays higher (0.94 at
  epoch 40) and its validation recall keeps rising, from 8.2% to 10.2%.
- **No selection beats random selection.** D2 stays within D1's seed range; it keeps 93.7% of
  D1's images. D3 and D4 trail D1 under both P1 and P3. D5 is inside D1's seed range under P1 and
  below D1×P3 under P3. Random cropping narrows the gap but does not close it, so the deficit is
  not only overfitting.
  Their category mix is further from val2017 (total-variation distance 0.09–0.10, against 0.03 for
  D1): coverage-based selection takes fewer images of visually similar scenes, such as tennis,
  toilets or pizza. D4 also draws 1,098 images from the rarest 1% of captions (D1: 153). This is a
  correlation over five selections, not a tested cause.
- **P2 and P4 make no difference.** Both end inside the D1×P1 seed range.
- **P5 relies on pretrained CLIP.** Without its CLIP vector it falls below the pixel-only
  baseline, and a wrong vector is worse than none. It measures the value of web-scale pretraining,
  not of preprocessing, so we report it separately.
- **The conclusions hold on other metrics.** On Recall@1, @5 and @10 in both directions and on
  their sum (RSUM), P3 beats P1, P5 leads, and D3–D5 trail D1 under P3 (and D3 and D4 under P1).
  Only the order among D3–D5 changes between metrics, so we do not rank them against each other.

### Limitations

- **One to three seeds per arm,** so small differences (such as D2 against D1) cannot be resolved.
- **No separate test set.** COCO test2017 has no public captions, so val2017 is both where we look
  and where we report. We therefore report the final epoch, never the best epoch, and label every
  follow-up run exploratory. A cleaner design would hold out 5,000 train2017 images for all
  decisions and keep val2017 for one final test, as the Karpathy split does.
- **One architecture, one dataset, one data budget** (15,000 images).
- **CLIP may have seen COCO validation images** during pretraining. This affects D3, D5 (selection
  only) and P5 (model input).

Full tables, decision rules and training curves: [`docs/results-round1.md`](docs/results-round1.md)
and [`docs/results-round2.md`](docs/results-round2.md). Figures are in `docs/figures/`.

## Study design

### Data

- **Training pool:** COCO train2017, 118,287 images. Every run trains on exactly 15,000 of them.
- **Evaluation:** all of COCO val2017, 5,000 images. val2017 is never used to build a selection or
  fit a statistic.
- **Captions:** COCO has five captions per image (0.3% have six or seven; we keep the five with the
  lowest caption IDs). Training samples one caption per image per epoch from a hash of
  `(seed, epoch, image_id)`; evaluation uses all five.

### Selections (D1–D5)

| ID | Method | Definition |
|---|---|---|
| D1 | Random | Stable keyed-hash ranking of train2017, first 15,000. The shared baseline |
| D2 | Category balanced | Starts from D1 and swaps 948 images (6.3%) to raise rare categories toward square-root frequency targets (2.5% threshold, 4× cap) |
| D3 | Visual diversity | Facility-location coverage over frozen OpenCLIP ViT-B-16 image embeddings (k = 50 neighbors); near-duplicates (cosine ≥ 0.99) count once; at most 300 images from the sparsest 1% |
| D4 | Caption-semantic diversity | The same objective over the mean of each image's five MPNet caption embeddings |
| D5 | Quality-aware diversity | Removes images with a short side under 192 px and the worst 0.25% by TOPIQ-NR, then runs D3's objective with a quality bonus (λ = 0.1099) |

D3–D5 share only about 13% of their images with D1, which is chance level. Coverage objective:
choose the set so that every image in the pool has a similar selected image. Details:
[`docs/study-methods.md`](docs/study-methods.md) and the decision record linked from each row there.

### Preprocessing (P1–P5)

| ID | Training input | Evaluation input |
|---|---|---|
| P1 | Stretch to 640 × 640 (PIL bilinear), fixed scaling to [−1, 1] | Same |
| P2 | Long side to 640, centered on mid-gray; padding-only patches masked in attention | Same |
| P3 | Random crop of 50–100% of the area, aspect ratio 0.8–1.25× the image's own, new crop every epoch, then P1 | **P1, no crop** |
| P4 | Per-image Shades-of-Gray white balance and 1st–99th-percentile brightness stretch (both capped at 2×), then P1 | Same |
| P5 | P1 plus the frozen OpenCLIP image vector, fused into the image encoder | Same, plus zeroed and shuffled CLIP diagnostics |

Each arm is evaluated the way it was trained, because the preprocessing is part of the method
being compared. P3 is the exception by design: random cropping is a training-only augmentation,
so P1 and P3 are evaluated on identical inputs. Before training, an audit of the exact P3 crops
for epochs 0–7 found that in 95.5% of checkable image–caption pairs, every COCO category named in
the caption keeps at least half of one of its boxes ([`docs/preprocessing-p3.md`](docs/preprocessing-p3.md)).

### Model

A CLIP-style dual encoder trained from scratch, 130.6M parameters (`src/vlm_train/model.py`):

- **Image encoder:** ViT-B/16 sized. A 640 × 640 image becomes 1,600 patches of 16 × 16 pixels plus
  a class token, through 12 Transformer layers (width 768, 12 heads).
- **Text encoder:** 12 Transformer layers (width 512, 8 heads) over a word-level vocabulary of
  10,186 words built from all train2017 captions, up to 77 tokens, read out at the end-of-text
  token.
- **Objective:** both encoders project to a shared 512-dimensional space. CLIP's symmetric
  contrastive loss with a learnable temperature: in each batch of 64, every image must pick out
  its caption and every caption its image.
- **P5 only:** the CLIP vector is projected and added to the class-token output before the final
  LayerNorm: `projection(LayerNorm(CLS + W·clip))`.

### Evaluation

After every epoch, all 5,000 val2017 images and 25,000 captions are embedded once and scored by
cosine similarity (`src/vlm_train/metrics.py`):

- **Text-to-image Recall@K:** each caption ranks the 5,000 images; a hit if its image is in the
  top K.
- **Image-to-text Recall@K:** each image ranks the 25,000 captions; a hit if any of its five
  captions is in the top K.
- K = 1, 5 and 10 in both directions, plus text-to-image recall on captions that name a color
  (for P4). The primary metric, fixed in advance, is final-epoch text-to-image Recall@10.

## How the experiments were run

| Round | Runs | What | Results |
|---|---:|---|---|
| 1 | 11 | The nine planned runs (D1–D5 × P1, D1 × P2–P5) plus two extra D1×P1 seeds to measure seed noise | [`docs/results-round1.md`](docs/results-round1.md) |
| 2 | 7 | Exploratory: D1×P3 seeds 5943 and 5944, D2–D5 × P3, D3×P1 seed 5943 | [`docs/results-round2.md`](docs/results-round2.md) |

- **Procedure.** Round 1 compared every arm with the D1×P1 baseline and its seed range. P3 was the
  only clear pixel-only gain, so round 2 replicated it and paired it with every selection.
- **Decision rules before results.** Round 2 was chosen after looking at val2017, so before its
  runs finished we wrote down what would count as an effect: for example, P3 holds only if all
  three D1×P3 seeds end above the highest D1×P1 seed. All rules and outcomes are in
  `docs/results-round2.md`.
- **Fixed settings.** 15,000 images, 40 epochs, 640 × 640, batch 64, AdamW (learning rate 1e-4,
  weight decay 0.01), mixed precision.
- **Seeds.** Model seeds 5942–5944 change only the weight initialization. Captions, data order and
  P3 crops are keyed on seed 5942, so replicate runs see identical data.
- **Compute.** One A100 40 GB per run on CURC Alpine, 0.78–0.81 s/step (P2 1.04 s/step), about
  2.5 h per run. Images are staged from the COCO zips onto node-local disk before training,
  because Alpine's scratch file system reads small files at about 20 images/s. Batch 64 was
  measured on an NCSA Delta A40 (36.2 GB peak; batch 96 ran out of memory).
- **Outputs.** Each run writes `run_config.json`, `vocabulary.json`, `metrics.jsonl` (one line per
  epoch) and `final.pt`. The metrics and configs of all 18 runs are in `results/round1/` and
  `results/round2/`; checkpoints (499 MB each) are not in Git.

## Reproducing the study

### 1. Environment

The data tools need only the Python 3.11 standard library. Training also needs PyTorch, Pillow
and NumPy. The embedding and quality-scoring steps for D3–D5 use the locked GPU environment in
`pixi.toml`/`pixi.lock`.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[train]"
pixi install --locked          # only to rebuild D3–D5 or the CLIP caches
make test                      # synthetic tests; no data or GPU needed
```

Without an editable install, every command is also available as
`PYTHONPATH=src python3 -m vlm_data ...`.

### 2. Data and manifests

```bash
.venv/bin/vlm-data download annotations
.venv/bin/vlm-data download train val --confirm-large-download    # about 20 GB
.venv/bin/vlm-data prepare            # canonical train2017 / val2017 JSONL manifests
.venv/bin/vlm-data validate --check-files
```

Every archive is pinned to a byte count and SHA-256 and verified before extraction.

### 3. Selections

The five 15,000-image selections used in the study are committed in
`data/processed/selections/`, each with a `.meta.json` sidecar holding its seed and hashes. Use
them as they are. To rebuild them:

```bash
.venv/bin/vlm-data select --method random                  # D1
.venv/bin/vlm-data analyze-category-balance
.venv/bin/vlm-data select --method category-balanced       # D2
make visual-embeddings VISUAL_PRECISION=amp_fp16 VISUAL_BATCH_SIZE=256
make visual-neighbors
PYTHONPATH=src pixi run python scripts/audit_visual_pairs.py
PYTHONPATH=src pixi run python scripts/calibrate_visual.py            # D3
make caption-semantic                                                 # D4
PYTHONPATH=src pixi run -e quality python scripts/score_learned_quality.py
PYTHONPATH=src pixi run python scripts/calibrate_quality.py           # D5
.venv/bin/vlm-data validate
```

### 4. CLIP caches (P5 only)

P5 reads cached OpenCLIP vectors for train2017 and val2017 from `data/interim/visual/`. The
train2017 cache is the one built for D3 above; build the val2017 one with:

```bash
PYTHONPATH=src pixi run python -m vlm_data embed-visual --split val2017 \
  --inference-precision amp_fp16 --batch-size 256
```

`scripts/package_clip_features.py` zips both caches with a `SHA256.json` for copying to a cluster.

### 5. Training

One run:

```bash
PYTHONPATH=src python3 -m vlm_train.train \
  --selection data/processed/selections/random_seed5942_n15000.jsonl \
  --preprocessing random_resized_crop --model-seed 5942 \
  --output-dir artifacts/runs/random__random_resized_crop__seed5942 --batch-size 64 --save-checkpoint
```

`--preprocessing` takes `standard_rgb` (P1), `aspect_ratio_preserving_rgb` (P2),
`random_resized_crop` (P3), `color_contrast_normalization` (P4) or `rgb_plus_clip_features` (P5).
For a quick check on a small image sample, see `make smoke-train`.

The study itself ran on CURC Alpine with one Slurm script per run: `slurm/alpine/run_01`–`run_18`,
matching the two rounds above. [`slurm/alpine/README.md`](slurm/alpine/README.md) covers setup,
the batch-size probe, submission, monitoring and backups.

### 6. Analysis

```bash
python3 scripts/analyze_runs.py --runs results/round1 results/round2   # tables, CSVs, SVG curves
python3 scripts/profile_selections.py                                   # category mix of D1–D5 vs. val2017
```

`analyze_runs.py` compares every run with the D1×P1 seed range, using the final epoch and the
last-5-epoch mean, and writes to `reports/results/`. It never reports the best epoch.
`profile_selections.py` needs only the annotation manifests; val2017 is used there to describe
the finished selections, not to build them.

## Repository layout

| Folder | Contents |
|---|---|
| `src/vlm_data/` | Data CLI and library: download, manifests, selections, embeddings, validation |
| `src/vlm_train/` | Model, preprocessing, training loop and Recall@K metrics |
| `configs/` | `data.toml` (fixed constants and paths) and `experiment_matrix.toml` (the nine planned runs) |
| `data/processed/selections/` | The five committed selection manifests and their metadata |
| `scripts/` | Calibration, audit and analysis scripts |
| `slurm/alpine/`, `slurm/delta/` | One Slurm job per run on CURC Alpine; Delta batch-size probe |
| `results/round1/`, `results/round2/` | `metrics.jsonl` and `run_config.json` of all 18 runs |
| `docs/` | Method decisions, audits, results, figures and the poster |
| `tests/` | Synthetic, offline tests |

## Data layout

```text
data/
├── raw/coco/                    # Untouched downloads and extracted COCO files
│   ├── annotations/
│   ├── train2017/
│   └── val2017/
├── interim/manifests/           # Canonical image/caption/category JSONL
└── processed/selections/        # Exact image sets used by training runs
reports/data/                    # Machine-readable validation reports
reports/results/                 # Output of scripts/analyze_runs.py
```

## Invariants

- Every training selection contains exactly 15,000 distinct `train2017` images.
- All preprocessing comparisons reuse the same random selection manifest.
- Category balancing starts from that exact random manifest and performs only the swaps needed to
  meet its 36 boosted-category targets and verifies the 5% minimum-change requirement.
- Validation uses every `val2017` image and all five reference captions.
- Training samples one caption per image per epoch with a stateless deterministic function.
- Validation images, captions, and fitted statistics never construct training inputs. Per the
  proposal, aggregate retrieval scores may choose optional follow-up pairings; round 2 did, and
  is labeled exploratory.
- Raw files are never rewritten by preparation code.

See `docs/data-foundation.md` for the schema, flow, design decisions, and leakage policy.
The literature review and proposed starting values for those decisions are recorded in
`docs/background-research.md`.

## Tests

```bash
make test
```

The tests use synthetic data; they do not download anything or require a GPU. The training-component
tests are skipped when PyTorch is not installed.

## Dataset terms

COCO annotations are CC BY 4.0. Image copyrights remain with their owners and image use is
subject to Flickr terms. Review the [official COCO terms](https://cocodataset.org/dataset/termsofuse.htm)
before redistributing any data. Do not commit raw images to this repository.
