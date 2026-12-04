# COCO Data Selection for Image–Text Retrieval

Code, data pipeline and results for the CSCI 5942 (Fall 2026) study **Can Data Selection and
Preprocessing Improve Image–Text Retrieval?** by Andrew Wernersbach and Bill Hsu.

We train a small CLIP-style retrieval model from scratch on 15,000 COCO train2017 images per run
and test it on all of val2017. We compare five ways to select the 15,000 images (D1–D5) and five
ways to prepare them (P1–P5). The repository covers immutable COCO 2017 inputs, deterministic
manifests, the selections, the preprocessing arms, the model, the Slurm jobs, the per-epoch
metrics of every run, and the analysis. Final method definitions are in
[`docs/study-methods.md`](docs/study-methods.md).

The assignment proposal is the source for the study design. Machine-readable constants live in
`configs/data.toml`, and the nine initial runs are enumerated in `configs/experiment_matrix.toml`.

## Results

Final-epoch text-to-image Recall@10 on val2017 (5,000 images, 25,000 captions). Random ranking
would give 0.2%. D1×P1, D1×P3 and D3×P1 are means over model seeds; the other arms have one seed.

| Selection | P1 standard RGB | P3 random resized crop |
|---|---:|---:|
| D1 random | 7.43% (3 seeds, 7.02–7.68) | 10.20% (3 seeds, 9.94–10.54) |
| D2 category balanced | 7.66% | 10.55% |
| D3 visual diversity | 6.17% (2 seeds) | 9.57% |
| D4 caption-semantic diversity | 5.72% | 8.79% |
| D5 quality-aware diversity | 7.18% | 9.28% |

Preprocessing on D1: P2 letterbox 7.19%, P4 color and contrast normalization 7.28%, P5 RGB plus
frozen CLIP features 41.14%.

- **Random resized crop (P3) is the only pixel-only arm that helps: +37% over three seeds**, and
  it helps every selection. P1 overfits: its validation recall barely moves after epoch 20 while
  training loss keeps falling. P3's training loss stays higher and its validation recall keeps
  rising to epoch 40.
- **No selection beats random selection.** D2 is within the seed range of D1 (it keeps 93.7% of
  D1's images). D3–D5 trail D1 under both P1 and P3, so the gap is not only overfitting.
- **P5 relies on pretrained CLIP.** Replacing its CLIP vectors with zeros at evaluation drops
  Recall@10 to 1.70%, and giving each image another image's vector drops it to 0.58%. It is not a
  like-for-like comparison with the pixel-only arms.
- **Caveats.** There is no separate test set (COCO test2017 has no public captions), so we report
  the final epoch, never the best one. The follow-up runs were chosen after looking at val2017
  and are labeled exploratory; their decision rules were written down before they finished. Most
  arms have one seed.

Full tables, decision rules and curves: [`docs/results-round1.md`](docs/results-round1.md) (11
first-round runs) and [`docs/results-round2.md`](docs/results-round2.md) (7 follow-up runs), with
figures in `docs/figures/`. Regenerate every table and figure from the committed metrics:

```bash
python3 scripts/analyze_runs.py --runs results/round1 results/round2
```

## Experiments

| Round | Runs | What |
|---|---:|---|
| 1 | 11 | The nine planned runs (D1–D5 × P1, D1 × P2–P5) plus two extra D1×P1 seeds |
| 2 | 7 | Exploratory: D1×P3 seeds 5943 and 5944, D2–D5 × P3, D3×P1 seed 5943 |
| 3 | 4 | Exploratory: second seeds (5943) for D3–D5 × P3 and D4×P1, submitted 2026-11-28 |

Every run: 15,000 images, 40 epochs, 640 × 640, batch 64, AdamW (learning rate 1e-4, weight
decay 0.01), mixed precision, one A100 40 GB on CURC Alpine (about 2.5 h). Model seeds change only
the weight initialization; captions, data order and P3 crops are keyed on seed 5942. Per-epoch
metrics and configurations are in `results/round1/` and `results/round2/`; checkpoints are not in
Git.

## Model

A CLIP-style dual encoder trained from scratch (130.6M parameters), in `src/vlm_train/model.py`:

- **Image encoder:** ViT-B/16 sized. A 640 × 640 image becomes 1,600 patches of 16 × 16 pixels
  plus a class token, through 12 Transformer layers (width 768, 12 heads).
- **Text encoder:** 12 Transformer layers (width 512, 8 heads) over a word-level vocabulary of
  10,186 words built from train2017 captions, up to 77 tokens, read out at the end-of-text token.
- **Training:** both encoders project to a shared 512-dimensional space. The loss is CLIP's
  symmetric contrastive loss with a learnable temperature. One of an image's five captions is
  sampled per epoch.
- **Evaluation:** after every epoch, Recall@1, @5 and @10 in both directions on all of val2017,
  plus text-to-image recall on captions that name a color.
- **P5 only:** the frozen OpenCLIP vector is projected and added to the class-token output before
  the final LayerNorm.

## Quick start

The data tools use only the Python 3.11 standard library. Training also needs PyTorch, Pillow, and
NumPy: `.venv/bin/python -m pip install -e ".[train]"`.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .

# Smallest useful download: captions and instance annotations.
.venv/bin/vlm-data download annotations

# Build canonical train2017 and val2017 JSONL manifests.
.venv/bin/vlm-data prepare

# Materialize the shared, deterministic 15,000-image baseline.
.venv/bin/vlm-data select --method random

# Calibrate the category-balance values from real train2017 counts and simulate the selection.
.venv/bin/vlm-data analyze-category-balance

# Build the analyzed 2.5% / 4x category-balanced selection.
.venv/bin/vlm-data select --method category-balanced

# Validate counts, captions, hashes, split isolation, and selections.
.venv/bin/vlm-data validate
```

Download images only when there is enough disk space. The train archive is large.

```bash
.venv/bin/vlm-data download train val --confirm-large-download
.venv/bin/vlm-data validate --check-files
```

Without an editable install, every command is also available as
`PYTHONPATH=src python3 -m vlm_data ...`. Common commands are wrapped by `make`.

## What is implemented

Frozen visual features use the separate, locked GPU environment in `pixi.toml`/`pixi.lock`.
With Pixi installed, run:

```bash
pixi install --locked
make visual-stack-smoke
make visual-benchmark
make visual-embeddings VISUAL_PRECISION=amp_fp16 VISUAL_BATCH_SIZE=256
make visual-neighbors
make caption-semantic
make caption-diagnostics
```

The measured RTX 2080 configuration uses permanently frozen OpenCLIP, AMP-FP16 inference,
normalized float32 caches, and exact GPU FAISS `IndexFlatIP`. Existing complete caches are
protected against accidental overwrite. Calibration and duplicate audit details are recorded in
the selection README.

| Capability | Status | Output |
|---|---|---|
| Official COCO archive acquisition | Ready | `data/raw/coco/` |
| Canonical train/validation manifests | Ready | `data/interim/manifests/` |
| Stable random 15k baseline | Ready | `data/processed/selections/` |
| Category-balanced selection | Ready; train-count calibrated | `data/processed/selections/` |
| Frozen CLIP visual diversity | Calibrated: k=50, duplicate cutoff 0.99 | `data/processed/selections/` |
| Caption-semantic diversity | Calibrated frozen MPNet: k=50 | `data/processed/selections/` |
| Quality-aware diversity | Calibrated: TOPIQ filter + quality term on D3, λ=0.1099 | `data/processed/selections/` |
| Standard RGB preprocessing (P1) | Ready | `src/vlm_train/data.py` |
| Aspect-ratio-preserving preprocessing (P2) | Ready: letterbox, mid-gray padding, padded patches masked | `src/vlm_train/data.py`, `docs/preprocessing-p2.md` |
| Random resized crop (P3) | Ready: image-relative ratio ×0.8–1.25, area 50–100%, P1 evaluation | `src/vlm_train/data.py`, `docs/preprocessing-p3.md` |
| Color and contrast normalization (P4) | Ready: per-image Shades-of-Gray white balance + brightness stretch, 2× caps, also at evaluation | `src/vlm_train/data.py`, `docs/preprocessing-p4.md` |
| RGB + CLIP features (P5) | Ready: frozen OpenCLIP vector, late fusion before the final LayerNorm, zeroed/shuffled diagnostics | `src/vlm_train/model.py`, `docs/preprocessing-p5.md` |
| VLM model, training loop, Recall@K | Used for all study runs | `artifacts/<run>/`, `results/` |

## Training

`src/vlm_train/` trains one selection/preprocessing configuration and reports Recall@K on val2017.
All five preprocessing arms are available through `--preprocessing`:

| Flag value | Arm |
|---|---|
| `standard_rgb` | P1 (default) |
| `aspect_ratio_preserving_rgb` | P2 |
| `random_resized_crop` | P3 |
| `color_contrast_normalization` | P4 |
| `rgb_plus_clip_features` | P5 |

P5 needs the train and val CLIP caches in `data/interim/visual/`. Final method definitions are in
`docs/study-methods.md`. Progress and the approved training choices are in `STATUS.md`.

The smoke test uses a small image sample kept apart from the official files
(`data/raw/coco_smoke/`, Git-ignored). After `prepare` and `select --method random`:

```bash
mkdir -p data/raw/coco_smoke/train2017 data/raw/coco_smoke/val2017
head -n 512 data/processed/selections/random_seed5942_n15000.jsonl | grep -o '"file_name":"[^"]*"' \
  | cut -d'"' -f4 | xargs -P 8 -I{} wget -q -nc -P data/raw/coco_smoke/train2017 http://images.cocodataset.org/train2017/{}
head -n 128 data/interim/manifests/val2017.jsonl | grep -o '"file_name":"[^"]*"' \
  | cut -d'"' -f4 | xargs -P 8 -I{} wget -q -nc -P data/raw/coco_smoke/val2017 http://images.cocodataset.org/val2017/{}
make smoke-train
```

A full run uses the official image folder and the configured 640 px and 40 epochs:

```bash
PYTHONPATH=src python3 -m vlm_train.train \
  --selection data/processed/selections/random_seed5942_n15000.jsonl \
  --preprocessing standard_rgb \
  --output-dir artifacts/random__standard_rgb --batch-size 64 --save-checkpoint
```

Run directories follow the `configs/experiment_matrix.toml` run IDs, such as
`artifacts/random__random_resized_crop`. P5 adds zeroed and shuffled CLIP diagnostics to its
final-epoch metrics, and every run reports color-caption recall (`t2i_recall@K_color`).

The study runs on CURC Alpine with one Slurm job per run: see
[`slurm/alpine/README.md`](slurm/alpine/README.md). `slurm/delta/` holds the NCSA Delta scripts
used to measure the batch size.

Each run writes `run_config.json`, `vocabulary.json`, and `metrics.jsonl` to its output directory.

Category balancing now uses the approved square-root frequency targets. A reproducible train-only
sensitivity report selects the 2.5% threshold and 4× safety cap under a 14%-of-budget target-mass
guardrail. A hard generation check requires at least 5% of the selected images to differ from the
paired random baseline; the real selection changes 6.32% without arbitrary padding swaps.
The full selection contract for D1–D5 is in
[`data/processed/selections/README.md`](data/processed/selections/README.md).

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
```

Other folders:

| Folder | Contents |
|---|---|
| `src/vlm_data/`, `src/vlm_train/` | Data CLI and library; model, training loop and metrics |
| `configs/` | Fixed parameters and the experiment matrix |
| `scripts/` | Calibration, audit and analysis scripts, including `analyze_runs.py` |
| `slurm/alpine/`, `slurm/delta/` | One Slurm job per run on CURC Alpine; Delta batch-size probe |
| `results/round1/`, `results/round2/` | `metrics.jsonl` and `run_config.json` of every finished run |
| `docs/` | Method decisions, audits, results and figures |
| `tests/` | Synthetic, offline tests |

The five approved 15k selection manifests (D1–D5) and metadata sidecars are tracked in Git for direct
collaborator handoff. Images, canonical/intermediate data, embeddings, model artifacts, reports,
and experimental selections remain ignored. Each manifest has a sibling
`.meta.json` file containing source and output SHA-256 hashes, counts, method version, and seed.
COCO's official download page currently serves archive links over HTTP, so every configured archive
is pinned to a known byte count and SHA-256 from the
[TensorFlow Datasets checksum registry](https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/url_checksums/coco_captions.txt)
and is verified before extraction.

## Invariants

- Every training selection contains exactly 15,000 distinct `train2017` images.
- All preprocessing comparisons reuse the same random selection manifest.
- Category balancing starts from that exact random manifest and performs only the swaps needed to
  meet its 36 boosted-category targets and verifies the 5% minimum-change requirement.
- Validation uses every `val2017` image and all five reference captions.
- Training samples one caption per image per epoch with a stateless deterministic function.
- Validation images, captions, and fitted statistics never construct training inputs. Per the
  proposal, aggregate retrieval scores may choose optional follow-up pairings; this adaptive use
  must be disclosed in the final analysis.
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
