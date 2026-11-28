# Project Status

**Last Updated**: 2026-11-28

## Current focus

Every selection (D1–D5) and preprocessing arm (P1–P5) is implemented and approved
(`docs/study-methods.md`). On Alpine, COCO is downloaded and validated, batch 64 fits
both P1 and P2, and all eleven first-round runs finished at 0.8 s/step without errors; results
are in `docs/results-round1.md`. P5 (CLIP features) and P3 (random resized crop) are the only
arms clearly above the baseline. The seven exploratory follow-up runs (12–18) also finished
(`docs/results-round2.md`): P3's gain holds over three seeds (+37%), and the diversity selections
still trail random selection under P3. Four round-3 runs (19–22, second seeds for D3–D5×P3 and
D4×P1) are queued. Next: write the report.

## Active work

| Task | Status | Notes |
|---|---|---|
| Annotation acquisition | Complete | Official 2017 archive checksum verified |
| Image acquisition | Partial | Andrew's machine: all 118,287 train and 5,000 val JPEGs, checksum-verified. Bill's laptop: smoke sample only (512 train / 128 val). Alpine: all downloaded and validated (job 36286482) |
| Canonical manifests | Complete | 118,287 train and 5,000 validation records |
| Random baseline selection | Complete | 15,000 records, seed 5942, stable-hash algorithm |
| Category-balance analysis | Complete | Real train-count grid recommends 2.5% threshold / 4× cap |
| Category-balanced selection | Complete | 15,000 unique images; 948 swaps (6.32%), 93.68% retained |
| Visual-diversity selection | Complete | k=50, duplicate cutoff 0.99; 13,073 replacements (87.153%) |
| Caption-semantic selection | Complete | Frozen MPNet, k=50; 13,116 replacements (87.44%) |
| Quality-aware selection | Complete | TOPIQ filter (worst 0.25% + <192 px) and λ=0.1099 quality term on D3 geometry; 6,012 differ from D3, 90.06% of D3 coverage gain kept |
| Recall@K evaluation | Complete | Both retrieval directions; hand-checked in unit tests |
| Standard RGB preprocessing (P1) | Complete | Direct resize, fixed scale to [-1, 1] |
| Aspect-ratio-preserving RGB (P2) | Complete | Centered letterbox, mid-gray padding, padding-only patches masked in attention; `docs/preprocessing-p2.md` |
| Random resized crop (P3) | Complete | Image-relative ratio ×0.8–1.25, area 50–100%, stateless crops, P1 evaluation; 95.5% caption-consistent in the train-only audit; `docs/preprocessing-p3.md` |
| Color and contrast normalization (P4) | Complete | Per-image Shades-of-Gray (p=6) white balance + luma 1–99% stretch, 2× caps, unfitted, same at evaluation; color-caption recall reported in every arm; `docs/preprocessing-p4.md` |
| RGB + CLIP features (P5) | Complete | Frozen OpenCLIP vector, late fusion `projection(LayerNorm(CLS + W·clip))`, no gate, paired init with P1; val2017 CLIP cache built; `docs/preprocessing-p5.md` |
| VLM model and training loop | Full runs done | 40-epoch runs on the Alpine A100 at batch 64: 0.78–0.81 s/step (P2 1.04 s), 2.5–3 h each |
| Alpine job scripts | All 11 first-round runs scripted; runs 01–08 done or running | `slurm/alpine/`: setup, batch probe, and one script per run: D1–D5×P1 (3 baseline seeds), D1×P2, and D1×P3–P5 (run 11 needs the CLIP caches). `submit_runs.sh` skips runs that already have results |

## Foundation progress

- [x] Extract assignment data requirements.
- [x] Define project layout and machine-readable experiment matrix.
- [x] Implement safe acquisition, manifests, provenance, and validation.
- [x] Implement deterministic random selection and caption sampling.
- [x] Add synthetic offline tests.
- [x] Download COCO annotations and build canonical manifests.
- [x] Generate and validate the shared 15,000-image baseline.
- [x] Calibrate, generate, and validate the category-balanced 15,000-image selection.
- [x] Download and checksum-verify all 118,287 `train2017` images.
- [x] Pin and smoke-test the frozen OpenCLIP + GPU FAISS environment.
- [x] Implement the model, training loop, P1 preprocessing, and Recall@K evaluation.
- [x] Smoke-test training on a real image sample.
- [x] Resolve and implement every selection (D1–D5) and preprocessing arm (P1–P5).
- [x] Download and checksum-verify val2017; build the val2017 CLIP cache.
- [x] Smoke-test all five arms end to end on real val2017 images.
- [x] Run the baseline (D1×P1) at full size on Alpine (3 seeds).

## Key metrics

| Metric | Current | Target |
|---|---:|---:|
| Initial run definitions | 9 | 9 |
| Initial runs completed | 9 of 9, plus 2 extra baseline seeds (`docs/results-round1.md`) | 9 |
| Follow-up runs completed | 7 of 7 (`docs/results-round2.md`) | 7 |
| Round-3 replicate runs completed | 0 of 4 (queued) | 4 |
| Canonical training images | 118,287 | 118,287 |
| Shared baseline images | 15,000 unique | 15,000 unique |
| Category-balanced images | 15,000 unique | 15,000 unique |
| Validation images | 5,000 | 5,000 |
| Captions retained per image | 5 | 5 |
| Synthetic tests | 128 passing in the locked environment | All passing |

## Approved training choices

Approved robustness addendum: run the D1×P1 baseline with model seeds 5942, 5943, and
5944, holding selection, caption sampling, and data-order seeds fixed. The extra two
runs supplement the nine-run primary matrix. Work ownership remains deferred.

See `docs/pr-1-consolidation.md` for proposed answers to PR #1, the distinction between
confirmed decisions and remaining design gaps, and the artifact handoff.
The local consolidation adds explicit model seeds, source hashes, selection validation,
and protection against overwriting completed runs. No full study training was launched.

Andrew approved these training defaults, including the bidirectional text tower,
constant learning rate without warmup/decay, and zero dropout. The study batch
size (64) is held fixed across compared arms.

| Choice | Value | Reason |
|---|---|---|
| Loss | Symmetric contrastive (as in CLIP), learnable temperature | Standard for image-text retrieval |
| Tokenizer | Own vocabulary from all train2017 captions, words seen at least 5 times (10,186 entries) | Needs no pretrained resources, never sees val2017, and is identical across selections |
| Optimizer | AdamW, lr 1e-4, weight decay 0.01 | Starting point; not tuned yet |
| Learning-rate schedule | Constant; no warmup or decay | Approved project setting |
| Dropout | 0.0 | Approved project setting |
| Pixel scaling for P1 | Fixed scale to [-1, 1] | Not fitted to data, so P4 remains a distinct configuration |
| Text pooling | Output at the `<eos>` position | Same as CLIP |
| Image encoder width | 768 dimensions, 12 heads | Standard ViT-B size |
| Mixed precision | On for GPU runs (`--no-amp` disables it) | Reduces GPU memory use |
| Batch size | 64 for every arm | Delta A40 probe (job 24034477), 640 px, AMP: batch 32 = 19.0 GB, 0.91 s/step; batch 64 = 36.2 GB, 1.70 s/step; batch 96 out of memory. About 5–6 h per 40-epoch run on an A40. Alpine A100 40 GB probe (job 36287488): P1 36.2 GB, P2 38.0 GB |

Proposal values are used as written: ViT-B/16 at 640×640, 12-layer text Transformer with d=512,
d_ff=2048, L=77, 40 epochs.

## Blockers

None.

## Next steps

1. Write the report from `docs/results-round1.md` and `docs/results-round2.md`.
2. Decide how to present P5, which uses pretrained CLIP knowledge that no other arm has. The
   report must label runs 12–18 exploratory and note that 7 follow-ups exceed the proposal's
   estimate of up to 5 (3 of them are extra seeds, 4 are new pairings). With round 3 there are
   11 follow-ups (7 extra seeds, 4 new pairings).
3. Delete the temporary `handoff-clip-features-2026-11-25` release (the caches are on Alpine and
   verified).

## Recent completions

### 2026-11-28 (Bill)

- Submitted round-3 runs 19–22 (jobs 36550803–06): D3×P3, D4×P3, D5×P3 and D4×P1, all model seed
  5943. Exploratory, chosen after the round-2 results. Decision rules, fixed before the results
  (final-epoch t2i R@10):
  - A D×P3 arm trails D1×P3 only if both of its seeds end below the D1×P3 seed minimum (0.0994).
    Seed 5942: D3 0.0957, D4 0.0879, D5 0.0928.
  - D4's drop under P1 holds if seed 5943 also ends below the D1×P1 minimum (0.0702). Seed 5942:
    0.0572.

- Runs 12–18 finished (jobs 36507114–20, 2.4–2.6 h each, no errors) and are backed up to
  `/projects/$USER/mega-results/`; metrics are in `results/round2/`.
- Decision rules (fixed before the results): P3 holds (D1×P3 seeds 0.1054, 0.0994, 0.1013, all
  above 0.0768; mean +37%). D3's drop holds (second seed 0.0628, below 0.0702). D3, D5 and D4 × P3
  end below the D1×P3 seed range (0.0957, 0.0928, 0.0879); D2×P3 (0.1055) matches D1×P3.
- `scripts/analyze_runs.py` takes several `--runs` folders and draws the P3 runs on their own chart.

### 2026-11-27 (Bill)

- Runs 09–11 finished (jobs 36428563–65, 2.4–2.7 h each, no errors) and are backed up to
  `/projects/$USER/mega-results/`; metrics added to `results/round1/`.
- D1×P5 reaches t2i R@10 0.411 (baseline mean 0.074); zeroing or shuffling the CLIP vector drops it
  to 0.017 and 0.006, so the model relies on CLIP. D1×P3 reaches 0.105 (+42%) and is still rising
  at epoch 40. D1×P4 is inside the baseline range, including on color-word recall.
- `scripts/analyze_runs.py` also draws the Recall@10 curves without P5, whose scale hides the
  other runs.
- Submitted follow-up runs 12–18: D1×P3 seeds 5943 and 5944, D2–D5×P3, and D3×P1 seed 5943.

### 2026-11-26 (Bill)

- Node-local staging confirmed on full runs: 110–280 s per run, then 0.78–0.81 s/step for P1 and
  1.04 s/step for P2 on the A100 40 GB (probe: 7.2 s/step). No run ran out of memory.
- D1×P1 (seeds 5942–5944) and D2×P1 finished; D3–D5×P1 and D1×P2 are running.
- Runs 01–08 finished (`docs/results-round1.md`): D3 and D4 score below the D1×P1 seed range
  (t2i R@10 0.061 and 0.057 against 0.070–0.077); D2, D5 and P2 are inside it. One seed each for
  D2–D5 and P2, so preliminary. Per-epoch metrics are committed in `results/round1/`; checkpoints
  and logs are backed up to `/projects/$USER/mega-results/`.
- P5's CLIP caches are on Alpine: archive SHA-256 matches, all six file hashes and both source
  manifest hashes verified. Runs 09–11 are submitted.
- Added `scripts/analyze_runs.py`: final-epoch and last-5-mean Recall@K, comparison with the D1×P1
  seed range, P5 diagnostics, curves.
- Added run scripts 09–11 for D1×P3, D1×P4, and D1×P5. Run 11 stops before staging if the CLIP
  caches are missing. `submit_runs.sh` now skips runs whose output folder already has results.

### 2026-11-25 (Bill)

- Alpine setup job (36286482): full COCO train and val downloaded, manifests built, and
  `vlm-data validate --check-files` passed (118,287 train, 5,000 val, five 15,000-image selections).
- Alpine probe (36287488, A100 PCIe 40 GB, batch 64, 20 steps): P1 peaks at 36.2 GB and P2 at
  38.0 GB, so batch 64 fits both. The eight runs D1–D5×P1 (D1 with seeds 5942–5944) and D1×P2 are
  queued behind it.

### 2026-11-21 to 11-25 (Andrew)

- **D5 quality-aware diversity:** TOPIQ-NR filter plus a quality bonus on D3's selector.
  6,012 images differ from D3. See `docs/quality-aware-selection.md`.
- **P2–P5:** implemented with decision records in `docs/preprocessing-p2.md` to `p5.md`, and an
  overview in `docs/study-methods.md`.
- **Evaluation:** every arm now also reports color-caption recall, and P5 adds zeroed and shuffled
  CLIP diagnostics.
- **val2017:** downloaded and verified, with its CLIP cache built. All five arms smoke-tested end
  to end on real images.
- **Handoff:** the CLIP caches are on a temporary GitHub release, verified by download and checksum.

### 2026-11-24 (Bill)

- Measured the study batch size on an NCSA Delta A40 with full COCO downloaded and validated there:
  batch 64 fits (36.2 GB, 1.70 s/step) and batch 96 does not.
- Added `slurm/alpine/`: a setup job, a batch-64 probe for P1 and P2, one script per study run, and
  a submit helper. `slurm/delta/` holds the Delta probe and training scripts.

### 2026-11-08 (Bill)

Added the training pipeline on top of the data layer. Nothing in `src/vlm_data/` or `configs/`
changed, and the data pipeline reproduced the recorded numbers on a second machine (948 swaps,
93.68% overlap, `validate` clean).

New files:

| File | Purpose |
|---|---|
| `src/vlm_train/metrics.py` | Recall@K in both directions; image→text counts the best of an image's five captions |
| `src/vlm_train/tokenizer.py` | Word-level vocabulary and caption encoding |
| `src/vlm_train/data.py` | P1 preprocessing and the train/eval datasets, using the existing `sample_caption` |
| `src/vlm_train/model.py` | ViT-B/16 image encoder, 12-layer text Transformer, contrastive loss |
| `src/vlm_train/train.py` | Training loop, per-epoch val2017 evaluation, run logging |
| `tests/test_metrics.py`, `tests/test_training_components.py` | 18 synthetic tests; skipped when PyTorch is not installed |

Changed files:

- `pyproject.toml`: added a `train` optional dependency group (PyTorch, Pillow, NumPy). The base
  install stays standard-library only.
- `Makefile`: added a `smoke-train` target.
- `README.md`: added install, training, and smoke-test instructions, and updated the status table.

Smoke-test results on an RTX A1000 Laptop GPU (4 GB). These only show that the code runs and can
learn. They are not experimental results.

| Check | Setup | Result |
|---|---|---|
| Full path, one epoch | 512 train / 128 val images, 224 px, batch 8 | Completes; 0.24 s/step, 2.5 GB peak; loss and Recall at chance level, as expected after 64 steps |
| Overfitting | 64 train images, 224 px, batch 8, 60 epochs | Mean training loss falls from 2.66 to 0.60 |
| Full resolution | 640 px, batch 2 | Fits, 2.9 GB peak |
| Full resolution | 640 px, batch 4 | Out of memory on this GPU |

### 2026-11-08 (Andrew)

- Pinned OpenCLIP `ViT-B-16` / `datacomp_xl_s13b_b90k` and its immutable weight provenance for
  visual selection.
- Chose global sparse facility-location selection, exact GPU FAISS neighbors, deterministic lazy
  greedy optimization, duplicate grouping, bounded outlier enrichment, and a 5% difference floor.
- Audited the local RTX 2080 / 30 GiB RAM machine and recorded the real-data calibration plan;
  empirical `k` and duplicate cutoff remain under real-data calibration.
- Downloaded the 19,336,861,798-byte `train2017` archive, verified its pinned SHA-256, extracted
  exactly 118,287 JPEGs, and retained download provenance.
- Locked and installed a CUDA 12.4 environment with frozen OpenCLIP and exact GPU FAISS; GPU and
  full offline test smoke checks pass.
- Completed all 118,287 frozen image embeddings and exact top-400 GPU neighbors with verified
  artifact hashes. The train-only benchmark selected AMP-FP16 / batch 256: 543.97 images/s,
  mean cosine drift 0.000002479, and top-50 overlap 99.785% against FP32.
- Completed frozen MPNet encoding of 591,435 captions without truncation, calibrated k=50,
  generated the caption-semantic 15k set, and passed all acceptance and canonical validation gates.
- Added full category allocation, language-proxy, caption agreement, redundancy, semantic-outlier,
  and visual cross-view diagnostics. The observed extreme-tail share is 7.32%, with no quota.
- Recorded the real caption sweep and tradeoffs in `docs/caption-semantic-results.md`.

### 2026-11-07

- Downloaded and checksum-verified the official COCO 2017 annotation archive.
- Built and validated canonical train/validation manifests and the shared random baseline.
- Added 25 offline tests covering provenance, determinism, category analysis, safe extraction, and
  tamper checks.
- Added train-only category-balance sensitivity analysis and selected 2.5% / 4× under a recorded
  14%-of-budget intervention-size rule plus a hard 5% minimum-change check.
- Replaced the provisional equalizing selector with versioned baseline repair, generated the real
  selection, and validated all 15,000 records.
