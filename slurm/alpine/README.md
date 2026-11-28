# Alpine job scripts

These scripts run the study on CURC Alpine, one job per training run. Submit every job from the
repository root. The Slurm log path `artifacts/logs/` is relative to that folder.

## What runs

Every run trains for 40 epochs at 640×640 with batch 64, saves `final.pt`, and evaluates full
val2017 after each epoch. The batch size was measured on a Delta A40 (job 24034477): batch 64
peaked at 36 GB and took 1.70 s per step, while batch 96 ran out of memory. On the Alpine A100,
runs 01–08 took 0.78–0.81 s per step (P2: 1.04 s), or 2.5–3 hours per run with images staged on
local disk. Each script asks for 12 hours (QoS `gpu-normal`).

| Script | Selection | Preprocessing | Model seed |
|---|---|---|---|
| `run_01_…seed5942` | D1 random | P1 standard RGB | 5942 |
| `run_02_…seed5943` | D1 random | P1 | 5943 |
| `run_03_…seed5944` | D1 random | P1 | 5944 |
| `run_04_category_balanced…` | D2 category-balanced | P1 | 5942 |
| `run_05_visual_diversity…` | D3 visual diversity | P1 | 5942 |
| `run_06_caption_semantic_diversity…` | D4 caption-semantic | P1 | 5942 |
| `run_07_quality_aware_diversity…` | D5 quality-aware | P1 | 5942 |
| `run_08_random__aspect_ratio_preserving_rgb…` | D1 random | P2 letterbox + mask | 5942 |
| `run_09_random__random_resized_crop…` | D1 random | P3 random resized crop | 5942 |
| `run_10_random__color_contrast_normalization…` | D1 random | P4 white balance + contrast | 5942 |
| `run_11_random__rgb_plus_clip_features…` | D1 random | P5 RGB + frozen CLIP vector | 5942 |
| `run_12_random__random_resized_crop__seed5943` | D1 random | P3 | 5943 |
| `run_13_random__random_resized_crop__seed5944` | D1 random | P3 | 5944 |
| `run_14_category_balanced__random_resized_crop…` | D2 category-balanced | P3 | 5942 |
| `run_15_visual_diversity__random_resized_crop…` | D3 visual diversity | P3 | 5942 |
| `run_16_caption_semantic_diversity__random_resized_crop…` | D4 caption-semantic | P3 | 5942 |
| `run_17_quality_aware_diversity__random_resized_crop…` | D5 quality-aware | P3 | 5942 |
| `run_18_visual_diversity__standard_rgb__seed5943` | D3 visual diversity | P1 | 5943 |
| `run_19_visual_diversity__random_resized_crop__seed5943` | D3 visual diversity | P3 | 5943 |
| `run_20_caption_semantic_diversity__random_resized_crop__seed5943` | D4 caption-semantic | P3 | 5943 |
| `run_21_quality_aware_diversity__random_resized_crop__seed5943` | D5 quality-aware | P3 | 5943 |
| `run_22_caption_semantic_diversity__standard_rgb__seed5943` | D4 caption-semantic | P1 | 5943 |

Runs 12–18 are exploratory follow-ups, chosen after looking at the round-1 val2017 results
(`docs/results-round1.md`). Their results are in `docs/results-round2.md`. Runs 19–22 (round 3)
are second seeds for the single-seed diversity arms, chosen after looking at the round-2 results.

Run 11 (P5) needs the CLIP caches first (step 4 below). It stops before staging if they are
missing. A new arm needs one more `run_*.sbatch` file in the same format.

Results go to `artifacts/runs/<run_id>__seed<seed>/`. A job refuses to start if that folder
already holds a run, so a failed run must be deleted before it is resubmitted.

## Steps

CURC storage rules decide where things go:

| Location | Size | Backed up | Used here for |
|---|---|---|---|
| `/home/$USER` | 2 GB | Yes | Nothing; it is too small |
| `/projects/$USER` | 250 GB | Yes | The Python environment and a backup of finished results |
| `/scratch/alpine/$USER` | 10 TB | **No; files are deleted 90 days after creation** | The repository, COCO images, logs, and training runs |

CURC terminates jobs that do heavy I/O on `/home` or `/projects`. Reading 15,000 images for 40
epochs is heavy I/O, so the repository and data live in scratch. `env.sh` stops a job that is
submitted from `/home` or `/projects`.

Scratch is served over NFS, where opening a small file is slow: an I/O test (job 36356658) read
only about 20 images/s, and the probe ran input-bound at 7.2 s/step. So `run_training` first runs
`stage_images.py`, which extracts the run's 15,000 train images and all 5,000 val images from the
COCO zips in `data/raw/coco/downloads/` onto the node's local disk (`$SLURM_SCRATCH`, deleted when
the job ends), then trains with `--image-root` pointing there. Staging took 89 s (job 36359410), and
decoding from local disk ran at about 1,100 images/s. **Keep the zips:** every run reads them.

```bash
# 1. On a login node, clone into scratch.
mkdir -p /scratch/alpine/$USER && cd /scratch/alpine/$USER
git clone https://github.com/andrewwer416/CSCI5942-Final-Project---Image-Data-Curation.git mega
cd mega
git switch bill/alpine-jobs
mkdir -p artifacts/logs

# 2. One-time setup on a CPU node: Python environment, COCO download, manifests, file check.
#    Takes a few hours. The log should end with "== DONE" and every "valid": true.
sbatch slurm/alpine/00_setup.sbatch

# 3. Short GPU check: batch 64 must fit for both P1 and P2. The log should end with "probe OK".
sbatch slurm/alpine/01_probe.sbatch

# 4. For P5 only: unpack the CLIP caches into data/interim/visual/. Get clip-features.zip from
#    the handoff-clip-features-2026-11-25 release and check it against its SHA256.json;
#    the run re-verifies every hash when it loads the caches.

# 5. Submit every run that has no results yet (runs with results are skipped), or submit
#    them one at a time with sbatch.
bash slurm/alpine/submit_runs.sh

# Monitor
squeue -u $USER
tail -f artifacts/logs/mega-D1P1-s5942-<jobid>.out

# 6. When runs finish, copy results to /projects, which is backed up and never purged.
rsync -av artifacts/runs artifacts/logs /projects/$USER/mega-results/

# 7. Summarize: final-epoch Recall@K, D1xP1 seed spread, curves -> reports/results/
python3 scripts/analyze_runs.py --runs artifacts/runs
```

## Settings to check

- **Account.** Every script charges `ucb857_peak1`. To charge another account, override it on
  the command line, for example `sbatch --account=ucb-general slurm/alpine/01_probe.sbatch` or
  `bash slurm/alpine/submit_runs.sh --account=ucb-general`. List your accounts with
  `sacctmgr -p show associations user=$USER`.
- **CPU partition.** The setup job uses `acpu`. Alpine rejects jobs that name no partition.
- **GPU partition.** The scripts use `aa100`, whose GPUs are A100 **40 GB** (3 per node). QoS
  `gpu-normal` allows 24 h per job and at most 6 A100-40GB GPUs per user at a time, so runs beyond
  six wait for a free slot (in practice the shared pool is often full and fewer start at once). Batch 64 peaked at 36.2 GB on the A40, which is tight on 40 GB. If the probe runs out of memory at batch 64, use the
  48 GB L40 nodes for every run instead (`--partition=al40 --gres=gpu:l40:1`), so that all arms keep the same batch
  size. Command-line `sbatch` options override the `#SBATCH` lines.
- **Internet on compute nodes.** Checked on 2026-11-24 from an `acpu` node: the COCO and PyTorch
  download servers are reachable, so the setup job downloads by itself.
- **Python environment.** It is in `/projects/$USER/software/mega-env`, a conda Python 3.12 with
  the PyTorch cu128 wheel. The probe prints the torch build and fails early if CUDA is not usable.
