# AGENTS.md

## Project
This repo runs frame filtering / keyframe selection experiments on BDD100K.

Main detectors:
- `ssim_threshold`
- `diff_peak`

Legacy / additional detectors still present:
- `absdiff`
- `shotdetector`

## Data Layout
The actual datasets live under `~/datasets/`:
- `~/datasets/bdd100k/image/val`
- `~/datasets/subset_200/video`

Observed contents:
- BDD100K val image set: `10000` JPGs
- subset_200 video set: `200` MOVs

Repo-local sample data also exists:
- `bdd100k_sample/`
- `bdd100k_sample_2/`

## Entry Points
- `main_val.py`
  - Runs image-based experiments on BDD100K val
  - Writes to `results_val/ssim_threshold/` and `results_val/diff_peak/`

- `main.py`
  - Runs video experiments on `subset_200/video`
  - Currently enabled path is `diff_peak` only
  - Writes to `results_200/diffpeak/`

- `mainv2.py`
  - Older direct SSIM script
  - Writes to `results_03/`

## Pipeline
- `keyframe/abc.py` defines `KeyFrameDetector` and `KeyFrameDetector.create()`
- `keyframe/input_adapter.py` creates either `VideoAdapter` or `ImageAdapter`
- Detectors implement `find_keyframes()` and return a `polars.DataFrame`
- Result files are usually written as:
  - per-video `.parquet`
  - per-video `.json` with detector args / metadata

## Aggregation Scripts
- `gather.py`
  - Merges per-video parquet/json results into a single parquet/xlsx

- `gatherv2.py`
  - Older aggregation path for `results_03`

- `generate_keyframe_list.py`
  - Converts selected keyframes into filename lists

## Known Issues
- `keyframe/keyframe_diff_peak.py` keeps `lastFrame` fixed at the first frame; it does not update per iteration. Check whether that is intentional.
- `generate_keyframe_list.py` uses `df1` in the diffpeak section where `df2` was likely intended.
- Several paths in scripts are relative and assume the working directory is the repo root.

## Typical Commands
```bash
uv run python main_val.py
uv run python main.py
uv run python gather.py
uv run python generate_keyframe_list.py
```

## P35 Training-Calibration Suites

P35 queue-feasibility calibration uses only the authoritative training manifests:

- UA-DETRAC: `frames.dev_train.jsonl` with
  `/home/yang/datasets/UA-DETRAC/DETRAC-Images/DETRAC-Images`
- ImageNet VID: `frames.train.jsonl` with
  `/home/yang/datasets/ILSVRC2015/Data/VID`

The P35 configs contain the nine non-All-Frames frozen policies only. Use
`scripts/run_p35_training_calibration_policy_suites.sh --print-screen-command`
to obtain the named detached command. The launcher refuses an existing log or
output directory and records source manifest, config, output, and Git
provenance. Do not reuse its outputs as validation accuracy evidence.

If data paths are not aligned with the repo root, update the script paths or add symlinks before running.

### P35 Retry Namespace

The failed first calibration evidence remains immutable at
`logs/p35_training_calibration_policy_suites.log` and
`outputs/.ua_detrac_dev_train_p35_training_calibration.staging-2b9ee0cc2ef3403eb9bc18e60bda64fa`.
The provenance-distinct retry is `retry_20260716`: use only
`scripts/run_p35_training_calibration_policy_suites_retry_20260716.sh` and its
two matching configs. It requires `--expected-launch-commit <HEAD>` and refuses
old accepted-output or retry-namespace collisions. The rendered command uses
`screen -L -Logfile` with
`logs/p35_training_calibration_policy_suites_retry_20260716.screen.log`.
External preflight rejects an existing named screen; foreground execution
requires that exact screen name in `STY`. Render and preflight before an
authorized external screen launch; do not delete, move, or modify the first
log, staging directory, or the recorded failed retry evidence at commit
`1c46002085aa260336c1a89b3bec7654a567e22e`.

### P35 VID Parallel Namespace

The accepted UA-DETRAC retry output remains in
`outputs/ua_detrac_dev_train_p35_training_calibration_retry_20260716`. The
cancelled serial ImageNet VID retry log/screen log remain preserved under the
`retry_20260716` names. The replacement ImageNet VID training-calibration path
is `parallel_20260716`: use only
`scripts/run_p35_training_calibration_vid_parallel_20260716.sh` with
`configs/imagenet_vid_train_p35_training_calibration_parallel_20260716_policy_suite.json`.
It requires `--expected-launch-commit <HEAD>`, eight complete-video shards, the
frozen nine non-All-Frames policies, 1,122,397 source rows, and 3,862 source
videos. Render and preflight before an authorized external screen launch; do
not reuse or overwrite any `parallel_20260716` log, output, hidden staging
directory, or screen session.

### P35 VID Parallel R1 Namespace

The first parallel namespace is consumed by the non-defective but incorrectly
monitored launch. Its logs, any output or hidden staging evidence, the
cancelled serial VID retry logs, and accepted UA retry output remain immutable.
The provenance-distinct replacement is `parallel_r1_20260716`: use only
`scripts/run_p35_training_calibration_vid_parallel_r1_20260716.sh` with
`configs/imagenet_vid_train_p35_training_calibration_parallel_r1_20260716_policy_suite.json`.
It requires `--expected-launch-commit <HEAD>`, eight workers, seed 42, the
frozen nine non-All-Frames policies, and the exact VID manifest hash, row, and
video identities. Render and preflight before an authorized external screen
launch; do not launch from this preparation commit until independent read-only
review accepts it.

### P35 VID Parallel R2 Namespace

The R1 namespace is consumed by a completed preparation/launch attempt whose
operator-facing progress signal was insufficient. The provenance-distinct
progress-log replacement is `parallel_r2_20260716`: use only
`scripts/run_p35_training_calibration_vid_parallel_r2_20260716.sh` with
`configs/imagenet_vid_train_p35_training_calibration_parallel_r2_20260716_policy_suite.json`.
It preserves the R1 manifest, SHA256, 1,122,397 rows, 3,862 videos, eight
workers, seed 42, and frozen nine non-All-Frames policies, and adds timestamped
main-process completed-video progress logging. It requires
`--expected-launch-commit <HEAD>` and refuses R2 log/output/hidden-staging
collisions while treating the failed initial serial evidence, serial retry
evidence, accepted UA retry output, first parallel evidence, and R1 evidence as
protected preserved inputs. Render and preflight before an authorized external
screen launch; do not production-launch R2 from the preparation commit until
independent read-only review accepts it.

### P35 VID Parallel R3 Resume Namespace

The R2 namespace is interrupted evidence and must remain immutable. The
provenance-distinct complete-video-boundary resume replacement is
`parallel_r3_resume_20260717`: use only
`scripts/run_p35_training_calibration_vid_parallel_r3_resume_20260717.sh` with
`configs/imagenet_vid_train_p35_training_calibration_parallel_r3_resume_20260717_policy_suite.json`.
It pins the R2 source staging directory
`outputs/.imagenet_vid_train_p35_training_calibration_parallel_r2_20260716.parallel-staging-5e3d26810deb411d992a8c3f6d1bf2d3`,
source config SHA256
`2b66d4b3a06881deb96becc2c0b6f8b66f0dd141efaac78b05d2cf7f29810d29`, source
commit `662e62a38dbaa88c8f2b136f907ce291b493570f`, and the accepted
conservative prefix of 1,794 videos / 502,119 rows. The logical config image
root remains `/home/yang/datasets/ILSVRC2015/Data/VID` so copied R2 rows and
new rows preserve identical provenance strings; the launcher passes the remote
physical decode root `/home/kokomi/datasets/ILSVRC2015/Data/VID` with
`--runtime-image-root`. Do not launch R3 until implementation review, Git sync,
and R2 staging transfer are accepted.
