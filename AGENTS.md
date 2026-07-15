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

If data paths are not aligned with the repo root, update the script paths or add symlinks before running.
