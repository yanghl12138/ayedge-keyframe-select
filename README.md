## Causal Keyframe Policies

`keyframe.policy_cli` generates one `aye-edge-video-v1` decision row per source
frame from a frozen frame-manifest JSONL. It reads the accepted converter rows
directly (`id`, `frame_index`, optional `frame_rate`) when `--dataset` and
`--split` are supplied, or already-normalized V1 rows without those flags. The
decision manifest SHA256 is always computed from the source manifest file. It
preserves source identifiers and records `input_file_name`,
`input_source_path`, and `input_fps` as diagnostics alongside the required
decision schema fields.

```bash
uv run python -m keyframe.policy_cli \
  --manifest /path/to/frames.jsonl \
  --image-root /path/to/images \
  --dataset imagenet_vid --split val \
  --output outputs/static_ssim_0.6.jsonl \
  --policy ssim --value 0.6
```

Supported frozen P13/P33 policies are `all_frames`, `fixed_interval` with
values `2`, `4`, and `8`, `ssim` with thresholds `0.5`, `0.6`, and `0.7`, and
`reducto_diffpeak` with thresholds `0.3`, `0.5`, and `0.7`. SSIM and
Reducto-style DiffPeak compare only the current frame and the most recently
selected keyframe; the reference changes only after a selection. Empty inputs
produce an empty JSONL, while non-empty videos must begin at frame zero and
have contiguous frame indices.

`generate_keyframe_list.py` remains only for legacy parquet outputs. New
evaluation and simulator inputs must use the JSONL decision manifests.
