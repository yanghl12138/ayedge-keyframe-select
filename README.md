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

## UA-DETRAC Frozen Suite

The UA-DETRAC `dev_val` production suite runs all ten frozen policies in one
source-image decode pass. Each policy has independent causal reference state,
so its JSONL is byte-equivalent to a corresponding C3 single-policy run. The
tracked config fixes seed `42`, native source-image decoding with OpenCV BGR
color mode, and no resize or crop.

```bash
uv run python -m keyframe.policy_suite_cli \
  --config configs/ua_detrac_dev_val_frozen_policy_suite.json
```

The runner refuses an existing output directory. It first writes an untracked
sibling staging directory and atomically renames it to
`outputs/ua_detrac_dev_val_frozen_p13_p33` only after all ten JSONLs and
`suite_summary.json` are complete. The summary records source manifest and
config SHA256s, Git commit, per-policy run/config hashes, row and selected
counts, processed-frame ratios, output SHA256s, and the decoding contract.

Run the production command detached with:

```bash
screen -dmS ua_detrac_kfsuite_dev_val bash -lc '
  cd /home/yang/projects/ayedge/keyframe_select &&
  ./scripts/run_ua_detrac_dev_val_frozen_policy_suite.sh
'
```

The launch script records the exact command and Git commit in
`logs/ua_detrac_dev_val_frozen_policy_suite.log`; it does not overwrite a
published suite output.

`generate_keyframe_list.py` remains only for legacy parquet outputs. New
evaluation and simulator inputs must use the JSONL decision manifests.
