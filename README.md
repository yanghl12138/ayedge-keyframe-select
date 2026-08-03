## Keyframe Policies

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
`reducto_diffpeak` with thresholds `0.3`, `0.5`, and `0.7`. SSIM remains a
streaming causal policy that compares the current frame with the most recently
selected keyframe. DiffPeak is the restored whole-video legacy algorithm from
the parent of `cce3dcd`: for each complete video it converts frames to
grayscale, applies `GaussianBlur(9,9)`, keeps the first frame as the fixed
reference, builds a `cv2.subtract` plus `countNonZero` difference curve, runs
`peakutils.baseline(y, 2)`, and selects
`peakutils.indexes(y - base, threshold, min_dist=1)` with PeakUtils' relative
normalized threshold semantics. Empty inputs produce an empty JSONL, while
non-empty videos must begin at frame zero and have contiguous frame indices.

`ssim_frame2frame` is a separate supplemental reference-update-rule ablation
with the same permitted thresholds. It compares each frame only with the
immediately preceding source frame and advances that reference after every
source frame, whether selected or skipped. Its decision rows retain the common
`aye-edge-video-v1` schema for evaluator compatibility while adding the
`aye-edge-ssim-frame2frame-policy-v1` policy-semantics schema and
`previous_source_frame` metadata. It is not part of the frozen P13/P33 suite
and must be generated into a separate output namespace.

## Production Frozen Suites

The UA-DETRAC `dev_val` and ImageNet VID `val` production suites run all ten
frozen policies with one source-image decode per frame. The runner buffers one
complete video before writing decisions, because DiffPeak is a whole-video
peak-picking policy. Each policy JSONL is byte-equivalent to a corresponding
single-policy run. Both tracked configs fix seed `42`, native source-image
decoding with OpenCV BGR color mode, and no resize or crop.

```bash
uv run python -m keyframe.policy_suite_cli \
  --config configs/ua_detrac_dev_val_frozen_policy_suite.json
```

For regenerated UA/VID training or validation decisions with the restored
whole-video DiffPeak implementation, use the `global_diffpeak_20260723`
configs. They publish to distinct output directories and do not overwrite the
older frozen outputs:

```bash
uv run python -m keyframe.policy_suite_cli \
  --config configs/ua_detrac_dev_val_global_diffpeak_policy_suite.json
```

The runner refuses an existing output directory. It first writes an untracked
sibling staging directory and atomically renames it to
`outputs/ua_detrac_dev_val_frozen_p13_p33` only after all ten JSONLs and
`suite_summary.json` are complete. The summary records source manifest and
config SHA256s, the clean Git commit frozen at launch, per-policy run/config
hashes, row and selected counts, processed-frame ratios, output SHA256s, and
the decoding contract. Production launch is refused when the Git worktree is
dirty or HEAD changes during launch provenance capture.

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

## ImageNet VID Frozen Suite

The VID config additionally fails closed unless the source manifest SHA256 is
`d8a5f74c756c7538cd9d8937b9dfd535b32597c52e3b5100b3cbc697f54a8388`
and the decoded manifest stream contains exactly `176126` rows.

```bash
uv run python -m keyframe.policy_suite_cli \
  --config configs/imagenet_vid_val_frozen_policy_suite.json
```

Run it detached with:

```bash
screen -dmS imagenet_vid_kfsuite_val bash -lc '
  cd /home/yang/projects/ayedge/keyframe_select &&
  ./scripts/run_imagenet_vid_val_frozen_policy_suite.sh
'
```

The script logs to `logs/imagenet_vid_val_frozen_policy_suite.log` and publishes
only to `outputs/imagenet_vid_val_frozen_p13_p33` after all checks succeed.

`generate_keyframe_list.py` remains only for legacy parquet outputs. New
evaluation and simulator inputs must use the JSONL decision manifests.
