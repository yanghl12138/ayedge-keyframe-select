from __future__ import annotations

from collections.abc import Iterable, Sequence

import cv2
import numpy as np
import peakutils
import polars as pl

from .abc import KeyFrameDetector
from .input_adapter import InputAdapter


def scale(img: np.ndarray, x_scale: float, y_scale: float) -> np.ndarray:
    return cv2.resize(img, None, fx=x_scale, fy=y_scale, interpolation=cv2.INTER_AREA)


def convert_frame_to_grayscale(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    grayframe = scale(gray, 1, 1)
    blur_gray = cv2.GaussianBlur(scale(gray, 1, 1), (9, 9), 0.0)
    return grayframe, blur_gray


def legacy_diffpeak_difference_curve(frames: Iterable[np.ndarray]) -> list[int]:
    """Return the cce3dcd-parent DiffPeak countNonZero curve.

    The reference is the first blurred grayscale frame in each video and is not
    updated after later keyframe selections.
    """
    last_frame: np.ndarray | None = None
    diff_magnitudes: list[int] = []
    for frame in frames:
        _, blur_gray = convert_frame_to_grayscale(frame)
        if last_frame is None:
            last_frame = blur_gray
        diff = cv2.subtract(blur_gray, last_frame)
        diff_magnitudes.append(int(cv2.countNonZero(diff)))
    return diff_magnitudes


def legacy_diffpeak_peak_indices(scores: Sequence[int | float], threshold: float) -> np.ndarray:
    """Run PeakUtils exactly as the old DiffPeak implementation did.

    `threshold` is the default PeakUtils relative normalized threshold
    (`thres_abs=False`), not an absolute pixel-difference or MAE threshold.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    y = np.asarray(scores, dtype=float)
    if y.size < 2:
        return np.array([], dtype=np.int64)
    base = peakutils.baseline(y, 2)
    return peakutils.indexes(y - base, threshold, min_dist=1)


def legacy_diffpeak_keyframe_mask_from_scores(scores: Sequence[int | float], threshold: float) -> list[bool]:
    keyframe = [False] * len(scores)
    if keyframe:
        keyframe[0] = True
    for index in legacy_diffpeak_peak_indices(scores, threshold):
        keyframe[int(index)] = True
    return keyframe


def legacy_diffpeak_keyframe_mask(frames: Iterable[np.ndarray], threshold: float) -> tuple[list[int], list[bool]]:
    scores = legacy_diffpeak_difference_curve(frames)
    return scores, legacy_diffpeak_keyframe_mask_from_scores(scores, threshold)


class KeyFrameDiffPeak(KeyFrameDetector):
    """Dataframe adapter for the cce3dcd-parent legacy DiffPeak algorithm."""

    def __init__(self, input_adapter: InputAdapter, threshold: float = 0.3):
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        super().__init__(input_adapter)
        self.threshold = threshold

    def find_keyframes(self) -> pl.DataFrame:
        scores, keyframe = legacy_diffpeak_keyframe_mask(iter(self.input_adapter), self.threshold)
        return pl.DataFrame(
            {"idx": range(len(scores)), "score": scores, "keyframe": keyframe},
            schema={"idx": pl.Int64, "score": pl.Int64, "keyframe": pl.Boolean},
        )
