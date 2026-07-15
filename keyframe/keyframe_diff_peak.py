from __future__ import annotations

import cv2
import numpy as np
import polars as pl

from .abc import KeyFrameDetector
from .input_adapter import InputAdapter


def diffpeak_score(reference_frame: np.ndarray, current_frame: np.ndarray) -> float:
    """Causal normalized pixel-change score used for Reducto-style DiffPeak."""
    reference_gray = cv2.cvtColor(reference_frame, cv2.COLOR_BGR2GRAY)
    current_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.absdiff(reference_gray, current_gray).mean() / 255.0)


class KeyFrameDiffPeak(KeyFrameDetector):
    """Legacy dataframe adapter for the causal Reducto-style DiffPeak policy."""

    def __init__(self, input_adapter: InputAdapter, threshold: float = 0.3):
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        super().__init__(input_adapter)
        self.threshold = threshold

    def find_keyframes(self) -> pl.DataFrame:
        last_selected_frame: np.ndarray | None = None
        rows: list[dict[str, int | float | bool]] = []
        for idx, frame in enumerate(self.input_adapter):
            if last_selected_frame is None:
                rows.append({"frame_id": idx, "score": 0.0, "keyframe": True})
                last_selected_frame = frame
                continue
            score = diffpeak_score(last_selected_frame, frame)
            selected = score >= self.threshold
            rows.append({"frame_id": idx, "score": score, "keyframe": selected})
            if selected:
                last_selected_frame = frame
        return pl.DataFrame(rows, schema={"frame_id": pl.Int64, "score": pl.Float64, "keyframe": pl.Boolean})
