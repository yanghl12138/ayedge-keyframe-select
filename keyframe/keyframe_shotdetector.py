from .abc import KeyFrameDetector
from pathlib import Path
import polars as pl
import cv2
import numpy as np
from .input_adapter import InputAdapter

__hist_size__ = 128             # how many bins for each R,G,B histogram
__min_duration__ = 25           # if a shot has length less than this, merge it with others
__absolute_threshold__ = 1.0   # any transition must be no less than this threshold

class KeyFrameShotDetector(KeyFrameDetector):
    def __init__(self, input_adapter: InputAdapter, min_duration: int = __min_duration__, factor: int = 6):
        super().__init__(input_adapter)
        self.min_duration = min_duration
        self.factor = factor
    
    def find_keyframes(self) -> pl.DataFrame:
        hists = []
        # while True:
        #     success, frame = self.cap.read()
        #     if not success:
        #         break
        #     chists = [cv2.calcHist([frame], [c], None, [__hist_size__], [0,256]) \
        #                   for c in range(3)]
        #     chists = np.array([chist for chist in chists])
        #     hists.append(chists.flatten())
        for frame in self.input_adapter:
            chists = [cv2.calcHist([frame], [c], None, [__hist_size__], [0,256]) \
                          for c in range(3)]
            chists = np.array([chist for chist in chists])
            hists.append(chists.flatten())
        scores = [np.ndarray.sum(abs(pair[0] - pair[1])) for pair in zip(hists[1:], hists[:-1])] # frames - 1
        keyframe = [False] * len(scores)
        average_frame_div = sum(scores) / len(scores)
        for idx in range(len(scores)):
            if scores[idx] > self.factor * average_frame_div:
                keyframe[idx] = True
        scores = [0.0] + scores
        keyframe = [True] + keyframe
        return pl.DataFrame({
            "idx": range(len(scores)),
            "score": scores,
            "keyframe": keyframe
        })
        