from .abc import KeyFrameDetector
from pathlib import Path
import polars as pl
import cv2
import numpy as np
import peakutils
from .input_adapter import InputAdapter

def scale(img, xScale, yScale):
    res = cv2.resize(img, None, fx=xScale, fy=yScale, interpolation=cv2.INTER_AREA)
    return res

def convert_frame_to_grayscale(frame):
    grayframe = None
    gray = None
    if frame is not None:
        cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = scale(gray, 1, 1)
        grayframe = scale(gray, 1, 1)
        gray = cv2.GaussianBlur(gray, (9, 9), 0.0)
    return grayframe, gray


class KeyFrameDiffPeak(KeyFrameDetector):
    def __init__(self, input_adapter: InputAdapter, threshold = 0.3):
        assert 0.0 <= threshold <= 1.0, "threshold must be between 0 and 1"
        super().__init__(input_adapter)
        self.threshold = threshold
    
    def find_keyframes(self) -> pl.DataFrame:
        lastFrame = None
        lstdiffMag = []
        
        # while True:
        #     ret, frame = self.cap.read()
        #     if not ret:
        #         break
        #     _, blur_gray = convert_frame_to_grayscale(frame)
        #     if lastFrame is None:
        #         lastFrame = blur_gray
            
        #     diff = cv2.subtract(blur_gray, lastFrame)
        #     diffMag = cv2.countNonZero(diff)
        #     lstdiffMag.append(diffMag)
        for frame in self.input_adapter:
            _, blur_gray = convert_frame_to_grayscale(frame)
            if lastFrame is None:
                lastFrame = blur_gray

            diff = cv2.subtract(blur_gray, lastFrame)
            diffMag = cv2.countNonZero(diff)
            lstdiffMag.append(diffMag)
        
        y = np.array(lstdiffMag)
        base = peakutils.baseline(y, 2)
        indices = peakutils.indexes(y-base, self.threshold, min_dist=1)
        keyframe = [False] * len(lstdiffMag)
        keyframe[0] = True
        for i in indices:
            keyframe[i] = True
        return pl.DataFrame({
            "idx": range(len(lstdiffMag)),
            "score": lstdiffMag,
            "keyframe": keyframe
        })