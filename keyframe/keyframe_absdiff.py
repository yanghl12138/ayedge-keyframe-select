from .abc import KeyFrameDetector
from pathlib import Path
import polars as pl
import cv2
import numpy as np
from .input_adapter import InputAdapter


class KeyFrameAbsDiff(KeyFrameDetector):
    def __init__(self, input_adapter: InputAdapter, threshold: int):
        super().__init__(input_adapter)
        self.threshold = threshold

    def find_keyframes(self) -> pl.DataFrame:
        former_frame = None
        idx = 0
        keyframes = []
        
        for idx, current_frame in enumerate(self.input_adapter):
            item = {"idx": idx, "score": 0, "keyframe": False}
            
            if former_frame is None:
                former_frame = current_frame
                item["keyframe"] = True
                keyframes.append(item)
                idx += 1
                continue

            diff = cv2.absdiff(former_frame, current_frame)
            non_zero_count = np.count_nonzero(diff)
            item["score"] = non_zero_count
            if non_zero_count > self.threshold:
                item["keyframe"] = True
            former_frame = current_frame
            keyframes.append(item)
        
        # while True:
        #     ret, current_frame = self.cap.read()
        #     if not ret:
        #         break
        #     item = {"idx": idx, "score": 0, "keyframe": False}
            
        #     if former_frame is None:
        #         former_frame = current_frame
        #         item["keyframe"] = True
        #         keyframes.append(item)
        #         idx += 1
        #         continue
            
        #     diff = cv2.absdiff(former_frame, current_frame)
        #     non_zero_count = np.count_nonzero(diff)
        #     item["score"] = non_zero_count
        #     if non_zero_count > self.threshold:
        #         item["keyframe"] = True
        #     former_frame = current_frame
        #     keyframes.append(item)
        #     idx += 1
        return pl.DataFrame(keyframes)