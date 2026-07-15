from .abc import KeyFrameDetector
from pathlib import Path
import polars as pl
from step_utils import img_ssim
from .input_adapter import InputAdapter

class KeyFrameSSIMThreshold(KeyFrameDetector):
    """Keyframe selector using SSIM threshold."""
    def __init__(self, input_adapter: InputAdapter, threshold: float, frame2frame: bool = True):
        """
        Create KeyFrameSSIMThreshold object.

        Args:
            video_path (Path): video path
            threshold (float): ssim threshold [0.0, 1.0]
            frame2frame (bool, optional): detect keyframe by frame to frame. Defaults to True.
        """
        assert 0.0 <= threshold <= 1.0, "threshold must be in [0.0, 1.0]"
        super().__init__(input_adapter)
        self.threshold = threshold
        self.frame2frame = frame2frame
        
    
    def find_keyframes(self) -> pl.DataFrame:
        """

        Returns:
            pl.DataFrame: Result of keyframe detection.
        """
        former_frame = None
        idx = 0
        keyframes = []
        # while True:
        #     ret, current_frame = self.cap.read()
        #     if not ret:
        #         break
        #     item = {"idx": idx, "score": 0.0, "keyframe": False}
            
        #     if former_frame is None:
        #         former_frame = current_frame
        #         item["keyframe"] = True
        #     else:
        #         score = img_ssim(former_frame, current_frame)
        #         item["score"] = score
        #         if self.frame2frame:
        #             if score <= self.threshold:
        #                 item["keyframe"] = True
        #             former_frame = current_frame
        #         else:
        #             if score <= self.threshold:
        #                 item["keyframe"] = True
        #                 former_frame = current_frame
        #     keyframes.append(item)
        #     idx += 1
        for idx, current_frame in enumerate(self.input_adapter):
            item = {"idx": idx, "score": 0.0, "keyframe": False}

            if former_frame is None:
                former_frame = current_frame
                item["keyframe"] = True
            else:
                score = img_ssim(former_frame, current_frame)
                item["score"] = score
                if self.frame2frame:
                    if score <= self.threshold:
                        item["keyframe"] = True
                    former_frame = current_frame
                else:
                    if score <= self.threshold:
                        item["keyframe"] = True
                        former_frame = current_frame
            keyframes.append(item)
        return pl.DataFrame(keyframes)
