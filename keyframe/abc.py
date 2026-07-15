from abc import ABC, abstractmethod
import polars as pl
from pathlib import Path
import cv2
from .input_adapter import InputAdapter, InputArgs
from typing import TypedDict
from copy import deepcopy
# from .keyframe_absdiff import KeyFrameAbsDiff
# from .keyframe_ssim_threshold import KeyFrameSSIMThreshold
# from .keyframe_shotdetector import KeyFrameShotDetector
# from .keyframe_diff_peak import KeyFrameDiffPeak


class KeyFrameDetectorConfig(TypedDict):
    type: str
    input_adapter: InputArgs
    args: dict

class KeyFrameDetector(ABC):
    def __init__(self, input_adapter: InputAdapter):
        self.input_adapter = input_adapter
    @abstractmethod
    def find_keyframes(self) -> pl.DataFrame:
        pass
    @staticmethod
    def create(keyframe_detector_config: KeyFrameDetectorConfig) -> 'KeyFrameDetector':
        kf_cls = None
        if keyframe_detector_config['type'] == 'absdiff':
            from .keyframe_absdiff import KeyFrameAbsDiff
            kf_cls = KeyFrameAbsDiff
        elif keyframe_detector_config['type'] == 'ssim_threshold':
            from .keyframe_ssim_threshold import KeyFrameSSIMThreshold
            kf_cls = KeyFrameSSIMThreshold
        elif keyframe_detector_config['type'] == 'shotdetector':
            from .keyframe_shotdetector import KeyFrameShotDetector
            kf_cls = KeyFrameShotDetector
        elif keyframe_detector_config['type'] == 'diff_peak':
            from .keyframe_diff_peak import KeyFrameDiffPeak
            kf_cls = KeyFrameDiffPeak
        else:
            raise ValueError(f'Unknown keyframe detector type: {keyframe_detector_config["type"]}')
        
        input_adapter = InputAdapter.create(keyframe_detector_config['input_adapter'])
        args = deepcopy(keyframe_detector_config['args'])
        args['input_adapter'] = input_adapter
        return kf_cls(**args)
        
        
    