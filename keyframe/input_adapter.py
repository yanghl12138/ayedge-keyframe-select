from abc import ABC, abstractmethod
from pathlib import Path
import cv2
from typing import TypedDict

class InputArgs(TypedDict):
    type: str
    input_path: str

class InputAdapter(ABC):
    
    @abstractmethod
    def __iter__(self):
        pass
    
    @abstractmethod
    def __next__(self):
        pass
    
    @staticmethod
    def create(args_dict: InputArgs) -> 'InputAdapter':
        if args_dict["type"] == "video":
            return VideoAdapter(Path(args_dict["input_path"]))
        elif args_dict["type"] == "image":
            return ImageAdapter(Path(args_dict["input_path"]))
        else:
            raise ValueError("Invalid input type")
    
class VideoAdapter(InputAdapter):
    def __init__(self, video_path: Path):
        self.video_path = video_path
        self.cap = None
    
    def __iter__(self):
        self.cap = cv2.VideoCapture(str(self.video_path))
        return self

    def __next__(self):
        ret, frame = self.cap.read()
        if not ret:
            raise StopIteration
        return frame

class ImageAdapter(InputAdapter):
    def __init__(self, img_dir_path: Path):
        self.img_dir_path = img_dir_path
        self.img_paths = list(self.img_dir_path.glob("*.jpg"))
        self.img_paths.sort()
        self.idx = 0

    def __iter__(self):
        self.idx = 0
        return self

    def __next__(self):
        if self.idx >= len(self.img_paths):
            raise StopIteration
        img_path = self.img_paths[self.idx]
        img = cv2.imread(img_path)
        self.idx += 1
        return img