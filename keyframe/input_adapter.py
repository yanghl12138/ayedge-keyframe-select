from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterator, TypedDict

import cv2
import numpy as np


class InputArgs(TypedDict):
    type: str
    input_path: str


@dataclass(frozen=True)
class FrameMetadata:
    """Metadata retained with a decoded source frame for policy manifests."""

    dataset: str
    split: str
    video_id: str
    frame_id: str
    image_id: int
    frame_index: int
    timestamp_ms: float
    fps: float
    file_name: str
    source_path: str
    manifest_sha256: str

    @classmethod
    def from_manifest(cls, row: dict[str, Any], source_path: Path) -> "FrameMetadata":
        required = (
            "schema_version",
            "dataset",
            "split",
            "video_id",
            "frame_id",
            "image_id",
            "frame_index",
            "timestamp_ms",
            "fps",
            "file_name",
            "manifest_sha256",
        )
        missing = [name for name in required if name not in row]
        if missing:
            raise ValueError(f"frame manifest row is missing required fields: {missing}")
        if row["schema_version"] != "aye-edge-video-v1":
            raise ValueError("frame manifest schema_version must be aye-edge-video-v1")
        return cls(
            dataset=str(row["dataset"]),
            split=str(row["split"]),
            video_id=str(row["video_id"]),
            frame_id=str(row["frame_id"]),
            image_id=int(row["image_id"]),
            frame_index=int(row["frame_index"]),
            timestamp_ms=float(row["timestamp_ms"]),
            fps=float(row["fps"]),
            file_name=str(row["file_name"]),
            source_path=str(source_path),
            manifest_sha256=str(row["manifest_sha256"]),
        )


@dataclass(frozen=True)
class FramePacket:
    frame: np.ndarray
    metadata: FrameMetadata


class InputAdapter(ABC):
    @abstractmethod
    def __iter__(self) -> "InputAdapter":
        pass

    @abstractmethod
    def __next__(self) -> np.ndarray:
        pass

    def iter_packets(self) -> Iterator[FramePacket]:
        """Yield decoded frames with stable identifiers for normalized policies."""
        raise NotImplementedError(f"{type(self).__name__} does not expose frame metadata")

    @staticmethod
    def create(args_dict: InputArgs) -> "InputAdapter":
        if args_dict["type"] == "video":
            return VideoAdapter(Path(args_dict["input_path"]))
        if args_dict["type"] == "image":
            return ImageAdapter(Path(args_dict["input_path"]))
        raise ValueError("Invalid input type")


class VideoAdapter(InputAdapter):
    def __init__(self, video_path: Path):
        self.video_path = video_path
        self.cap: cv2.VideoCapture | None = None

    def __iter__(self) -> "VideoAdapter":
        self.cap = cv2.VideoCapture(str(self.video_path))
        return self

    def __next__(self) -> np.ndarray:
        if self.cap is None:
            self.__iter__()
        assert self.cap is not None
        ret, frame = self.cap.read()
        if not ret:
            self.cap.release()
            raise StopIteration
        return frame

    def iter_packets(self) -> Iterator[FramePacket]:
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise ValueError(f"cannot open video: {self.video_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        frame_index = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    return
                yield FramePacket(
                    frame=frame,
                    metadata=FrameMetadata(
                        dataset="legacy",
                        split="unspecified",
                        video_id=self.video_path.stem,
                        frame_id=str(frame_index),
                        image_id=frame_index,
                        frame_index=frame_index,
                        timestamp_ms=frame_index * 1000.0 / fps,
                        fps=fps,
                        file_name=self.video_path.name,
                        source_path=str(self.video_path),
                        manifest_sha256="legacy-unversioned",
                    ),
                )
                frame_index += 1
        finally:
            cap.release()


class ImageAdapter(InputAdapter):
    def __init__(self, img_dir_path: Path):
        self.img_dir_path = img_dir_path
        self.img_paths = sorted(self.img_dir_path.glob("*.jpg"))
        self.idx = 0

    def __iter__(self) -> "ImageAdapter":
        self.idx = 0
        return self

    def __next__(self) -> np.ndarray:
        if self.idx >= len(self.img_paths):
            raise StopIteration
        img_path = self.img_paths[self.idx]
        img = cv2.imread(str(img_path))
        self.idx += 1
        if img is None:
            raise ValueError(f"cannot read image: {img_path}")
        return img

    def iter_packets(self) -> Iterator[FramePacket]:
        for frame_index, img_path in enumerate(self.img_paths):
            frame = cv2.imread(str(img_path))
            if frame is None:
                raise ValueError(f"cannot read image: {img_path}")
            yield FramePacket(
                frame=frame,
                metadata=FrameMetadata(
                    dataset="legacy",
                    split="unspecified",
                    video_id=self.img_dir_path.name,
                    frame_id=img_path.stem,
                    image_id=frame_index,
                    frame_index=frame_index,
                    timestamp_ms=frame_index * 1000.0 / 30.0,
                    fps=30.0,
                    file_name=img_path.name,
                    source_path=str(img_path),
                    manifest_sha256="legacy-unversioned",
                ),
            )


class ManifestAdapter:
    """Decode images listed by an `aye-edge-video-v1` frame manifest."""

    def __init__(self, manifest_path: Path, image_root: Path):
        self.manifest_path = manifest_path
        self.image_root = image_root

    def iter_packets(self) -> Iterator[FramePacket]:
        for line_number, raw_line in enumerate(self.manifest_path.read_text().splitlines(), start=1):
            if not raw_line.strip():
                continue
            try:
                row = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on manifest line {line_number}") from exc
            file_name = row.get("file_name")
            if not isinstance(file_name, str):
                raise ValueError(f"manifest line {line_number} has no string file_name")
            source_path = self.image_root / file_name
            frame = cv2.imread(str(source_path))
            if frame is None:
                raise ValueError(f"cannot read manifest image on line {line_number}: {source_path}")
            yield FramePacket(frame=frame, metadata=FrameMetadata.from_manifest(row, source_path))
