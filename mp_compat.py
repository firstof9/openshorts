"""Compatibility shim for MediaPipe Tasks API (mediapipe >= 0.10.30 / 1.x).

Provides drop-in replacements for ``mp.solutions.face_detection.FaceDetection``
and ``mp.solutions.selfie_segmentation.SelfieSegmentation`` backed by
``mediapipe.tasks.python.vision.FaceDetector`` and ``ImageSegmenter``.
"""

from __future__ import annotations

import os
import threading
import urllib.request
from dataclasses import dataclass
from typing import List, Optional

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

_MODEL_URLS = {
    "blaze_face_short_range.tflite": (
        "https://storage.googleapis.com/mediapipe-models/face_detector/"
        "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
    ),
    "selfie_segmenter.tflite": (
        "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
        "selfie_segmenter/float16/latest/selfie_segmenter.tflite"
    ),
}

_DOWNLOAD_LOCK = threading.Lock()


def _model_dir() -> str:
    env_dir = os.environ.get("MEDIAPIPE_MODEL_DIR")
    if env_dir:
        return env_dir
    app_cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache", "mediapipe")
    return app_cache


def _ensure_model(filename: str) -> str:
    path = os.path.join(_model_dir(), filename)
    if os.path.isfile(path) and os.path.getsize(path) > 0:
        return path
    with _DOWNLOAD_LOCK:
        if os.path.isfile(path) and os.path.getsize(path) > 0:
            return path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.tmp.{os.getpid()}"
        urllib.request.urlretrieve(_MODEL_URLS[filename], tmp)
        os.replace(tmp, path)
    return path


def ensure_models() -> None:
    """Pre-download MediaPipe Tasks models (used during Docker image build)."""
    for name in _MODEL_URLS:
        _ensure_model(name)


@dataclass
class _RelativeBoundingBox:
    xmin: float
    ymin: float
    width: float
    height: float


@dataclass
class _LocationData:
    relative_bounding_box: _RelativeBoundingBox


@dataclass
class _Detection:
    location_data: _LocationData


@dataclass
class _FaceDetectionResult:
    detections: Optional[List[_Detection]]


@dataclass
class _SegmentationResult:
    segmentation_mask: np.ndarray


class FaceDetection:
    """Drop-in replacement for ``mp.solutions.face_detection.FaceDetection``."""

    def __init__(self, model_selection: int = 1, min_detection_confidence: float = 0.5):
        model_path = _ensure_model("blaze_face_short_range.tflite")
        options = mp_vision.FaceDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            min_detection_confidence=min_detection_confidence,
        )
        self._detector = mp_vision.FaceDetector.create_from_options(options)

    def process(self, rgb_frame: np.ndarray) -> _FaceDetectionResult:
        h, w = rgb_frame.shape[:2]
        if not rgb_frame.flags.c_contiguous:
            rgb_frame = np.ascontiguousarray(rgb_frame)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        res = self._detector.detect(mp_image)
        if not res.detections:
            return _FaceDetectionResult(detections=None)
        detections: List[_Detection] = []
        for det in res.detections:
            bb = det.bounding_box
            detections.append(
                _Detection(
                    location_data=_LocationData(
                        relative_bounding_box=_RelativeBoundingBox(
                            xmin=bb.origin_x / w,
                            ymin=bb.origin_y / h,
                            width=bb.width / w,
                            height=bb.height / h,
                        )
                    )
                )
            )
        return _FaceDetectionResult(detections=detections)

    def close(self) -> None:
        self._detector.close()


class SelfieSegmentation:
    """Drop-in replacement for ``mp.solutions.selfie_segmentation.SelfieSegmentation``."""

    def __init__(self, model_selection: int = 0):
        model_path = _ensure_model("selfie_segmenter.tflite")
        options = mp_vision.ImageSegmenterOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            output_category_mask=False,
            output_confidence_masks=True,
        )
        self._segmenter = mp_vision.ImageSegmenter.create_from_options(options)

    def process(self, rgb_frame: np.ndarray) -> _SegmentationResult:
        if not rgb_frame.flags.c_contiguous:
            rgb_frame = np.ascontiguousarray(rgb_frame)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        res = self._segmenter.segment(mp_image)
        # selfie_segmenter returns [background, person] or [person]; last is foreground.
        mask = res.confidence_masks[-1].numpy_view()
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        return _SegmentationResult(segmentation_mask=np.array(mask, dtype=np.float32, copy=True))

    def close(self) -> None:
        self._segmenter.close()
