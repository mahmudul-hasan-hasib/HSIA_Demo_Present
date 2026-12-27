from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from config import (
    BEST_SHOT_INTERVAL_FRAMES,
    BBOX_EMA_ALPHA,
    BBOX_JUMP_THRESHOLD,
    CROP_SIZE,
    REID_GALLERY_MAX_SIZE,
    REID_GALLERY_THRESHOLD,
    REID_GALLERY_WINDOW_SEC,
)


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 1e-12 else arr


@dataclass
class _SmoothState:
    bbox: list[float]
    last_frame: int


class EmaBoxSmoother:
    """Per-track exponential moving average on [x1, y1, x2, y2].

    Resets when a track jumps more than BBOX_JUMP_THRESHOLD of the frame diagonal,
    which avoids dragging the smoothed box across an ID switch or teleport.
    """

    def __init__(
        self,
        alpha: float = BBOX_EMA_ALPHA,
        jump_threshold: float = BBOX_JUMP_THRESHOLD,
    ) -> None:
        self.alpha = alpha
        self.jump_threshold = jump_threshold
        self._states: dict[int, _SmoothState] = {}

    def reset(self, track_id: int) -> None:
        self._states.pop(track_id, None)

    def smooth(
        self,
        track_id: int,
        bbox: list[float],
        frame_idx: int,
        width: int,
        height: int,
    ) -> list[float]:
        state = self._states.get(track_id)
        diagonal = math.hypot(max(1, width), max(1, height))
        if state is None or frame_idx - state.last_frame > 10:
            self._states[track_id] = _SmoothState(list(bbox), frame_idx)
            return list(bbox)
        shift = max(abs(a - b) for a, b in zip(bbox, state.bbox))
        if shift > self.jump_threshold * diagonal:
            self._states[track_id] = _SmoothState(list(bbox), frame_idx)
            return list(bbox)
        smoothed = [
            round(self.alpha * new + (1.0 - self.alpha) * old, 2)
            for new, old in zip(bbox, state.bbox)
        ]
        state.bbox = smoothed
        state.last_frame = frame_idx
        return smoothed


class BestShotSelector:
    """Keeps a single winning crop per key, evaluated every N frames.

    Score combines confidence, box area, Laplacian sharpness, human aspect ratio,
    and a penalty for boxes clipped against the frame edge.
    """

    def __init__(
        self,
        interval_frames: int = BEST_SHOT_INTERVAL_FRAMES,
        crop_size: tuple[int, int] = CROP_SIZE,
    ) -> None:
        self.interval_frames = max(1, interval_frames)
        self.crop_size = crop_size
        self._last_eval: dict[int, int] = {}
        self._best_score: dict[int, float] = {}
        self._best_conf: dict[int, float] = {}

    def reset(self, key: int) -> None:
        self._last_eval.pop(key, None)
        self._best_score.pop(key, None)
        self._best_conf.pop(key, None)

    @staticmethod
    def crop_from_bbox(frame: np.ndarray, bbox: list[float], padding: float = 0.06) -> np.ndarray:
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        box_w, box_h = max(1.0, x2 - x1), max(1.0, y2 - y1)
        px, py = box_w * padding, box_h * padding
        cx1 = max(0, int(round(x1 - px)))
        cy1 = max(0, int(round(y1 - py)))
        cx2 = min(width, int(round(x2 + px)))
        cy2 = min(height, int(round(y2 + py)))
        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            return np.zeros((CROP_SIZE[1], CROP_SIZE[0], 3), dtype=np.uint8)
        return cv2.resize(crop, CROP_SIZE, interpolation=cv2.INTER_AREA)

    @staticmethod
    def score_crop(
        crop_bgr: np.ndarray,
        bbox: list[float],
        conf: float,
        width: int,
        height: int,
    ) -> float:
        box_w = max(1.0, bbox[2] - bbox[0])
        box_h = max(1.0, bbox[3] - bbox[1])
        area = min(1.0, (box_w * box_h) / max(1.0, float(width * height)))

        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        sharpness_term = sharpness / (sharpness + 400.0)

        ratio = box_h / box_w
        if 1.0 <= ratio <= 3.0:
            aspect_term = 1.0
        else:
            aspect_term = max(0.3, 1.0 - 0.25 * min(abs(ratio - 1.0), abs(ratio - 3.0)))

        margin = 0.02
        edge = min(
            bbox[0] / max(1, width),
            bbox[1] / max(1, height),
            (width - bbox[2]) / max(1, width),
            (height - bbox[3]) / max(1, height),
        )
        edge_penalty = 0.45 if edge < margin else (0.75 if edge < 0.05 else 1.0)

        return (
            float(conf)
            * (0.35 + 0.65 * math.sqrt(area))
            * (0.5 + 0.5 * sharpness_term)
            * aspect_term
            * edge_penalty
        )

    def consider(
        self,
        key: int,
        frame: np.ndarray,
        bbox: list[float],
        conf: float,
        frame_idx: int,
        path: Path,
    ) -> tuple[bool, float, float]:
        """Return (saved_new_best, best_score, best_conf)."""
        last = self._last_eval.get(key, -self.interval_frames)
        if frame_idx - last < self.interval_frames:
            return False, self._best_score.get(key, 0.0), self._best_conf.get(key, 0.0)
        self._last_eval[key] = frame_idx
        if frame is None or not frame.size:
            return False, self._best_score.get(key, 0.0), self._best_conf.get(key, 0.0)

        height, width = frame.shape[:2]
        crop = self.crop_from_bbox(frame, bbox)
        score = self.score_crop(crop, bbox, conf, width, height)
        current = self._best_score.get(key, -1.0)
        if score <= current:
            return False, current, self._best_conf.get(key, 0.0)

        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        self._best_score[key] = score
        self._best_conf[key] = conf
        return True, score, conf

    def score_of(self, key: int) -> float:
        return self._best_score.get(key, 0.0)

    def conf_of(self, key: int) -> float:
        return self._best_conf.get(key, 0.0)


@dataclass
class GalleryEntry:
    person_id: int
    embedding: np.ndarray
    last_seen_sec: float
    active: bool = True
    last_track_id: int = 0


class ReIDGallery:
    """Canonical identity gallery over active and recently lost tracks.

    When a fresh track appears, its ReID embedding is compared against active
    tracks and recently lost tracks within REID_GALLERY_WINDOW_SEC; a cosine
    match reuses the existing canonical person_id instead of minting a new one.
    """

    def __init__(
        self,
        window_sec: float = REID_GALLERY_WINDOW_SEC,
        threshold: float = REID_GALLERY_THRESHOLD,
        max_size: int = REID_GALLERY_MAX_SIZE,
    ) -> None:
        self.window_sec = window_sec
        self.threshold = threshold
        self.max_size = max_size
        self._entries: dict[int, GalleryEntry] = {}
        self._next_id = 1

    def match(
        self,
        embedding: np.ndarray,
        now_sec: float,
        exclude_track_id: int | None = None,
        threshold: float | None = None,
    ) -> int | None:
        query = l2_normalize(embedding)
        limit = self.threshold if threshold is None else threshold
        best_id = None
        best_score = -1.0
        for entry in self._entries.values():
            if entry.last_track_id == exclude_track_id:
                continue
            if not entry.active and now_sec - entry.last_seen_sec > self.window_sec:
                continue
            score = float(np.dot(query, l2_normalize(entry.embedding)))
            if score >= limit and score > best_score:
                best_score = score
                best_id = entry.person_id
        return best_id

    def register(
        self,
        person_id: int,
        embedding: np.ndarray,
        now_sec: float,
        track_id: int,
        active: bool = True,
    ) -> None:
        existing = self._entries.get(person_id)
        vec = l2_normalize(embedding)
        if existing is not None:
            existing.embedding = l2_normalize(0.7 * existing.embedding + 0.3 * vec)
            existing.last_seen_sec = now_sec
            existing.active = active
            existing.last_track_id = track_id
            return
        self._entries[person_id] = GalleryEntry(
            person_id=person_id,
            embedding=vec,
            last_seen_sec=now_sec,
            active=active,
            last_track_id=track_id,
        )
        if len(self._entries) > self.max_size:
            stale = min(
                (e for e in self._entries.values() if not e.active),
                key=lambda e: e.last_seen_sec,
                default=None,
            )
            if stale is not None:
                self._entries.pop(stale.person_id, None)

    def deactivate(self, person_id: int, now_sec: float) -> None:
        entry = self._entries.get(person_id)
        if entry is not None:
            entry.active = False
            entry.last_seen_sec = now_sec

    def next_id(self) -> int:
        pid = self._next_id
        self._next_id += 1
        return pid

    def reserve(self, person_id: int) -> None:
        self._next_id = max(self._next_id, person_id + 1)
