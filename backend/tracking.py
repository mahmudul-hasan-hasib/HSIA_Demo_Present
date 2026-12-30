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
from dataclasses import dataclass as _dataclass


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _bbox_iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0 else 0.0


@_dataclass
class FaceQualityAssessment:
    accepted: bool
    quality_score: float
    reasons: list[str]
    sharpness: float
    width_px: int
    height_px: int
    detection_confidence: float
    frontal_proxy: float | None = None


class FaceQualityAssessor:
    def __init__(
        self,
        min_confidence: float = 0.6,
        min_width_px: int = 40,
        min_height_px: int = 40,
        min_sharpness: float = 45.0,
        min_quality_score: float = 0.45,
    ) -> None:
        self.min_confidence = min_confidence
        self.min_width_px = min_width_px
        self.min_height_px = min_height_px
        self.min_sharpness = min_sharpness
        self.min_quality_score = min_quality_score

    @staticmethod
    def sharpness_score(crop_bgr: np.ndarray) -> float:
        if crop_bgr is None or crop_bgr.size == 0:
            return 0.0
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    @staticmethod
    def frontal_proxy_from_landmarks(landmarks: list[float] | None) -> float | None:
        # YuNet landmarks: [right_eye_x,y,left_eye_x,y,nose_x,y,right_mouth_x,y,left_mouth_x,y]
        if not landmarks or len(landmarks) < 10:
            return None
        re_x, re_y, le_x, le_y, nose_x, nose_y, rm_x, rm_y, lm_x, lm_y = [float(v) for v in landmarks[:10]]
        eye_mid_x = (re_x + le_x) / 2.0
        eye_span = max(1.0, abs(le_x - re_x))
        nose_offset = abs(nose_x - eye_mid_x) / eye_span
        mouth_mid_x = (rm_x + lm_x) / 2.0
        mouth_offset = abs(mouth_mid_x - eye_mid_x) / eye_span
        eye_dy = abs(le_y - re_y) / max(1.0, eye_span)
        score = 1.0 - (0.7 * min(1.0, nose_offset) + 0.2 * min(1.0, mouth_offset) + 0.1 * min(1.0, eye_dy))
        return _clamp01(score)

    def assess(
        self,
        crop_bgr: np.ndarray,
        detection_confidence: float,
        landmarks: list[float] | None = None,
        pose_supported: bool = False,
        *,
        original_width_px: int | None = None,
        original_height_px: int | None = None,
    ) -> FaceQualityAssessment:
        reasons: list[str] = []
        h, w = (crop_bgr.shape[:2] if crop_bgr is not None and crop_bgr.size else (0, 0))
        eval_w = int(original_width_px) if original_width_px is not None else int(w)
        eval_h = int(original_height_px) if original_height_px is not None else int(h)
        sharpness = self.sharpness_score(crop_bgr)
        conf = float(detection_confidence)
        frontal = self.frontal_proxy_from_landmarks(landmarks) if pose_supported else None

        if conf < self.min_confidence:
            reasons.append("low_confidence")
        if eval_w < self.min_width_px or eval_h < self.min_height_px:
            reasons.append("too_small")
        if sharpness < self.min_sharpness:
            reasons.append("blurry")
        if pose_supported and frontal is not None and frontal < 0.35:
            reasons.append("non_frontal")

        conf_term = _clamp01((conf - self.min_confidence) / max(1e-6, 1.0 - self.min_confidence))
        size_term = _clamp01(min(eval_w / max(1.0, self.min_width_px * 2.0), eval_h / max(1.0, self.min_height_px * 2.0)))
        sharp_term = _clamp01((sharpness - self.min_sharpness) / (self.min_sharpness * 3.0))
        quality = (0.45 * conf) + (0.2 * conf_term) + (0.2 * size_term) + (0.15 * sharp_term)
        if frontal is not None:
            quality = (0.9 * quality) + (0.1 * frontal)
        quality = _clamp01(quality)

        if quality < self.min_quality_score:
            reasons.append("quality_below_threshold")

        accepted = len(reasons) == 0
        return FaceQualityAssessment(
            accepted=accepted,
            quality_score=quality,
            reasons=reasons,
            sharpness=sharpness,
            width_px=eval_w,
            height_px=eval_h,
            detection_confidence=conf,
            frontal_proxy=frontal,
        )


@_dataclass
class FaceCandidate:
    bbox: list[float]
    confidence: float
    landmarks: list[float] | None = None


class BestFaceSelector:
    def __init__(
        self,
        interval_frames: int = 5,
        min_quality_delta: float = 0.01,
        crop_size: tuple[int, int] = (160, 160),
        crop_padding: float = 0.18,
        max_candidates_per_person: int = 3,
    ) -> None:
        self.interval_frames = max(1, interval_frames)
        self.min_quality_delta = min_quality_delta
        self.crop_size = crop_size
        self.crop_padding = crop_padding
        self.max_candidates_per_person = max(1, max_candidates_per_person)
        self._last_eval: dict[int, int] = {}
        self._best: dict[int, dict] = {}

    def reset(self, key: int) -> None:
        self._last_eval.pop(key, None)
        self._best.pop(key, None)

    def should_evaluate(self, key: int, frame_idx: int) -> bool:
        last = self._last_eval.get(key)
        return last is None or (frame_idx - last) >= self.interval_frames

    def mark_evaluated(self, key: int, frame_idx: int) -> None:
        self._last_eval[key] = frame_idx

    def best_record(self, key: int) -> dict | None:
        return self._best.get(key)

    @staticmethod
    def crop_from_bbox(frame: np.ndarray, bbox: list[float], padding: float, crop_size: tuple[int, int]) -> np.ndarray:
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in bbox]
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        px, py = bw * padding, bh * padding
        cx1 = max(0, int(round(x1 - px)))
        cy1 = max(0, int(round(y1 - py)))
        cx2 = min(width, int(round(x2 + px)))
        cy2 = min(height, int(round(y2 + py)))
        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            return np.zeros((crop_size[1], crop_size[0], 3), dtype=np.uint8)
        return cv2.resize(crop, crop_size, interpolation=cv2.INTER_AREA)

    @staticmethod
    def select_candidate_for_person(person_bbox: list[float], candidates: list[FaceCandidate], max_candidates: int) -> FaceCandidate | None:
        if not candidates:
            return None
        px1, py1, px2, py2 = person_bbox
        person_area = max(1.0, (px2 - px1) * (py2 - py1))
        ranked: list[tuple[float, FaceCandidate]] = []
        for cand in candidates[: max(1, max_candidates) * 5]:
            fx1, fy1, fx2, fy2 = cand.bbox
            cx = (fx1 + fx2) / 2.0
            cy = (fy1 + fy2) / 2.0
            inside = px1 <= cx <= px2 and py1 <= cy <= py2
            overlap = _bbox_iou(person_bbox, cand.bbox)
            face_area = max(0.0, fx2 - fx1) * max(0.0, fy2 - fy1)
            area_ratio = face_area / person_area
            if not inside and overlap <= 0.0:
                continue
            if area_ratio > 0.95:
                continue
            score = (2.0 if inside else 0.0) + overlap + min(0.5, float(cand.confidence))
            ranked.append((score, cand))
        if not ranked:
            return None
        ranked.sort(key=lambda item: item[0], reverse=True)
        return ranked[0][1]

    def consider(
        self,
        key: int,
        frame: np.ndarray,
        frame_idx: int,
        frame_sec: float,
        person_bbox: list[float],
        candidates: list[FaceCandidate],
        assessor: FaceQualityAssessor,
        path: Path,
    ) -> tuple[bool, dict | None, FaceQualityAssessment | None]:
        candidate = self.select_candidate_for_person(person_bbox, candidates, self.max_candidates_per_person)
        if candidate is None:
            return False, self._best.get(key), None
        crop = self.crop_from_bbox(frame, candidate.bbox, self.crop_padding, self.crop_size)
        orig_w = max(0, int(round(candidate.bbox[2] - candidate.bbox[0])))
        orig_h = max(0, int(round(candidate.bbox[3] - candidate.bbox[1])))
        assessment = assessor.assess(
            crop,
            detection_confidence=candidate.confidence,
            landmarks=candidate.landmarks,
            pose_supported=bool(candidate.landmarks),
            original_width_px=orig_w,
            original_height_px=orig_h,
        )
        if not assessment.accepted:
            return False, self._best.get(key), assessment
        current = self._best.get(key)
        current_score = float(current.get("best_face_quality_score", -1.0)) if current else -1.0
        if assessment.quality_score <= current_score + self.min_quality_delta:
            return False, current, assessment
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
        record = {
            "face_available": True,
            "best_face_crop_path": str(path).replace("\\", "/"),
            "best_face_quality_score": float(assessment.quality_score),
            "face_detection_confidence": float(assessment.detection_confidence),
            "face_capture_timestamp_sec": round(float(frame_sec), 3),
            "face_capture_frame": int(frame_idx),
            "face_bbox": [round(float(v), 2) for v in candidate.bbox],
            "face_landmarks": list(candidate.landmarks) if candidate.landmarks else None,
            "face_sharpness": float(assessment.sharpness),
            "face_width_px": int(assessment.width_px),
            "face_height_px": int(assessment.height_px),
            "face_frontal_proxy": assessment.frontal_proxy,
            "identity_source": "face",
        }
        self._best[key] = record
        return True, record, assessment

