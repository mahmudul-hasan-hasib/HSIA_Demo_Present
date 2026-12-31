from __future__ import annotations

import json
import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from config import (
    FACE_EMBEDDING_MODEL_PATH,
    CAPTURE_START_HOUR,
    CROP_SIZE,
    CROPS_DIR,
    DETECTOR_MAX_DET,
    DETECTOR_NMS_IOU,
    FACE_CAPTURE_ENABLED,
    FACE_CROP_PADDING,
    FACE_CROP_SIZE,
    FACE_DETECTOR_NMS_THRESHOLD,
    FACE_DETECTOR_SCORE_THRESHOLD,
    FACE_DETECTOR_TOP_K,
    FACE_MAX_CANDIDATES_PER_PERSON,
    FACE_MIN_CONFIDENCE,
    FACE_MIN_HEIGHT_PX,
    FACE_MIN_QUALITY_DELTA,
    FACE_MIN_QUALITY_SCORE,
    FACE_MIN_SHARPNESS,
    FACE_MIN_WIDTH_PX,
    FACE_MODEL_PATH,
    FACE_SAMPLE_INTERVAL_FRAMES,
    INDEXES_DIR,
    LIVE_FLUSH_FRAMES,
    MIN_CROP_SIDE,
    MIN_SEGMENT_DURATION_SEC,
    MODELS_DIR,
    MAX_GAP_FRAMES,
    OCCLUSION_GAP_SEC,
    PERSON_TOP_K_EMBEDDINGS,
    REID_GALLERY_THRESHOLD,
    STORAGE_DIR,
    TRACKER_CONFIG,
    TRACK_SAMPLE_HZ,
)
from identity import (
    EMBEDDING_ARCHIVE_NAME,
    FACE_MODEL_NAME,
    FaceEmbedder,
    IdentityProfileManager,
    save_embedding_archive,
)
from tracking import (
    BestFaceSelector,
    BestShotSelector,
    EmaBoxSmoother,
    FaceCandidate,
    FaceQualityAssessor,
    ReIDGallery,
    l2_normalize,
)

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[float, str, int], None]
LiveSink = Callable[[int, dict[int, list[dict]], int], None]
TRACKER_PATH = Path(__file__).resolve().parent / TRACKER_CONFIG

ATTRIBUTE_PROMPTS = [
    "a person wearing a black jacket",
    "a person wearing a white jacket",
    "a person wearing a navy jacket",
    "a person wearing a gray jacket",
    "a person wearing a tan jacket",
    "a person wearing a green jacket",
    "a person wearing a blue jacket",
    "a person wearing a red jacket",
    "a person wearing a black coat",
    "a person wearing a gray coat",
    "a person wearing a beige coat",
    "a person wearing a black hoodie",
    "a person wearing a gray hoodie",
    "a person wearing a blue hoodie",
    "a person wearing a white shirt",
    "a person wearing a black shirt",
    "a person wearing a blue shirt",
    "a person wearing a red shirt",
    "a person wearing dark pants",
    "a person wearing dark jeans",
    "a person wearing blue jeans",
    "a person wearing khaki pants",
    "a person with a backpack",
    "a person carrying a bag",
    "a person with dark hair",
    "a person with light hair",
    "a person with a hat",
    "a person with glasses",
    "a person wearing a uniform",
    "a person wearing a vest",
]


@dataclass
class VisitSegment:
    segment_id: int = 0
    raw_track_id: int = 0
    entry_sec: float = 0.0
    exit_sec: float = 0.0
    duration_sec: float = 0.0
    entry_frame: int = 0
    exit_frame: int = 0
    bbox_timeline: list[dict] = field(default_factory=list)
    best_crop_path: str = ""
    best_crop_conf: float = 0.0
    best_crop_score: float = 0.0
    reid_embedding: np.ndarray | None = None
    clip_embedding: np.ndarray | None = None
    description: str = ""
    global_person_id: int | None = None
    preassigned_person_id: int | None = None

    face_available: bool = False
    best_face_crop_path: str = ""
    best_face_quality_score: float = 0.0
    face_detection_confidence: float | None = None
    face_capture_timestamp_sec: float | None = None
    identity_source: str = "body_fallback"
    face_embedding: np.ndarray | None = None
    face_width_px: int = 0

    @property
    def best_bbox(self) -> list[float] | None:
        if not self.bbox_timeline:
            return None
        return max(self.bbox_timeline, key=lambda item: item.get("conf", 0.0))["bbox"]


@dataclass
class GlobalPerson:
    person_index: int
    best_crop_path: str
    reid_embedding: np.ndarray
    clip_embedding: np.ndarray
    description: str
    total_visits: int
    total_dwell_sec: float
    first_seen_sec: float
    last_seen_sec: float
    longest_stay_sec: float
    morning: bool
    mean_similarity: float = 1.0
    segment_ids: list[int] = field(default_factory=list)


@dataclass
class _ActiveTrack:
    segment: VisitSegment
    last_seen_frame: int

class FaceCaptureRuntime:
    def __init__(self) -> None:
        self.enabled = bool(FACE_CAPTURE_ENABLED)
        self.model_path = Path(FACE_MODEL_PATH)
        self._detector = None
        self._load_attempted = False
        self._warned_missing = False
        self._warned_error = False
        self.assessor = FaceQualityAssessor(
            min_confidence=FACE_MIN_CONFIDENCE,
            min_width_px=FACE_MIN_WIDTH_PX,
            min_height_px=FACE_MIN_HEIGHT_PX,
            min_sharpness=FACE_MIN_SHARPNESS,
            min_quality_score=FACE_MIN_QUALITY_SCORE,
        )
        self.selector = BestFaceSelector(
            interval_frames=FACE_SAMPLE_INTERVAL_FRAMES,
            min_quality_delta=FACE_MIN_QUALITY_DELTA,
            crop_size=FACE_CROP_SIZE,
            crop_padding=FACE_CROP_PADDING,
            max_candidates_per_person=FACE_MAX_CANDIDATES_PER_PERSON,
        )
        self.embedder = FaceEmbedder(FACE_EMBEDDING_MODEL_PATH)

    def _ensure_detector(self):
        import cv2

        if not self.enabled:
            return None
        if self._detector is not None or self._load_attempted:
            return self._detector
        self._load_attempted = True
        if not self.model_path.exists():
            if not self._warned_missing:
                logger.warning(
                    "Face capture disabled: model not found at %s (body fallback remains active)",
                    self.model_path,
                )
                self._warned_missing = True
            return None
        try:
            self._detector = cv2.FaceDetectorYN.create(
                str(self.model_path),
                "",
                (320, 320),
                float(FACE_DETECTOR_SCORE_THRESHOLD),
                float(FACE_DETECTOR_NMS_THRESHOLD),
                int(FACE_DETECTOR_TOP_K),
            )
        except Exception as exc:
            if not self._warned_error:
                logger.warning("Face detector unavailable (%s); body fallback remains active", exc)
                self._warned_error = True
            self._detector = None
        return self._detector

    def detect(self, frame_bgr: np.ndarray) -> list[FaceCandidate]:
        detector = self._ensure_detector()
        if detector is None or frame_bgr is None or frame_bgr.size == 0:
            return []
        height, width = frame_bgr.shape[:2]
        detector.setInputSize((width, height))
        _, faces = detector.detect(frame_bgr)
        candidates: list[FaceCandidate] = []
        if faces is None:
            return candidates
        for row in faces:
            vals = [float(v) for v in row.tolist()]
            if len(vals) < 15:
                continue
            x, y, w, h = vals[:4]
            conf = vals[14]
            landmarks = vals[4:14]
            x1 = max(0.0, x)
            y1 = max(0.0, y)
            x2 = min(float(width), x + max(0.0, w))
            y2 = min(float(height), y + max(0.0, h))
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            candidates.append(FaceCandidate(bbox=[x1, y1, x2, y2], confidence=conf, landmarks=landmarks))
        candidates.sort(key=lambda c: c.confidence, reverse=True)
        return candidates

    def consider(
        self,
        *,
        segment: VisitSegment,
        track_id: int,
        frame_bgr: np.ndarray,
        frame_idx: int,
        frame_sec: float,
        person_bbox: list[float],
        face_dir: Path,
    ) -> None:
        try:
            if not self.enabled or frame_bgr is None or frame_bgr.size == 0:
                return
            if not self.selector.should_evaluate(track_id, frame_idx):
                return
            self.selector.mark_evaluated(track_id, frame_idx)
            fh, fw = frame_bgr.shape[:2]
            px1, py1, px2, py2 = [float(v) for v in person_bbox[:4]]
            pw, ph = max(1.0, px2 - px1), max(1.0, py2 - py1)
            ox = max(0, int(round(px1 - 0.15 * pw)))
            oy = max(0, int(round(py1 - 0.20 * ph)))
            rx2 = min(fw, int(round(px2 + 0.15 * pw)))
            ry2 = min(fh, int(round(py2 + 0.15 * ph)))
            if (rx2 - ox) >= 32 and (ry2 - oy) >= 32:
                roi = frame_bgr[oy:ry2, ox:rx2]
                roi_cands = self.detect(roi)
                candidates = [
                    FaceCandidate(
                        bbox=[c.bbox[0] + ox, c.bbox[1] + oy, c.bbox[2] + ox, c.bbox[3] + oy],
                        confidence=c.confidence,
                        landmarks=[v + (ox if i % 2 == 0 else oy) for i, v in enumerate(c.landmarks)] if c.landmarks else None,
                    )
                    for c in roi_cands
                ]
            else:
                candidates = self.detect(frame_bgr)
            if not candidates:
                return
            face_path = face_dir / f"segment_{segment.segment_id}_face.jpg"
            saved, record, _assessment = self.selector.consider(
                key=track_id,
                frame=frame_bgr,
                frame_idx=frame_idx,
                frame_sec=frame_sec,
                person_bbox=person_bbox,
                candidates=candidates,
                assessor=self.assessor,
                path=face_path,
            )
            if not saved or not record:
                return
            segment.face_available = True
            segment.best_face_crop_path = str(face_path.relative_to(STORAGE_DIR)).replace("\\", "/")
            segment.best_face_quality_score = float(record["best_face_quality_score"])
            segment.face_detection_confidence = float(record["face_detection_confidence"])
            segment.face_capture_timestamp_sec = float(record["face_capture_timestamp_sec"])
            segment.face_width_px = int(record.get("face_width_px") or 0)
            segment.identity_source = "face"
            embedding = self.embedder.embed_face(
                frame_bgr=frame_bgr,
                bbox=list(record.get("face_bbox") or []),
                landmarks=record.get("face_landmarks"),
                confidence=float(record["face_detection_confidence"] or 0.0),
            )
            segment.face_embedding = embedding if embedding is not None else None
        except Exception as exc:
            logger.warning("Face processing failed for track %s: %s", track_id, exc)
            return



class EmbeddingExtractor:
    """Lazy loader for OSNet (ReID) and OpenCLIP ViT-B-32 (text/image embeddings)."""

    def __init__(self) -> None:
        import torch

        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self._reid_runtime = None
        self._reid_backend = "uninitialized"
        self._clip_model = None
        self._clip_preprocess = None
        self._clip_tokenizer = None
        self._attr_embeddings: np.ndarray | None = None

    @property
    def reid_backend(self) -> str:
        return self._reid_backend

    def ensure_loaded(self) -> None:
        if self._clip_model is None:
            self._load_clip()
        if self._reid_runtime is None and self._reid_backend == "uninitialized":
            self._load_reid()

    def _load_clip(self) -> None:
        import open_clip

        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k"
        )
        model.to(self.device).eval()
        self._clip_model = model
        self._clip_preprocess = preprocess
        self._clip_tokenizer = open_clip.get_tokenizer("ViT-B-32")
        logger.info("OpenCLIP ViT-B-32 loaded on %s", self.device)

    def _load_reid(self) -> None:
        import torch

        try:
            from boxmot.reid import ReIDConfig, create_reid_encoder

            encoder = create_reid_encoder(
                ReIDConfig(model="osnet-x0-25-msmt17", device=self.device)
            )
            runtime = getattr(encoder, "_runtime", encoder)
            if not callable(getattr(runtime, "get_features", None)):
                raise RuntimeError("boxmot encoder has no get_features runtime")
            self._reid_runtime = runtime
            self._reid_backend = "boxmot-osnet"
            logger.info("OSNet ReID loaded via boxmot on %s", self.device)
            return
        except Exception as exc:
            logger.warning("boxmot OSNet unavailable (%s); trying torchreid", exc)

        try:
            from torchreid.utils import FeatureExtractor

            extractor = FeatureExtractor(
                model_name="osnet_x1_0", device=self.device, pretrained=True
            )
            self._reid_runtime = extractor
            self._reid_backend = "torchreid-osnet"
            logger.info("OSNet ReID loaded via torchreid on %s", self.device)
            return
        except Exception as exc:
            logger.warning("torchreid OSNet unavailable (%s); using OpenCLIP for ReID", exc)
            self._reid_backend = "openclip-fallback"

    def ensure_reid_loaded(self) -> None:
        if self._reid_runtime is None and self._reid_backend == "uninitialized":
            self._load_reid()

    def encode_reid(self, crop_bgr: np.ndarray) -> np.ndarray:
        self.ensure_reid_loaded()
        if self._reid_backend == "boxmot-osnet":
            h, w = crop_bgr.shape[:2]
            features = self._reid_runtime.get_features([[0, 0, w, h]], crop_bgr)
            return l2_normalize(np.asarray(features, dtype=np.float32).reshape(-1))
        if self._reid_backend == "torchreid-osnet":
            from PIL import Image

            rgb = Image.fromarray(crop_bgr[:, :, ::-1])
            features = self._reid_runtime.extract_features([rgb], input_size=(256, 128))
            return l2_normalize(np.asarray(features, dtype=np.float32).reshape(-1))
        return self.encode_clip_image(crop_bgr)

    def encode_clip_image(self, crop_bgr: np.ndarray) -> np.ndarray:
        self.ensure_loaded()
        import torch
        from PIL import Image

        rgb = Image.fromarray(crop_bgr[:, :, ::-1])
        tensor = self._clip_preprocess(rgb).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            features = self._clip_model.encode_image(tensor)
        return l2_normalize(features.float().cpu().numpy().reshape(-1))

    def encode_clip_text(self, text: str) -> np.ndarray:
        self.ensure_loaded()
        import torch

        tokens = self._clip_tokenizer([text]).to(self.device)
        with torch.inference_mode():
            features = self._clip_model.encode_text(tokens)
        return l2_normalize(features.float().cpu().numpy().reshape(-1))

    def describe_crop(self, clip_embedding: np.ndarray) -> str:
        self.ensure_loaded()
        import torch

        if self._attr_embeddings is None:
            tokens = self._clip_tokenizer(ATTRIBUTE_PROMPTS).to(self.device)
            with torch.inference_mode():
                features = self._clip_model.encode_text(tokens)
            self._attr_embeddings = features.float().cpu().numpy()
            norms = np.linalg.norm(self._attr_embeddings, axis=1, keepdims=True)
            self._attr_embeddings /= np.maximum(norms, 1e-12)

        scores = self._attr_embeddings @ l2_normalize(clip_embedding)
        top_indices = np.argsort(scores)[-3:][::-1]
        phrases = [
            ATTRIBUTE_PROMPTS[i].replace("a person ", "").strip()
            for i in top_indices
            if scores[i] > 0.05
        ]
        return ", ".join(phrases) if phrases else "person in camera view"


class VectorIndex:
    """FAISS inner-product index over unit-normalized embeddings, with numpy fallback."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.person_ids: list[int] = []
        self._index = None
        self._vectors: np.ndarray | None = None

    @classmethod
    def load(cls, video_id: str) -> "VectorIndex":
        index = cls(INDEXES_DIR / video_id)
        meta_path = index.directory / "index_meta.json"
        if not meta_path.exists():
            return index
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        index.person_ids = [int(pid) for pid in meta.get("person_ids", [])]
        try:
            import faiss

            reid_path = index.directory / "reid.index"
            if reid_path.exists():
                index._index = faiss.read_index(str(reid_path))
        except Exception as exc:
            logger.warning("FAISS unavailable (%s); using numpy vectors", exc)
        for key, attr in (("reid", "_reid_vectors"), ("clip", "_clip_vectors")):
            path = index.directory / f"{key}.npy"
            if path.exists():
                setattr(index, attr, np.load(path))
        return index

    def search(self, embedding: np.ndarray, kind: str, k: int = 20) -> list[tuple[int, float]]:
        if not self.person_ids:
            return []
        query = l2_normalize(embedding).astype(np.float32).reshape(1, -1)
        vectors = getattr(self, f"_{kind}_vectors", None)
        if vectors is None and kind == "reid" and self._index is not None:
            scores, indices = self._index.search(query, min(k, len(self.person_ids)))
            return [
                (self.person_ids[int(idx)], float(score))
                for idx, score in zip(indices[0], scores[0])
                if int(idx) >= 0
            ]
        if vectors is None:
            return []
        scores = vectors @ query[0]
        order = np.argsort(scores)[-min(k, len(scores)):][::-1]
        return [(self.person_ids[int(i)], float(scores[i])) for i in order]


def save_vector_index(video_id: str, people: list[GlobalPerson]) -> None:
    directory = INDEXES_DIR / video_id
    directory.mkdir(parents=True, exist_ok=True)
    if not people:
        (directory / "index_meta.json").write_text(
            json.dumps({"person_ids": []}), encoding="utf-8"
        )
        return

    reid_vectors = np.stack([l2_normalize(p.reid_embedding) for p in people]).astype(np.float32)
    clip_vectors = np.stack([l2_normalize(p.clip_embedding) for p in people]).astype(np.float32)
    person_ids = [p.person_index for p in people]

    np.save(directory / "reid.npy", reid_vectors)
    np.save(directory / "clip.npy", clip_vectors)
    (directory / "index_meta.json").write_text(
        json.dumps({"person_ids": person_ids, "count": len(people), "metric": "cosine"}),
        encoding="utf-8",
    )
    try:
        import faiss

        reid_index = faiss.IndexFlatIP(reid_vectors.shape[1])
        reid_index.add(reid_vectors)
        faiss.write_index(reid_index, str(directory / "reid.index"))
        clip_index = faiss.IndexFlatIP(clip_vectors.shape[1])
        clip_index.add(clip_vectors)
        faiss.write_index(clip_index, str(directory / "clip.index"))
    except Exception as exc:
        logger.warning("Could not write FAISS index (%s); numpy vectors saved", exc)


def _crop_from_bbox(
    frame: np.ndarray, bbox: list[float], padding: float = 0.08
) -> np.ndarray:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    box_w, box_h = max(1.0, x2 - x1), max(1.0, y2 - y1)
    px, py = box_w * padding, box_h * padding
    x1 = max(0, int(round(x1 - px)))
    y1 = max(0, int(round(y1 - py)))
    x2 = min(width, int(round(x2 + px)))
    y2 = min(height, int(round(y2 + py)))
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0 or crop.shape[0] < MIN_CROP_SIDE or crop.shape[1] < MIN_CROP_SIDE:
        crop = frame[
            max(0, int(y1)) : min(height, int(y2)),
            max(0, int(x1)) : min(width, int(x2)),
        ]
    if crop.size == 0:
        return np.zeros((CROP_SIZE[1], CROP_SIZE[0], 3), dtype=np.uint8)
    import cv2

    return cv2.resize(crop, CROP_SIZE, interpolation=cv2.INTER_AREA)


def save_crop(crop_bgr: np.ndarray, path: Path) -> str:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return str(path.relative_to(STORAGE_DIR)).replace("\\", "/")


def load_crop_bgr(relative_path: str) -> np.ndarray:
    import cv2

    image = cv2.imread(str(STORAGE_DIR / relative_path))
    if image is None:
        return np.zeros((CROP_SIZE[1], CROP_SIZE[0], 3), dtype=np.uint8)
    return image


def _is_morning(first_seen_sec: float) -> bool:
    hour = (CAPTURE_START_HOUR * 3600 + first_seen_sec) / 3600.0
    return 5.0 <= hour < 12.0


def detect_and_track(
    video_path: Path,
    video_id: str,
    model_name: str,
    conf_threshold: float,
    extractor: EmbeddingExtractor,
    fps: float,
    total_frames: int,
    width: int,
    height: int,
    progress: ProgressCallback | None,
    detected_count: int = 0,
    reid_threshold: float = 0.75,
    live_sink: LiveSink | None = None,
) -> tuple[list[VisitSegment], dict[int, list[dict]]]:
    from ultralytics import YOLO

    weights_path = MODELS_DIR / model_name
    if not weights_path.exists():
        root_candidate = Path.cwd() / model_name
        if root_candidate.exists():
            weights_path.write_bytes(root_candidate.read_bytes())
    model = YOLO(str(weights_path))
    model.to(extractor.device)

    crops_dir = CROPS_DIR / video_id
    crops_dir.mkdir(parents=True, exist_ok=True)
    face_dir = crops_dir / "faces"
    face_runtime = FaceCaptureRuntime()

    active: dict[int, _ActiveTrack] = {}
    segments: list[VisitSegment] = []
    frame_map: dict[int, list[dict]] = {}
    next_segment_id = 1
    last_progress_update = 0.0
    seen_track_ids: set[int] = set()
    live_flush_start = 0
    smoother = EmaBoxSmoother()
    best_shot = BestShotSelector()
    gallery = ReIDGallery(threshold=min(REID_GALLERY_THRESHOLD, max(0.5, reid_threshold - 0.2)))
    track_person: dict[int, int] = {}

    def close_track(track_id: int) -> None:
        entry = active.pop(track_id, None)
        if entry is None:
            return
        segment = entry.segment
        segment.exit_frame = entry.last_seen_frame
        segment.exit_sec = (entry.last_seen_frame + 1) / fps
        segment.duration_sec = max(0.0, segment.exit_sec - segment.entry_sec)
        segments.append(segment)
        person_id = track_person.pop(track_id, None)
        if person_id is not None:
            gallery.deactivate(person_id, segment.exit_sec)
        smoother.reset(track_id)

    tracker_arg = str(TRACKER_PATH) if TRACKER_PATH.exists() else TRACKER_CONFIG
    results = model.track(
        source=str(video_path),
        tracker=tracker_arg,
        classes=[0],
        conf=conf_threshold,
        iou=DETECTOR_NMS_IOU,
        max_det=DETECTOR_MAX_DET,
        device=extractor.device,
        persist=True,
        stream=True,
        verbose=False,
    )

    for frame_idx, result in enumerate(results):
        frame_sec = frame_idx / fps
        boxes = result.boxes
        present_ids: set[int] = set()
        if boxes is not None and boxes.id is not None:
            ids = boxes.id.int().cpu().tolist()
            xyxy = boxes.xyxy.cpu().tolist()
            confs = boxes.conf.cpu().tolist() if boxes.conf is not None else [1.0] * len(ids)
            frame = result.orig_img
            for track_id, raw_bbox, conf in zip(ids, xyxy, confs):
                track_id = int(track_id)
                present_ids.add(track_id)
                seen_track_ids.add(track_id)
                raw_bbox = [round(float(v), 2) for v in raw_bbox]
                conf = round(float(conf), 4)
                bbox = smoother.smooth(track_id, raw_bbox, frame_idx, width, height)
                entry = active.get(track_id)
                if entry is None:
                    segment = VisitSegment(
                        segment_id=next_segment_id,
                        raw_track_id=track_id,
                        entry_frame=frame_idx,
                        entry_sec=frame_sec,
                        exit_frame=frame_idx,
                        exit_sec=frame_sec + 1 / fps,
                    )
                    next_segment_id += 1
                    active[track_id] = _ActiveTrack(segment, frame_idx)
                    entry = active[track_id]
                entry.last_seen_frame = frame_idx
                segment = entry.segment
                norm_bbox = [
                    round(bbox[0] / max(1, width), 5),
                    round(bbox[1] / max(1, height), 5),
                    round(bbox[2] / max(1, width), 5),
                    round(bbox[3] / max(1, height), 5),
                ]
                timestamp = round(frame_sec, 3)
                segment.bbox_timeline.append(
                    {
                        "frame_idx": frame_idx,
                        "frame_sec": timestamp,
                        "timestamp": timestamp,
                        "timestamp_sec": timestamp,
                        "bbox": bbox,
                        "norm_bbox": norm_bbox,
                        "track_id": track_id,
                        "conf": conf,
                    }
                )

                crop_path = crops_dir / f"segment_{segment.segment_id}.jpg"
                saved, score, best_conf = best_shot.consider(
                    segment.segment_id, frame, bbox, conf, frame_idx, crop_path
                )
                if saved:
                    segment.best_crop_path = save_crop(
                        BestShotSelector.crop_from_bbox(frame, bbox), crop_path
                    )
                    segment.best_crop_score = score
                    segment.best_crop_conf = best_conf

                try:
                    face_runtime.consider(
                        segment=segment,
                        track_id=track_id,
                        frame_bgr=frame,
                        frame_idx=frame_idx,
                        frame_sec=frame_sec,
                        person_bbox=bbox,
                        face_dir=face_dir,
                    )
                except Exception as face_exc:
                    logger.warning("Face capture skipped for track %s: %s", track_id, face_exc)

                if segment.preassigned_person_id is None:
                    if frame is not None and frame.size:
                        crop = BestShotSelector.crop_from_bbox(frame, bbox)
                        embedding = extractor.encode_reid(crop)
                        matched = gallery.match(embedding, frame_sec, exclude_track_id=track_id)
                        if matched is None:
                            person_id = gallery.next_id()
                        else:
                            person_id = matched
                        segment.preassigned_person_id = person_id
                        track_person[track_id] = person_id
                        gallery.register(person_id, embedding, frame_sec, track_id, active=True)
                elif saved:
                    person_id = track_person.get(track_id, segment.preassigned_person_id)
                    track_person[track_id] = person_id
                    crop = load_crop_bgr(segment.best_crop_path)
                    gallery.register(
                        person_id, extractor.encode_reid(crop), frame_sec, track_id, active=True
                    )

                frame_map.setdefault(frame_idx, []).append(
                    {
                        "track_id": track_id,
                        "raw_track_id": track_id,
                        "segment_id": segment.segment_id,
                        "bbox": bbox,
                        "norm_bbox": norm_bbox,
                        "conf": conf,
                        "confidence": conf,
                        "frame_sec": timestamp,
                        "timestamp": timestamp,
                        "timestamp_sec": timestamp,
                        "entry_sec": round(segment.entry_sec, 3),
                    }
                )

        for stale_id in [
            tid
            for tid, entry in active.items()
            if entry.last_seen_frame < frame_idx - MAX_GAP_FRAMES and tid not in present_ids
        ]:
            close_track(stale_id)

        live_count = len(seen_track_ids) or detected_count
        if live_sink and (frame_idx + 1) % LIVE_FLUSH_FRAMES == 0:
            batch = {i: frame_map[i] for i in range(live_flush_start, frame_idx + 1) if i in frame_map}
            live_flush_start = frame_idx + 1
            live_sink(frame_idx, batch, live_count)
        if progress and total_frames > 0:
            pct = 5.0 + 68.0 * (frame_idx + 1) / total_frames
            if pct - last_progress_update >= 1.0 or frame_idx + 1 == total_frames:
                last_progress_update = pct
                progress(round(pct, 1), "Detecting & tracking people", live_count)

    if live_sink and live_flush_start <= max(frame_map, default=-1):
        batch = {i: frame_map[i] for i in range(live_flush_start, frame_idx + 2) if i in frame_map}
        live_sink(frame_idx, batch, len(seen_track_ids) or detected_count)

    for track_id in list(active.keys()):
        close_track(track_id)

    segments = [s for s in segments if s.duration_sec >= MIN_SEGMENT_DURATION_SEC and s.best_crop_path]
    return segments, frame_map


def embed_segments(
    segments: list[VisitSegment],
    extractor: EmbeddingExtractor,
    progress: ProgressCallback | None,
    detected_count: int = 0,
) -> None:
    total = len(segments)
    for index, segment in enumerate(segments, start=1):
        if not segment.best_crop_path:
            continue
        crop = load_crop_bgr(segment.best_crop_path)
        segment.reid_embedding = extractor.encode_reid(crop)
        segment.clip_embedding = extractor.encode_clip_image(crop)
        segment.description = extractor.describe_crop(segment.clip_embedding)
        if progress and (index % 10 == 0 or index == total):
            pct = 73.0 + 14.0 * index / max(1, total)
            progress(round(pct, 1), "Extracting appearance embeddings", detected_count)


def build_identity_profiles(
    segments: list[VisitSegment],
    video_id: str,
    manager: IdentityProfileManager | None = None,
) -> IdentityProfileManager:
    mgr = manager or IdentityProfileManager(video_id=video_id)
    for segment in sorted(segments, key=lambda s: (s.entry_sec, s.segment_id)):
        face_emb = segment.face_embedding if segment.face_available else None
        face_q = segment.best_face_quality_score if face_emb is not None else 0.0
        mgr.associate_segment(
            segment_id=int(segment.segment_id),
            raw_track_id=int(segment.raw_track_id),
            entry_sec=float(segment.entry_sec),
            exit_sec=float(segment.exit_sec),
            duration_sec=float(segment.duration_sec),
            body_embedding=segment.reid_embedding if segment.reid_embedding is not None else segment.clip_embedding,
            face_embedding=face_emb,
            face_quality=float(face_q),
            best_crop_path=segment.best_crop_path or "",
            face_crop_path=segment.best_face_crop_path or "",
        )
    return mgr


def cluster_segments(
    segments: list[VisitSegment],
    video_id: str,
    reid_threshold: float,
) -> tuple[list[GlobalPerson], dict[int, tuple[int, int]], dict[int, str]]:
    """Merge non-overlapping VisitSegments into canonical GlobalPersons.

    Gallery preassigned IDs take precedence; otherwise segments merge by OSNet
    cosine similarity. Gaps < OCCLUSION_GAP_SEC stay within one visit; larger
    gaps start a new visit on the same canonical person.
    """
    clusters: list[dict] = []
    segment_lookup: dict[int, tuple[int, int]] = {}
    person_crops: dict[int, str] = {}

    for segment in sorted(segments, key=lambda s: (s.entry_sec, s.segment_id)):
        embedding = segment.reid_embedding if segment.reid_embedding is not None else segment.clip_embedding
        if embedding is None:
            embedding = np.zeros(512, dtype=np.float32)
        embedding = l2_normalize(embedding)

        best_cluster = None
        best_score = -1.0
        preassigned_cluster = None
        preassigned_score = 0.0
        for cluster in clusters:
            if segment.entry_sec < cluster["last_exit_sec"] - 0.05:
                continue
            score = float(np.dot(embedding, cluster["centroid"]))
            if score >= reid_threshold and score > best_score:
                best_score = score
                best_cluster = cluster
            if (
                segment.preassigned_person_id is not None
                and cluster["preassigned_id"] == segment.preassigned_person_id
                and score > preassigned_score
            ):
                preassigned_cluster = cluster
                preassigned_score = score
        if best_cluster is None and preassigned_cluster is not None:
            best_cluster = preassigned_cluster
            best_score = max(0.0, preassigned_score)

        if best_cluster is None:
            cluster = {
                "person_id": len(clusters) + 1,
                "preassigned_id": segment.preassigned_person_id,
                "centroid": embedding,
                "segments": [segment],
                "visits": [[segment]],
                "last_exit_sec": segment.exit_sec,
                "similarity_sum": 1.0,
            }
            clusters.append(cluster)
        else:
            gap = segment.entry_sec - best_cluster["last_exit_sec"]
            if gap < OCCLUSION_GAP_SEC:
                best_cluster["visits"][-1].append(segment)
            else:
                best_cluster["visits"].append([segment])
            best_cluster["segments"].append(segment)
            best_cluster["last_exit_sec"] = max(best_cluster["last_exit_sec"], segment.exit_sec)
            best_cluster["similarity_sum"] += max(0.0, best_score)
            top = sorted(best_cluster["segments"], key=lambda s: s.best_crop_score, reverse=True)[:PERSON_TOP_K_EMBEDDINGS]
            vectors = [
                l2_normalize(s.reid_embedding if s.reid_embedding is not None else embedding)
                for s in top
            ]
            best_cluster["centroid"] = l2_normalize(np.mean(np.stack(vectors), axis=0))

    for person_index, cluster in enumerate(clusters, start=1):
        cluster["person_id"] = person_index

    people: list[GlobalPerson] = []
    crops_dir = CROPS_DIR / video_id
    crops_dir.mkdir(parents=True, exist_ok=True)
    for cluster in clusters:
        members: list[VisitSegment] = cluster["segments"]
        visits: list[list[VisitSegment]] = cluster["visits"]
        person_index = int(cluster["person_id"])
        best = max(members, key=lambda s: (s.best_crop_score, s.best_crop_conf, s.duration_sec))
        top = sorted(members, key=lambda s: s.best_crop_score, reverse=True)[:PERSON_TOP_K_EMBEDDINGS]
        person_crop_rel = f"crops/{video_id}/person_{person_index}.jpg"
        canonical_path = STORAGE_DIR / person_crop_rel
        if best.best_crop_path and (STORAGE_DIR / best.best_crop_path).exists():
            shutil.copyfile(STORAGE_DIR / best.best_crop_path, canonical_path)
        elif canonical_path.exists():
            canonical_path.unlink(missing_ok=True)
        for segment in members:
            candidate = STORAGE_DIR / segment.best_crop_path if segment.best_crop_path else None
            if candidate is not None and candidate != canonical_path:
                candidate.unlink(missing_ok=True)
            segment.best_crop_path = person_crop_rel
        person_crops[person_index] = person_crop_rel

        total_dwell = sum(s.duration_sec for s in members)
        first_seen = min(s.entry_sec for s in members)
        last_seen = max(s.exit_sec for s in members)
        longest_visit = max(sum(s.duration_sec for s in visit) for visit in visits)
        reid_vec = l2_normalize(
            np.mean(
                np.stack([
                    l2_normalize(s.reid_embedding if s.reid_embedding is not None else np.zeros(512, dtype=np.float32))
                    for s in top
                ]),
                axis=0,
            )
        )
        clip_vec = l2_normalize(
            np.mean(
                np.stack([
                    l2_normalize(s.clip_embedding if s.clip_embedding is not None else np.zeros(512, dtype=np.float32))
                    for s in top
                ]),
                axis=0,
            )
        )
        person = GlobalPerson(
            person_index=person_index,
            best_crop_path=person_crop_rel,
            reid_embedding=reid_vec,
            clip_embedding=clip_vec,
            description=best.description,
            total_visits=len(visits),
            total_dwell_sec=round(total_dwell, 3),
            first_seen_sec=round(first_seen, 3),
            last_seen_sec=round(last_seen, 3),
            longest_stay_sec=round(longest_visit, 3),
            morning=_is_morning(first_seen),
            mean_similarity=round(cluster["similarity_sum"] / max(1, len(members)), 4),
            segment_ids=[s.segment_id for s in members],
        )
        people.append(person)
        for visit_number, visit_members in enumerate(visits, start=1):
            for segment in sorted(visit_members, key=lambda s: s.entry_sec):
                segment.global_person_id = person_index
                segment_lookup[segment.segment_id] = (person_index, visit_number)

    keep_crops = {STORAGE_DIR / path for path in person_crops.values()}
    for stale in list(crops_dir.glob("segment_*.jpg")) + list(crops_dir.glob("person_*.jpg")):
        if stale not in keep_crops:
            stale.unlink(missing_ok=True)

    return people, segment_lookup, person_crops


def build_frame_boxes(
    frame_map: dict[int, list[dict]],
    segments: list[VisitSegment],
    segment_lookup: dict[int, tuple[int, int]],
    width: int,
    height: int,
    person_crops: dict[int, str] | None = None,
) -> dict[str, list[dict]]:
    segment_by_id = {s.segment_id: s for s in segments}
    resolved: dict[str, list[dict]] = {}
    for frame_idx, detections in frame_map.items():
        entries = []
        for det in detections:
            segment_id = det["segment_id"]
            mapping = segment_lookup.get(segment_id)
            if mapping is None:
                continue
            global_id, visit_number = mapping
            frame_sec = det.get("timestamp", det.get("timestamp_sec", det.get("frame_sec", 0.0)))
            x1, y1, x2, y2 = det["bbox"]
            norm_bbox = det.get("norm_bbox") or [
                round(x1 / width, 5),
                round(y1 / height, 5),
                round(x2 / width, 5),
                round(y2 / height, 5),
            ]
            conf = float(det.get("confidence", det.get("conf", 0.0)))
            dwell_sec = round(max(0.0, frame_sec - det["entry_sec"]), 3)
            track_id = int(det.get("track_id", det.get("raw_track_id", 0)))
            crop_rel = (person_crops or {}).get(global_id, segment_by_id[segment_id].best_crop_path)
            entries.append(
                {
                    "global_id": global_id,
                    "display_label": f"Person #{global_id:03d}",
                    "track_id": track_id,
                    "visit_number": visit_number,
                    "timestamp": round(float(frame_sec), 3),
                    "dwell_sec": dwell_sec,
                    "confidence": conf,
                    "bbox": [x1, y1, x2, y2],
                    "norm_bbox": norm_bbox,
                    "global_person_id": global_id,
                    "raw_track_id": track_id,
                    "visit_id": segment_id,
                    "bbox_norm": norm_bbox,
                    "conf": conf,
                    "current_dwell_sec": dwell_sec,
                    "crop_url": f"/media/{crop_rel}" if crop_rel else "",
                }
            )
        if entries:
            resolved[str(frame_idx)] = entries
    return resolved


def build_track_index(
    frame_boxes: dict[str, list[dict]],
    fps: float,
    duration_sec: float,
    width: int,
    height: int,
    sample_hz: float = TRACK_SAMPLE_HZ,
) -> dict:
    """Downsampled, track-keyed keyframe series for canvas lerp interpolation."""
    min_step = 1.0 / max(1.0, sample_hz)
    max_gap = max(0.5, min_step * 3.0)
    series_map: dict[tuple[int, int, int], list[dict]] = {}
    for frame_str in sorted(frame_boxes.keys(), key=lambda k: int(k)):
        frame_idx = int(frame_str)
        for box in frame_boxes[frame_str]:
            enriched = dict(box)
            enriched.setdefault("timestamp", box.get("timestamp_sec", box.get("frame_sec", frame_idx / max(1.0, fps))))
            key = (
                int(box["global_id"]),
                int(box.get("track_id", box.get("raw_track_id", 0))),
                int(box["visit_number"]),
            )
            series_map.setdefault(key, []).append(enriched)

    tracks: list[dict] = []
    for (global_id, track_id, visit_number), boxes in sorted(series_map.items()):
        boxes.sort(key=lambda b: b["timestamp"])
        chunk: list[dict] = []
        last_t = -1e9

        def flush() -> None:
            nonlocal chunk
            if len(chunk) >= 2:
                tracks.append(
                    {
                        "global_id": global_id,
                        "display_label": f"Person #{global_id:03d}",
                        "track_id": track_id,
                        "visit_number": visit_number,
                        "keyframes": chunk,
                    }
                )
            chunk = []

        for box in boxes:
            t = float(box["timestamp"])
            if chunk and t - last_t > max_gap:
                flush()
            if not chunk or t - last_t >= min_step:
                chunk.append(
                    {
                        "timestamp": round(t, 3),
                        "bbox": box["bbox"],
                        "norm_bbox": box["norm_bbox"],
                        "confidence": box["confidence"],
                        "dwell_sec": box["dwell_sec"],
                    }
                )
                last_t = t
        if chunk and chunk[-1]["timestamp"] < boxes[-1]["timestamp"]:
            last = boxes[-1]
            chunk.append(
                {
                    "timestamp": round(float(last["timestamp"]), 3),
                    "bbox": last["bbox"],
                    "norm_bbox": last["norm_bbox"],
                    "confidence": last["confidence"],
                    "dwell_sec": last["dwell_sec"],
                }
            )
        flush()

    return {
        "fps": round(fps, 4),
        "duration_sec": round(duration_sec, 3),
        "width": width,
        "height": height,
        "sample_hz": sample_hz,
        "tracks": tracks,
    }


def run_pipeline(
    video_id: str,
    video_path: Path,
    model_name: str,
    conf_threshold: float,
    reid_threshold: float,
    progress: ProgressCallback | None = None,
    on_metadata: Callable[[float, int, int, int, float], None] | None = None,
    live_sink: LiveSink | None = None,
) -> dict:
    """End-to-end recorded video indexing pipeline."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path.name}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    if fps <= 0 or fps > 240:
        fps = 25.0
    duration_sec = frame_count / fps if frame_count > 0 else 0.0
    if on_metadata:
        on_metadata(fps, frame_count, width, height, duration_sec)

    if progress:
        progress(1.0, "Loading AI models", 0)
    extractor = EmbeddingExtractor()
    extractor.ensure_loaded()

    segments, frame_map = detect_and_track(
        video_path=video_path,
        video_id=video_id,
        model_name=model_name,
        conf_threshold=conf_threshold,
        extractor=extractor,
        fps=fps,
        total_frames=frame_count,
        width=width,
        height=height,
        progress=progress,
        reid_threshold=reid_threshold,
        live_sink=live_sink,
    )
    if progress:
        progress(73.0, "Extracting appearance embeddings", len(segments))
    embed_segments(segments, extractor, progress, len(segments))

    if progress:
        progress(88.0, "Clustering visits & re-identifying people", len(segments))
    people, segment_lookup, person_crops = cluster_segments(segments, video_id, reid_threshold)

    identity_manager = build_identity_profiles(segments, video_id)
    identity_segment_vectors: dict[int, tuple] = {}
    for segment in segments:
        face_vec = segment.face_embedding if (segment.face_available and segment.face_embedding is not None) else None
        body_vec = segment.reid_embedding if segment.reid_embedding is not None else None
        if face_vec is None and body_vec is None:
            continue
        identity_segment_vectors[int(segment.segment_id)] = (
            face_vec,
            body_vec,
            float(segment.best_face_quality_score or 0.0) if face_vec is not None else 0.0,
            float(segment.face_width_px or 0),
        )
    identity_refs = save_embedding_archive(INDEXES_DIR / video_id, identity_manager)
    identity_archive_rel = str(
        (INDEXES_DIR / video_id / EMBEDDING_ARCHIVE_NAME).relative_to(STORAGE_DIR)
    ).replace("\\", "/")
    identity_profiles_out: list[dict] = []
    for profile in identity_manager.profiles:
        entry = profile.to_dict()
        face_key, body_key = identity_refs.get(profile.identity_key, ("", ""))
        entry["face_embedding_ref"] = f"{identity_archive_rel}#{face_key}" if face_key else ""
        entry["body_embedding_ref"] = f"{identity_archive_rel}#{body_key}" if body_key else ""
        identity_profiles_out.append(entry)

    frame_boxes = build_frame_boxes(
        frame_map, segments, segment_lookup, max(1, width), max(1, height), person_crops
    )
    index_dir = INDEXES_DIR / video_id
    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / "frames.json").write_text(json.dumps(frame_boxes), encoding="utf-8")
    track_index = build_track_index(
        frame_boxes, fps, duration_sec, max(1, width), max(1, height)
    )
    (index_dir / "tracks.json").write_text(json.dumps(track_index), encoding="utf-8")

    if progress:
        progress(96.0, "Building FAISS indexes", len(people))
    save_vector_index(video_id, people)

    if progress:
        progress(100.0, "Completed", len(people))
    return {
        "people": people,
        "segments": segments,
        "identity_profiles": identity_profiles_out,
        "identity_segment_vectors": identity_segment_vectors,
        "identity_embedding_model": FACE_MODEL_NAME,
        "fps": round(fps, 4),
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "duration_sec": round(duration_sec, 3),
        "device": extractor.device,
        "reid_backend": extractor.reid_backend,
    }

