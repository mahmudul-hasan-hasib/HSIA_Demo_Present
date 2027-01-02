from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from config import (
    FACE_EMBEDDING_DIM,
    FACE_EMBEDDING_ENABLED,
    FACE_EMBEDDING_MODEL_PATH,
    IDENTITY_AMBIGUITY_MARGIN,
    IDENTITY_BODY_AMBIGUOUS_LOW,
    IDENTITY_BODY_MATCH_THRESHOLD,
    IDENTITY_BODY_SUPPORT_THRESHOLD,
    IDENTITY_FACE_CONFLICT_THRESHOLD,
    IDENTITY_FACE_MATCH_THRESHOLD,
    IDENTITY_FACE_QUALITY_FOR_MATCH,
    IDENTITY_FACE_STRONG_THRESHOLD,
    IDENTITY_MAX_TEMPORAL_OVERLAP_SEC,
)
from tracking import l2_normalize

logger = logging.getLogger(__name__)

FACE_MODEL_NAME = "opencv-sface-2021dec"
EMBEDDING_ARCHIVE_NAME = "identity_embeddings.npz"


def cosine_similarity(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    if a is None or b is None:
        return None
    va = l2_normalize(np.asarray(a, dtype=np.float32).reshape(-1))
    vb = l2_normalize(np.asarray(b, dtype=np.float32).reshape(-1))
    if va.size == 0 or vb.size == 0 or va.size != vb.size:
        return None
    if not np.all(np.isfinite(va)) or not np.all(np.isfinite(vb)):
        return None
    score = float(np.dot(va, vb))
    return max(-1.0, min(1.0, score))


class FaceEmbedder:
    """OpenCV SFace face-embedding runtime (YuNet stays the detector)."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        enabled: bool = FACE_EMBEDDING_ENABLED,
    ) -> None:
        self.model_path = Path(model_path or FACE_EMBEDDING_MODEL_PATH)
        self.enabled = bool(enabled)
        self._recognizer = None
        self._load_attempted = False
        self._warned_missing = False

    def _ensure_loaded(self):
        if not self.enabled:
            return None
        if self._recognizer is not None or self._load_attempted:
            return self._recognizer
        self._load_attempted = True
        if not self.model_path.exists():
            if not self._warned_missing:
                logger.warning(
                    "SFace model not found at %s; face embeddings unavailable (body fallback active)",
                    self.model_path,
                )
                self._warned_missing = True
            return None
        try:
            self._recognizer = cv2.FaceRecognizerSF.create(str(self.model_path), "")
        except Exception as exc:
            logger.warning("SFace recognizer failed to load (%s); body fallback active", exc)
            self._recognizer = None
        return self._recognizer

    def embed_face(
        self,
        frame_bgr: np.ndarray | None = None,
        bbox: list[float] | None = None,
        landmarks: list[float] | None = None,
        face_crop_bgr: np.ndarray | None = None,
        confidence: float = 1.0,
    ) -> np.ndarray | None:
        recognizer = self._ensure_loaded()
        if recognizer is None:
            return None
        try:
            aligned = None
            if frame_bgr is not None and bbox is not None and landmarks and len(landmarks) >= 10:
                x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
                w = max(1.0, x2 - x1)
                h = max(1.0, y2 - y1)
                row = np.array(
                    [x1, y1, w, h, *[float(v) for v in landmarks[:10]], float(confidence)],
                    dtype=np.float32,
                ).reshape(1, 15)
                aligned = recognizer.alignCrop(frame_bgr, row)
            elif face_crop_bgr is not None and face_crop_bgr.size > 0:
                aligned = cv2.resize(face_crop_bgr, (112, 112), interpolation=cv2.INTER_AREA)
            if aligned is None or aligned.size == 0:
                return None
            feature = np.asarray(recognizer.feature(aligned), dtype=np.float32).reshape(-1)
            if feature.size == 0 or not np.all(np.isfinite(feature)):
                return None
            return l2_normalize(feature)
        except Exception as exc:
            logger.warning("SFace embedding failed (%s); body fallback active", exc)
            return None


@dataclass
class HybridConfig:
    face_match_threshold: float = IDENTITY_FACE_MATCH_THRESHOLD
    face_conflict_threshold: float = IDENTITY_FACE_CONFLICT_THRESHOLD
    face_strong_threshold: float = IDENTITY_FACE_STRONG_THRESHOLD
    body_match_threshold: float = IDENTITY_BODY_MATCH_THRESHOLD
    body_support_threshold: float = IDENTITY_BODY_SUPPORT_THRESHOLD
    body_ambiguous_low: float = IDENTITY_BODY_AMBIGUOUS_LOW
    face_quality_min: float = IDENTITY_FACE_QUALITY_FOR_MATCH
    ambiguity_margin: float = IDENTITY_AMBIGUITY_MARGIN
    max_temporal_overlap_sec: float = IDENTITY_MAX_TEMPORAL_OVERLAP_SEC


@dataclass
class MatchDecision:
    matched: bool
    ambiguous: bool
    method: str
    confidence: float
    face_similarity: float | None
    body_similarity: float | None
    reason: str


def decide_hybrid_match(
    face_similarity: float | None,
    body_similarity: float | None,
    face_quality: float,
    cfg: HybridConfig | None = None,
) -> MatchDecision:
    """Conditional face-first / hybrid / body-fallback decision.

    Defaults in config.py are calibrated on Regnox CCTV crops (within-track
    positive pairs vs simultaneously overlapping different-track negatives):
    - face_strong_threshold (0.55): face evidence alone is decisive.
    - face_match_threshold (0.45): face is a credible match; weak body similarity
      does not veto a credible face match (body cosine is noisier across people).
    - face_conflict_threshold (0.32): face below this explicitly conflicts and
      vetoes body-only merging.
    - body_match_threshold (0.88): body cosine required for body-only merge.
    - body_support_threshold (0.75): body evidence required to support grey-zone face.
    """
    c = cfg or HybridConfig()
    face_usable = face_similarity is not None and face_quality >= c.face_quality_min

    if face_usable:
        fs = float(face_similarity)
        bs = body_similarity
        if fs >= c.face_strong_threshold:
            method = "hybrid" if (bs is not None and bs >= c.body_support_threshold) else "face"
            conf = min(1.0, max(fs, (0.7 * fs + 0.3 * bs) if bs is not None else fs))
            return MatchDecision(True, False, method, round(conf, 4), fs, bs, "strong_face")
        if fs >= c.face_match_threshold:
            method = "hybrid" if (bs is not None and bs >= c.body_support_threshold) else "face"
            conf = fs if bs is None else (0.75 * fs + 0.25 * bs if bs >= c.body_ambiguous_low else fs)
            return MatchDecision(True, False, method, round(min(1.0, conf), 4), fs, bs, "face_plus_body")
        if fs < c.face_conflict_threshold:
            return MatchDecision(False, False, "none", 0.0, fs, bs, "face_conflict")

        # Moderate/ambiguous face similarity band: body must support.
        if bs is not None and bs >= c.body_support_threshold:
            conf = 0.3 * fs + 0.7 * bs
            return MatchDecision(True, False, "hybrid", round(min(1.0, conf), 4), fs, bs, "face_ambig_body_support")
        return MatchDecision(False, True, "none", 0.0, fs, bs, "ambiguous_face_without_body_support")

    # Body fallback path.
    if body_similarity is None:
        return MatchDecision(False, False, "none", 0.0, face_similarity, None, "no_body_embedding")
    bs = float(body_similarity)
    if bs >= c.body_match_threshold:
        return MatchDecision(True, False, "body", round(min(1.0, bs), 4), face_similarity, bs, "body_match")
    if bs >= c.body_ambiguous_low:
        return MatchDecision(False, True, "none", 0.0, face_similarity, bs, "ambiguous_body")
    return MatchDecision(False, False, "none", 0.0, face_similarity, bs, "body_below_threshold")


def _temporal_overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


@dataclass
class IdentityAppearance:
    segment_id: int
    raw_track_id: int
    entry_sec: float
    exit_sec: float
    duration_sec: float
    best_crop_path: str
    face_crop_path: str
    match_method: str
    match_confidence: float
    face_similarity: float | None
    body_similarity: float | None

    def to_dict(self) -> dict:
        return {
            "segment_id": int(self.segment_id),
            "raw_track_id": int(self.raw_track_id),
            "entry_sec": round(float(self.entry_sec), 3),
            "exit_sec": round(float(self.exit_sec), 3),
            "duration_sec": round(float(self.duration_sec), 3),
            "best_crop_path": self.best_crop_path,
            "face_crop_path": self.face_crop_path,
            "match_method": self.match_method,
            "match_confidence": round(float(self.match_confidence), 4),
            "face_similarity": round(float(self.face_similarity), 4) if self.face_similarity is not None else None,
            "body_similarity": round(float(self.body_similarity), 4) if self.body_similarity is not None else None,
        }


@dataclass
class IdentityProfileRecord:
    identity_key: str
    person_index: int
    identity_source: str
    best_face_crop_path: str
    best_face_quality_score: float
    face_embedding: np.ndarray | None
    body_embedding: np.ndarray | None
    best_body_crop_path: str
    embedding_model: str
    identity_confidence: float
    first_seen_sec: float
    last_seen_sec: float
    total_dwell_sec: float
    appearance_count: int
    track_ids: list[int] = field(default_factory=list)
    appearances: list[IdentityAppearance] = field(default_factory=list)
    body_sample_count: int = 0

    def to_dict(self) -> dict:
        return {
            "identity_key": self.identity_key,
            "person_index": int(self.person_index),
            "identity_source": self.identity_source,
            "best_face_crop_path": self.best_face_crop_path,
            "best_face_quality_score": round(float(self.best_face_quality_score), 4),
            "best_body_crop_path": self.best_body_crop_path,
            "has_face_embedding": self.face_embedding is not None,
            "has_body_embedding": self.body_embedding is not None,
            "embedding_model": self.embedding_model,
            "identity_confidence": round(float(self.identity_confidence), 4),
            "first_seen_sec": round(float(self.first_seen_sec), 3),
            "last_seen_sec": round(float(self.last_seen_sec), 3),
            "total_dwell_sec": round(float(self.total_dwell_sec), 3),
            "appearance_count": int(self.appearance_count),
            "track_ids": [int(t) for t in self.track_ids],
            "appearances": [a.to_dict() for a in self.appearances],
        }


class IdentityProfileManager:
    """Maintains persistent per-video identity profiles over fragmented tracks.

    Scope is a single video only; never compares or merges across videos.
    """

    def __init__(self, video_id: str, cfg: HybridConfig | None = None, model_name: str = FACE_MODEL_NAME) -> None:
        self.video_id = video_id
        self.cfg = cfg or HybridConfig()
        self.model_name = model_name
        self.profiles: list[IdentityProfileRecord] = []
        self.segment_to_profile: dict[int, str] = {}
        self.segment_decisions: dict[int, MatchDecision] = {}
        self._face_prototypes: dict[str, list[np.ndarray]] = {}

    def _refresh_aggregates(self, p: IdentityProfileRecord) -> None:
        p.appearance_count = len(p.appearances)
        p.track_ids = list(dict.fromkeys(tid for a in p.appearances for tid in [a.raw_track_id]))
        p.first_seen_sec = round(min(a.entry_sec for a in p.appearances), 3) if p.appearances else 0.0
        p.last_seen_sec = round(max(a.exit_sec for a in p.appearances), 3) if p.appearances else 0.0
        p.total_dwell_sec = round(sum(a.duration_sec for a in p.appearances), 3) if p.appearances else 0.0
        # Running identity confidence from association confidences (new-profile seed = 1.0)
        confs = [a.match_confidence for a in p.appearances]
        p.identity_confidence = round(sum(confs) / len(confs), 4) if confs else 1.0
        if p.face_embedding is not None:
            p.identity_source = (
                "hybrid"
                if any(a.match_method == "hybrid" for a in p.appearances)
                else "face"
            )
        else:
            p.identity_source = "body"

    def _profile_start_end(self, p: IdentityProfileRecord) -> tuple[float, float]:
        starts = [a.entry_sec for a in p.appearances]
        ends = [a.exit_sec for a in p.appearances]
        return (min(starts), max(ends)) if starts else (p.first_seen_sec, p.last_seen_sec)

    def _profile_has_track(self, profile: IdentityProfileRecord, raw_track_id: int) -> bool:
        return any(int(a.raw_track_id) == int(raw_track_id) for a in profile.appearances)

    def _can_merge_profiles(self, src: IdentityProfileRecord, dst: IdentityProfileRecord) -> tuple[bool, MatchDecision]:
        for a in src.appearances:
            for b in dst.appearances:
                if _temporal_overlap(a.entry_sec, a.exit_sec, b.entry_sec, b.exit_sec) > self.cfg.max_temporal_overlap_sec:
                    return False, MatchDecision(False, False, "none", 0.0, None, None, "temporal_conflict")
        f_sim = cosine_similarity(src.face_embedding, dst.face_embedding)
        if src.face_embedding is not None:
            for proto in self._face_prototypes.get(dst.identity_key, ()):
                ps = cosine_similarity(src.face_embedding, proto)
                if ps is not None and (f_sim is None or ps > f_sim):
                    f_sim = ps
        b_sim = cosine_similarity(src.body_embedding, dst.body_embedding)
        q = max(float(src.best_face_quality_score or 0.0), float(dst.best_face_quality_score or 0.0))
        decision = decide_hybrid_match(f_sim, b_sim, q, self.cfg)
        if decision.matched:
            return True, decision
        if f_sim is not None and f_sim >= self.cfg.face_strong_threshold:
            return True, MatchDecision(True, False, "face", float(f_sim), f_sim, b_sim, "strong_face_canonical_merge")
        if f_sim is None and b_sim is not None and b_sim >= self.cfg.body_match_threshold:
            return True, MatchDecision(True, False, "body", float(b_sim), None, b_sim, "body_canonical_merge")
        return False, decision

    def _merge_profile_into(self, src: IdentityProfileRecord, dst: IdentityProfileRecord, decision: MatchDecision) -> None:
        if src is dst or src not in self.profiles:
            return
        for app in list(src.appearances):
            if any(a.segment_id == app.segment_id for a in dst.appearances):
                continue
            moved = IdentityAppearance(
                segment_id=int(app.segment_id),
                raw_track_id=int(app.raw_track_id),
                entry_sec=float(app.entry_sec),
                exit_sec=float(app.exit_sec),
                duration_sec=float(app.duration_sec),
                best_crop_path=app.best_crop_path,
                face_crop_path=app.face_crop_path,
                match_method=decision.method if decision.method != "none" else app.match_method,
                match_confidence=max(float(app.match_confidence or 0.0), float(decision.confidence or 0.0)),
                face_similarity=app.face_similarity if app.face_similarity is not None else decision.face_similarity,
                body_similarity=app.body_similarity if app.body_similarity is not None else decision.body_similarity,
            )
            dst.appearances.append(moved)
            self.segment_to_profile[int(moved.segment_id)] = dst.identity_key
            self.segment_decisions[int(moved.segment_id)] = decision
        if src.body_embedding is not None:
            if dst.body_embedding is None:
                dst.body_embedding = l2_normalize(src.body_embedding)
                dst.best_body_crop_path = dst.best_body_crop_path or src.best_body_crop_path
                dst.body_sample_count = max(1, int(src.body_sample_count or 1))
            else:
                n = max(1, int(dst.body_sample_count or 1))
                m = max(1, int(src.body_sample_count or 1))
                dst.body_embedding = l2_normalize((dst.body_embedding * n + l2_normalize(src.body_embedding) * m) / (n + m))
                dst.body_sample_count = n + m
                if not dst.best_body_crop_path:
                    dst.best_body_crop_path = src.best_body_crop_path
        if src.face_embedding is not None:
            if dst.face_embedding is None or float(src.best_face_quality_score or 0.0) >= float(dst.best_face_quality_score or 0.0):
                dst.face_embedding = l2_normalize(src.face_embedding)
                dst.best_face_quality_score = max(float(dst.best_face_quality_score or 0.0), float(src.best_face_quality_score or 0.0))
                if src.best_face_crop_path:
                    dst.best_face_crop_path = src.best_face_crop_path
            protos = self._face_prototypes.setdefault(dst.identity_key, [])
            for p in self._face_prototypes.get(src.identity_key, []):
                pn = l2_normalize(p)
                if not any(float(np.dot(pn, e)) > 0.995 for e in protos):
                    protos.append(pn)
            src_proto = l2_normalize(src.face_embedding)
            if not any(float(np.dot(src_proto, e)) > 0.995 for e in protos):
                protos.append(src_proto)
            if len(protos) > 8:
                del protos[:-8]
        self._refresh_aggregates(dst)
        self._face_prototypes.pop(src.identity_key, None)
        if src in self.profiles:
            self.profiles.remove(src)

    def merge_duplicate_profiles(self) -> None:
        merged = True
        while merged:
            merged = False
            ordered = sorted(self.profiles, key=lambda p: (-(1 if p.face_embedding is not None else 0), -len(p.appearances), p.person_index))
            for i, dst in enumerate(ordered):
                for src in ordered[i + 1:]:
                    if src not in self.profiles or dst not in self.profiles:
                        continue
                    ok, decision = self._can_merge_profiles(src, dst)
                    if not ok:
                        continue
                    self._merge_profile_into(src, dst, decision)
                    merged = True
                    break
                if merged:
                    break

    def associate_segment(
        self,
        *,
        segment_id: int,
        raw_track_id: int,
        entry_sec: float,
        exit_sec: float,
        duration_sec: float,
        body_embedding: np.ndarray | None,
        face_embedding: np.ndarray | None,
        face_quality: float,
        best_crop_path: str,
        face_crop_path: str,
    ) -> tuple[IdentityProfileRecord, MatchDecision]:
        face_emb = l2_normalize(face_embedding) if face_embedding is not None and face_quality >= self.cfg.face_quality_min else None
        body_emb = l2_normalize(body_embedding) if body_embedding is not None else None

        # Canonical identity rule: same raw track must never mint a second identity.
        same_track_profiles = [p for p in self.profiles if self._profile_has_track(p, raw_track_id)]
        forced_profile = sorted(same_track_profiles, key=lambda p: (-len(p.appearances), p.person_index))[0] if same_track_profiles else None

        candidates: list[tuple[float, IdentityProfileRecord, MatchDecision]] = []
        any_ambiguous = False
        for profile in self.profiles:
            if forced_profile is not None and profile is not forced_profile:
                continue
            overlap = max(
                (_temporal_overlap(entry_sec, exit_sec, a.entry_sec, a.exit_sec) for a in profile.appearances),
                default=0.0,
            )
            # Two tracks seen simultaneously for long cannot be the same physical person.
            if overlap > self.cfg.max_temporal_overlap_sec and forced_profile is None:
                continue
            # Do not pull segment into profile window if far inside another profile's contiguous window.
            f_sim = cosine_similarity(face_emb, profile.face_embedding)
            if face_emb is not None:
                for proto in self._face_prototypes.get(profile.identity_key, ()):
                    ps = cosine_similarity(face_emb, proto)
                    if ps is not None and (f_sim is None or ps > f_sim):
                        f_sim = ps
            b_sim = cosine_similarity(body_emb, profile.body_embedding)
            q = face_quality if face_emb is not None else 0.0
            decision = decide_hybrid_match(f_sim, b_sim, q, self.cfg)
            if decision.matched:
                candidates.append((decision.confidence, profile, decision))
            elif decision.ambiguous and forced_profile is None:
                any_ambiguous = True

        chosen_profile = None
        chosen_decision = None
        if forced_profile is not None:
            chosen_profile = forced_profile
            if candidates:
                chosen_decision = candidates[0][2]
                chosen_decision = MatchDecision(True, False, "track_continuity", max(1.0, chosen_decision.confidence), chosen_decision.face_similarity, chosen_decision.body_similarity, "same_track_continuity")
            else:
                f_sim = cosine_similarity(face_emb, forced_profile.face_embedding)
                b_sim = cosine_similarity(body_emb, forced_profile.body_embedding)
                chosen_decision = MatchDecision(True, False, "track_continuity", 1.0, f_sim, b_sim, "same_track_continuity")
        elif candidates:
            candidates.sort(key=lambda item: item[0], reverse=True)
            # Ambiguity guard: top-2 different profiles nearly tied -> do not force assignment.
            if len(candidates) >= 2 and (candidates[0][0] - candidates[1][0]) < self.cfg.ambiguity_margin:
                any_ambiguous = True
            else:
                chosen_profile = candidates[0][1]
                chosen_decision = candidates[0][2]

        appearance_face_path = face_crop_path if face_emb is not None else ""
        if chosen_profile is not None and chosen_decision is not None:
            profile = chosen_profile
            decision = chosen_decision
            app = IdentityAppearance(
                segment_id=int(segment_id),
                raw_track_id=int(raw_track_id),
                entry_sec=float(entry_sec),
                exit_sec=float(exit_sec),
                duration_sec=float(duration_sec),
                best_crop_path=best_crop_path,
                face_crop_path=face_crop_path if face_emb is not None else "",
                match_method=decision.method,
                match_confidence=decision.confidence,
                face_similarity=decision.face_similarity,
                body_similarity=decision.body_similarity,
            )
            profile.appearances.append(app)
            if face_emb is not None and (face_quality > profile.best_face_quality_score or not profile.best_face_crop_path):
                profile.face_embedding = face_emb
                profile.best_face_crop_path = face_crop_path
                profile.best_face_quality_score = round(float(face_quality), 4)
            elif profile.face_embedding is None and face_emb is not None:
                profile.face_embedding = face_emb
                profile.best_face_crop_path = face_crop_path
                profile.best_face_quality_score = round(float(face_quality), 4)
            if face_emb is not None:
                bank = self._face_prototypes.setdefault(profile.identity_key, [])
                pn = l2_normalize(face_emb)
                if not any(float(np.dot(pn, e)) > 0.995 for e in bank):
                    bank.append(pn)
                if len(bank) > 8:
                    del bank[:-8]
            if body_emb is not None:
                if profile.body_embedding is None:
                    profile.body_embedding = body_emb
                    profile.best_body_crop_path = best_crop_path
                    profile.body_sample_count = 1
                else:
                    n = max(1, profile.body_sample_count)
                    profile.body_embedding = l2_normalize((profile.body_embedding * n + body_emb) / (n + 1))
                    profile.body_sample_count = n + 1
            if best_crop_path and not profile.best_body_crop_path:
                profile.best_body_crop_path = best_crop_path
            self._refresh_aggregates(profile)
            self.segment_to_profile[int(segment_id)] = profile.identity_key
            self.segment_decisions[int(segment_id)] = decision
            # If a body_fallback profile just gained strong face evidence, merge into canonical face identity.
            self.merge_duplicate_profiles()
            return profile, decision

        # Create a separate identity profile (conservative: never force uncertain merges).
        index = len(self.profiles) + 1
        key = f"{self.video_id}_id_{index:04d}"
        decision = MatchDecision(
            False,
            any_ambiguous,
            "new_profile",
            1.0 if face_emb is not None else 0.7,
            None,
            None,
            "ambiguous_new_profile" if any_ambiguous else "new_profile",
        )
        initial_source = "face" if face_emb is not None else "body"
        profile = IdentityProfileRecord(
            identity_key=key,
            person_index=index,
            identity_source=initial_source,
            best_face_crop_path=face_crop_path if face_emb is not None else "",
            best_face_quality_score=round(float(face_quality), 4) if face_emb is not None else 0.0,
            face_embedding=face_emb,
            body_embedding=body_emb,
            best_body_crop_path=best_crop_path,
            embedding_model=self.model_name,
            identity_confidence=1.0 if face_emb is not None else 0.7,
            first_seen_sec=round(float(entry_sec), 3),
            last_seen_sec=round(float(exit_sec), 3),
            total_dwell_sec=round(float(duration_sec), 3),
            appearance_count=1,
            track_ids=[int(raw_track_id)],
            appearances=[
                IdentityAppearance(
                    segment_id=int(segment_id),
                    raw_track_id=int(raw_track_id),
                    entry_sec=float(entry_sec),
                    exit_sec=float(exit_sec),
                    duration_sec=float(duration_sec),
                    best_crop_path=best_crop_path,
                    face_crop_path=face_crop_path if face_emb is not None else "",
                    match_method="new_profile",
                    match_confidence=1.0 if face_emb is not None else 0.7,
                    face_similarity=None,
                    body_similarity=None,
                )
            ],
            body_sample_count=1 if body_emb is not None else 0,
        )
        self.profiles.append(profile)
        if face_emb is not None:
            self._face_prototypes[key] = [face_emb]
        self.segment_to_profile[int(segment_id)] = profile.identity_key
        self.segment_decisions[int(segment_id)] = decision
        self.merge_duplicate_profiles()
        return profile, decision

    def to_summary_list(self) -> list[dict]:
        return [p.to_dict() for p in self.profiles]


def save_embedding_archive(index_dir: Path, manager: IdentityProfileManager) -> dict[str, tuple[str, str]]:
    """Persist per-profile face/body vectors once in an NPZ archive; return ref strings."""
    index_dir.mkdir(parents=True, exist_ok=True)
    archive_path = index_dir / EMBEDDING_ARCHIVE_NAME
    payload: dict[str, np.ndarray] = {}
    refs: dict[str, tuple[str, str]] = {}
    for profile in manager.profiles:
        face_key = f"{profile.identity_key}__face"
        body_key = f"{profile.identity_key}__body"
        if profile.face_embedding is not None:
            payload[face_key] = profile.face_embedding.astype(np.float32)
        if profile.body_embedding is not None:
            payload[body_key] = profile.body_embedding.astype(np.float32)
        refs[profile.identity_key] = (face_key if profile.face_embedding is not None else "", body_key if profile.body_embedding is not None else "")
    if payload:
        np.savez(archive_path, **payload)
    elif archive_path.exists():
        archive_path.unlink(missing_ok=True)
    return refs


_ARCHIVE_CACHE: dict[tuple[str, float], dict[str, np.ndarray]] = {}


def load_embedding_ref(storage_root: Path, archive_rel_path: str, vector_key: str) -> np.ndarray | None:
    if not archive_rel_path or not vector_key:
        return None
    try:
        path = (Path(storage_root) / archive_rel_path).resolve()
        if not path.exists():
            return None
        mtime = path.stat().st_mtime
        cache_key = (str(path), mtime)
        if cache_key not in _ARCHIVE_CACHE:
            with np.load(path, allow_pickle=False) as data:
                _ARCHIVE_CACHE.clear()
                _ARCHIVE_CACHE[cache_key] = {k: data[k] for k in data.files}
        vec = _ARCHIVE_CACHE[cache_key].get(vector_key)
        return np.asarray(vec, dtype=np.float32) if vec is not None else None
    except Exception as exc:
        logger.warning("Could not load identity embedding ref (%s/%s): %s", archive_rel_path, vector_key, exc)
        return None


def load_profile_embedding(storage_root: Path, combined_ref: str) -> np.ndarray | None:
    if not combined_ref or "#" not in combined_ref:
        return None
    archive_rel_path, vector_key = combined_ref.split("#", 1)
    return load_embedding_ref(storage_root, archive_rel_path, vector_key)
