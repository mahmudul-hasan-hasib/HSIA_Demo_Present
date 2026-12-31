from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from config import (
    CROSS_VIDEO_BODY_AMBIGUOUS_LOW,
    CROSS_VIDEO_BODY_MATCH_THRESHOLD,
    CROSS_VIDEO_BODY_SUPPORT_THRESHOLD,
    CROSS_VIDEO_FACE_CONFLICT_THRESHOLD,
    CROSS_VIDEO_FACE_MATCH_THRESHOLD,
    CROSS_VIDEO_FACE_MIN_WIDTH_PX,
    CROSS_VIDEO_FACE_QUALITY_MIN,
    CROSS_VIDEO_FACE_STRONG_THRESHOLD,
    CROSS_VIDEO_INDEX_LRU_MAX_BYTES,
    CROSS_VIDEO_INDEX_LRU_MAX_FILES,
    CROSS_VIDEO_MAX_FACE_PROTOTYPES,
    FACE_EMBEDDING_DIM,
)

logger = logging.getLogger(__name__)

SEGMENT_VECTOR_ARCHIVE_NAME = "segment_identity_vectors.npz"
LINK_KEY_PREFIX = "link_"


def _l2(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-8 or not np.isfinite(norm):
        return arr * 0.0
    return arr / norm


def _unit_similarity(a: np.ndarray, b: np.ndarray) -> float | None:
    va = _l2(a)
    vb = _l2(b)
    if va.size == 0 or va.size != vb.size:
        return None
    if not np.all(np.isfinite(va)) or not np.all(np.isfinite(vb)):
        return None
    return max(-1.0, min(1.0, float(np.dot(va, vb))))


def _valid_vec(vec) -> np.ndarray | None:
    if vec is None:
        return None
    try:
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    except Exception:
        return None
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    if float(np.linalg.norm(arr)) <= 1e-8:
        return None
    return _l2(arr)


def _as_list(value) -> list:
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        if value.ndim == 1:
            return [value]
        if value.ndim >= 2:
            return [row for row in value]
        return []
    if isinstance(value, (str, bytes)):
        return []
    return list(value)


def _scalar_float(arrays: dict[str, np.ndarray], key: str, default: float = 0.0) -> float:
    arr = arrays.get(key)
    if arr is None:
        return float(default)
    flat = np.asarray(arr, dtype=np.float32).reshape(-1)
    if flat.size == 0 or not np.isfinite(flat[0]):
        return float(default)
    return float(flat[0])


@dataclass
class CrossVideoConfig:
    face_match_threshold: float = CROSS_VIDEO_FACE_MATCH_THRESHOLD
    face_strong_threshold: float = CROSS_VIDEO_FACE_STRONG_THRESHOLD
    face_conflict_threshold: float = CROSS_VIDEO_FACE_CONFLICT_THRESHOLD
    body_match_threshold: float = CROSS_VIDEO_BODY_MATCH_THRESHOLD
    body_support_threshold: float = CROSS_VIDEO_BODY_SUPPORT_THRESHOLD
    body_ambiguous_low: float = CROSS_VIDEO_BODY_AMBIGUOUS_LOW
    face_quality_min: float = CROSS_VIDEO_FACE_QUALITY_MIN
    face_min_width_px: float = float(CROSS_VIDEO_FACE_MIN_WIDTH_PX)
    max_prototypes: int = CROSS_VIDEO_MAX_FACE_PROTOTYPES

    @classmethod
    def from_overrides(cls, overrides: dict | None = None, **kwargs) -> "CrossVideoConfig":
        data: dict = {}
        if overrides:
            if not isinstance(overrides, dict):
                raise ValueError("Cross-video settings overrides must be an object")
            data.update(overrides)
        data.update(kwargs)
        clean = {k: v for k, v in data.items() if v is not None}
        valid_fields = set(cls.__dataclass_fields__.keys())
        unknown = sorted(set(clean.keys()) - valid_fields)
        if unknown:
            raise ValueError(f"Unknown cross-video setting(s): {', '.join(unknown)}")

        cfg = cls()
        for key, value in clean.items():
            if key == "max_prototypes":
                if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                    raise ValueError("max_prototypes must be an integer between 1 and 64")
                ivalue = int(value)
                if ivalue < 1 or ivalue > 64:
                    raise ValueError("max_prototypes must be between 1 and 64")
                setattr(cfg, key, ivalue)
                continue
            try:
                fvalue = float(value)
            except Exception as exc:
                raise ValueError(f"{key} must be a number") from exc
            if key == "face_min_width_px":
                if not np.isfinite(fvalue) or fvalue < 0.0:
                    raise ValueError("face_min_width_px must be >= 0")
            elif not np.isfinite(fvalue) or fvalue < 0.0 or fvalue > 1.0:
                raise ValueError(f"{key} must be between 0 and 1")
            setattr(cfg, key, fvalue)

        if not (0.0 <= cfg.face_conflict_threshold <= cfg.face_match_threshold <= cfg.face_strong_threshold <= 1.0):
            raise ValueError(
                "Face thresholds must satisfy 0 <= face_conflict_threshold <= face_match_threshold "
                "<= face_strong_threshold <= 1"
            )
        return cfg

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CrossVideoDecision:
    matched: bool
    rejected: bool
    ambiguous: bool
    method: str
    internal_confidence: float
    face_similarity: float | None
    face_max_similarity: float | None
    body_similarity: float | None
    supporting_face_pairs: int
    face_prototypes_used: int
    reason: str
    explanation: str
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _prepare_face_prototypes(
    vectors,
    qualities: Sequence | None,
    widths: Sequence | None,
    cfg: CrossVideoConfig,
) -> tuple[list[np.ndarray], list[float], list[float]]:
    raw_vecs = _as_list(vectors)
    candidates: list[tuple[float, float, np.ndarray]] = []
    for i, item in enumerate(raw_vecs):
        vec = _valid_vec(item)
        if vec is None or vec.size != FACE_EMBEDDING_DIM:
            continue
        q = 1.0
        if qualities is not None and i < len(qualities) and qualities[i] is not None:
            try:
                q = float(qualities[i])
            except Exception:
                q = 0.0
        w = 0.0
        if widths is not None and i < len(widths) and widths[i] is not None:
            try:
                w = float(widths[i])
            except Exception:
                w = 0.0
        if q < cfg.face_quality_min:
            continue
        if w > 0.0 and w < cfg.face_min_width_px:
            continue
        candidates.append((q, w, vec))

    candidates.sort(key=lambda item: item[0], reverse=True)
    out_v: list[np.ndarray] = []
    out_q: list[float] = []
    out_w: list[float] = []
    seen: set[bytes] = set()
    for q, w, vec in candidates:
        key = vec.tobytes()
        if key in seen:
            continue
        seen.add(key)
        out_v.append(vec)
        out_q.append(q)
        out_w.append(w)
        if len(out_v) >= cfg.max_prototypes:
            break
    return out_v, out_q, out_w


def _prepare_body_vectors(vectors, max_count: int) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    seen: set[bytes] = set()
    dim: int | None = None
    for item in _as_list(vectors):
        vec = _valid_vec(item)
        if vec is None:
            continue
        if dim is None:
            dim = int(vec.size)
        elif vec.size != dim:
            continue
        key = vec.tobytes()
        if key in seen:
            continue
        seen.add(key)
        out.append(vec)
        if len(out) >= max_count:
            break
    return out


def _pairwise_matrix(a_vecs: list[np.ndarray], b_vecs: list[np.ndarray]) -> np.ndarray | None:
    if not a_vecs or not b_vecs or a_vecs[0].size != b_vecs[0].size:
        return None
    mat_a = np.stack(a_vecs).astype(np.float32)
    mat_b = np.stack(b_vecs).astype(np.float32)
    sims = mat_a @ mat_b.T
    return np.clip(sims, -1.0, 1.0)


def decide_cross_video_match(
    source_faces,
    target_faces,
    source_bodies=None,
    target_bodies=None,
    *,
    source_face_qualities: Sequence | None = None,
    target_face_qualities: Sequence | None = None,
    source_face_widths: Sequence | None = None,
    target_face_widths: Sequence | None = None,
    cfg: CrossVideoConfig | None = None,
) -> CrossVideoDecision:
    """Cross-video face-first / hybrid decision over filtered multi-prototype evidence.

    internal_confidence is a heuristic decision score for ranking, NOT a calibrated
    probability of identity. Low body similarity never vetoes face evidence; a face
    conflict always vetoes body-only evidence.
    """
    c = cfg or CrossVideoConfig()
    src_faces, _, _ = _prepare_face_prototypes(source_faces, source_face_qualities, source_face_widths, c)
    tgt_faces, _, _ = _prepare_face_prototypes(target_faces, target_face_qualities, target_face_widths, c)
    src_bodies = _prepare_body_vectors(source_bodies, c.max_prototypes)
    tgt_bodies = _prepare_body_vectors(target_bodies, c.max_prototypes)

    f_mat = _pairwise_matrix(src_faces, tgt_faces)
    b_mat = _pairwise_matrix(src_bodies, tgt_bodies)

    f_max: float | None = None
    f_sim: float | None = None
    support_pairs = 0
    if f_mat is not None and f_mat.size > 0:
        flat = np.sort(f_mat.reshape(-1))[::-1]
        f_max = float(flat[0])
        top3 = flat[:3]
        f_sim = float(0.5 * f_max + 0.5 * float(np.mean(top3)))
        support_pairs = int(np.sum(f_mat >= c.face_match_threshold))

    b_sim: float | None = None
    if b_mat is not None and b_mat.size > 0:
        b_sim = float(np.max(b_mat))

    fs_r = round(f_sim, 4) if f_sim is not None else None
    fmax_r = round(f_max, 4) if f_max is not None else None
    bs_r = round(b_sim, 4) if b_sim is not None else None
    n_src_face = len(src_faces)
    n_tgt_face = len(tgt_faces)

    if f_sim is not None and f_max is not None:
        warnings: list[str] = []
        if n_src_face == 1 or n_tgt_face == 1:
            warnings.append("single_face_prototype")

        if f_sim >= c.face_strong_threshold:
            body_supports = b_sim is not None and b_sim >= c.body_support_threshold
            method = "hybrid" if body_supports else "face"
            conf = min(1.0, 0.75 * f_sim + 0.25 * b_sim) if body_supports else f_sim
            text = f"Strong facial match across {n_src_face}x{n_tgt_face} prototypes (score {f_sim:.3f}, max {f_max:.3f})"
            if body_supports:
                text += f", corroborated by body similarity {b_sim:.3f}"
            elif b_sim is not None and b_sim < c.body_support_threshold:
                warnings.append("clothing_change_suspected")
                text += (
                    f"; body similarity {b_sim:.3f} is below support threshold (possible clothing change, "
                    "viewpoint, or body-crop noise) and did not veto the face match"
                )
            text += "."
            return CrossVideoDecision(
                matched=True,
                rejected=False,
                ambiguous=False,
                method=method,
                internal_confidence=round(min(1.0, conf), 4),
                face_similarity=fs_r,
                face_max_similarity=fmax_r,
                body_similarity=bs_r,
                supporting_face_pairs=support_pairs,
                face_prototypes_used=n_src_face + n_tgt_face,
                reason="strong_face_body_support" if body_supports else "strong_face",
                explanation=text,
                warnings=warnings,
            )

        if f_sim >= c.face_match_threshold:
            body_supports = b_sim is not None and b_sim >= c.body_support_threshold
            method = "hybrid" if body_supports else "face"
            conf = min(1.0, 0.75 * f_sim + 0.25 * b_sim) if body_supports else f_sim
            text = f"Facial match above match threshold ({f_sim:.3f} >= {c.face_match_threshold:.2f})"
            if body_supports:
                text += f" with supporting body similarity {b_sim:.3f}"
            elif b_sim is not None:
                warnings.append("clothing_change_suspected")
                text += (
                    f"; lower body similarity {b_sim:.3f} does not veto facial evidence "
                    "(possible clothing change or viewpoint difference)"
                )
            else:
                text += " without body vector evidence"
            text += "."
            return CrossVideoDecision(
                matched=True,
                rejected=False,
                ambiguous=False,
                method=method,
                internal_confidence=round(min(1.0, conf), 4),
                face_similarity=fs_r,
                face_max_similarity=fmax_r,
                body_similarity=bs_r,
                supporting_face_pairs=support_pairs,
                face_prototypes_used=n_src_face + n_tgt_face,
                reason="face_match_body_support" if body_supports else "face_match_low_body_not_vetoed",
                explanation=text,
                warnings=warnings,
            )

        if f_sim < c.face_conflict_threshold:
            b_txt = f"{b_sim:.3f}" if b_sim is not None else "unavailable"
            return CrossVideoDecision(
                matched=False,
                rejected=True,
                ambiguous=False,
                method="none",
                internal_confidence=0.0,
                face_similarity=fs_r,
                face_max_similarity=fmax_r,
                body_similarity=bs_r,
                supporting_face_pairs=support_pairs,
                face_prototypes_used=n_src_face + n_tgt_face,
                reason="face_conflict_vetoes_body",
                explanation=(
                    f"Facial evidence conflicts ({f_sim:.3f} < conflict threshold {c.face_conflict_threshold:.2f}); "
                    f"body similarity ({b_txt}) is not allowed to override conflicting face evidence."
                ),
                warnings=["face_conflict"],
            )

        body_supports = b_sim is not None and b_sim >= c.body_support_threshold
        if body_supports:
            conf = min(1.0, 0.4 * f_sim + 0.6 * b_sim)
            return CrossVideoDecision(
                matched=True,
                rejected=False,
                ambiguous=False,
                method="hybrid",
                internal_confidence=round(conf, 4),
                face_similarity=fs_r,
                face_max_similarity=fmax_r,
                body_similarity=bs_r,
                supporting_face_pairs=support_pairs,
                face_prototypes_used=n_src_face + n_tgt_face,
                reason="grey_face_with_body_support",
                explanation=(
                    f"Face score {f_sim:.3f} is in the borderline band "
                    f"[{c.face_conflict_threshold:.2f}, {c.face_match_threshold:.2f}) and is supported by "
                    f"body similarity {b_sim:.3f} (>= {c.body_support_threshold:.2f}); requires human review."
                ),
                warnings=["borderline_face_supported_by_body"],
            )
        return CrossVideoDecision(
            matched=False,
            rejected=False,
            ambiguous=True,
            method="none",
            internal_confidence=0.0,
            face_similarity=fs_r,
            face_max_similarity=fmax_r,
            body_similarity=bs_r,
            supporting_face_pairs=support_pairs,
            face_prototypes_used=n_src_face + n_tgt_face,
            reason="grey_face_without_body_support",
            explanation=(
                f"Borderline face similarity {f_sim:.3f} without sufficient body support "
                f"({f'{b_sim:.3f}' if b_sim is not None else 'no body vector'} vs {c.body_support_threshold:.2f})."
            ),
            warnings=["ambiguous_not_stored_as_candidate"],
        )

    # Body fallback only when usable face evidence is absent on at least one side.
    warnings = ["body_only_face_evidence_unavailable"]
    missing_side = "source" if not src_faces else ("target" if not tgt_faces else "both")
    if b_sim is None:
        return CrossVideoDecision(
            matched=False,
            rejected=True,
            ambiguous=False,
            method="none",
            internal_confidence=0.0,
            face_similarity=None,
            face_max_similarity=None,
            body_similarity=None,
            supporting_face_pairs=0,
            face_prototypes_used=n_src_face + n_tgt_face,
            reason="no_usable_face_or_body",
            explanation=(
                f"No cross-video face similarity available (usable face prototypes missing on {missing_side} side) "
                "and no comparable body embeddings."
            ),
            warnings=warnings,
        )

    if b_sim >= c.body_match_threshold:
        return CrossVideoDecision(
            matched=True,
            rejected=False,
            ambiguous=False,
            method="body",
            internal_confidence=round(min(1.0, b_sim), 4),
            face_similarity=None,
            face_max_similarity=None,
            body_similarity=bs_r,
            supporting_face_pairs=0,
            face_prototypes_used=n_src_face + n_tgt_face,
            reason="body_match_face_unavailable",
            explanation=(
                f"High body similarity {b_sim:.3f} (>= {c.body_match_threshold:.2f}) with usable face evidence missing "
                f"on {missing_side} side. Clothing-based similarity alone cannot confirm identity; review manually."
            ),
            warnings=warnings + ["body_only_identity_uncertain"],
        )
    if b_sim >= c.body_ambiguous_low:
        return CrossVideoDecision(
            matched=False,
            rejected=False,
            ambiguous=True,
            method="none",
            internal_confidence=0.0,
            face_similarity=None,
            face_max_similarity=None,
            body_similarity=bs_r,
            supporting_face_pairs=0,
            face_prototypes_used=n_src_face + n_tgt_face,
            reason="ambiguous_body_only",
            explanation=(
                f"Body similarity {b_sim:.3f} falls in the ambiguous band "
                f"[{c.body_ambiguous_low:.2f}, {c.body_match_threshold:.2f}) without usable face evidence. Not stored as candidate."
            ),
            warnings=warnings,
        )
    return CrossVideoDecision(
        matched=False,
        rejected=True,
        ambiguous=False,
        method="none",
        internal_confidence=0.0,
        face_similarity=None,
        face_max_similarity=None,
        body_similarity=bs_r,
        supporting_face_pairs=0,
        face_prototypes_used=n_src_face + n_tgt_face,
        reason="body_below_threshold",
        explanation=(
            f"Body similarity {b_sim:.3f} is below ambiguous floor {c.body_ambiguous_low:.2f} and no usable face evidence."
        ),
        warnings=warnings,
    )


class MultiArchiveVectorCache:
    """Bounded thread-safe LRU for multiple NPZ archives keyed by (mtime_ns, size)."""

    def __init__(self, max_files: int = CROSS_VIDEO_INDEX_LRU_MAX_FILES, max_bytes: int = CROSS_VIDEO_INDEX_LRU_MAX_BYTES) -> None:
        self.max_files = max(1, int(max_files))
        self.max_bytes = max(1024 * 1024, int(max_bytes))
        self._lock = threading.RLock()
        self._entries: "OrderedDict[str, tuple[tuple[int, int], dict[str, np.ndarray], int]]" = OrderedDict()
        self._approx_bytes = 0
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _stat_sig(path: Path) -> tuple[int, int] | None:
        try:
            st = Path(path).stat()
            return (int(st.st_mtime_ns), int(st.st_size))
        except OSError:
            return None

    def get_archive(self, path: Path | str) -> dict[str, np.ndarray]:
        resolved = str(Path(path).resolve())
        sig = self._stat_sig(Path(resolved))
        if sig is None:
            with self._lock:
                self.misses += 1
            return {}
        with self._lock:
            existing = self._entries.get(resolved)
            if existing is not None and existing[0] == sig:
                self._entries.move_to_end(resolved)
                self.hits += 1
                return existing[1]

        loaded: dict[str, np.ndarray] = {}
        approx = 0
        try:
            with np.load(resolved, allow_pickle=False) as zf:
                for key in zf.files:
                    arr = np.array(zf[key], dtype=np.float32, copy=True)
                    loaded[key] = arr
                    approx += int(arr.nbytes) + 128
        except Exception as exc:
            logger.warning("Could not load vector archive %s: %s", resolved, exc)
            with self._lock:
                self.misses += 1
            return {}

        with self._lock:
            old = self._entries.pop(resolved, None)
            if old is not None:
                self._approx_bytes -= old[2]
            self._entries[resolved] = (sig, loaded, approx)
            self._approx_bytes += approx
            self.misses += 1
            while self._entries and (
                len(self._entries) > self.max_files or self._approx_bytes > self.max_bytes
            ):
                _, evicted = self._entries.popitem(last=False)
                self._approx_bytes -= evicted[2]
        return loaded

    def get_vector(self, archive_path: Path | str, key: str) -> np.ndarray | None:
        if not archive_path or not key:
            return None
        return self.get_archive(Path(archive_path)).get(key)

    def stats(self) -> dict:
        with self._lock:
            return {
                "entries": len(self._entries),
                "approx_bytes": self._approx_bytes,
                "max_files": self.max_files,
                "max_bytes": self.max_bytes,
                "hits": self.hits,
                "misses": self.misses,
            }

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._approx_bytes = 0


def parse_embedding_ref(ref: str) -> tuple[str, str]:
    if not ref or "#" not in ref:
        return "", ""
    rel, key = ref.split("#", 1)
    return rel.strip(), key.strip()


def resolve_archive_path(storage_root: Path, archive_rel_path: str, index_dir: Path | None = None) -> Path | None:
    if not archive_rel_path:
        return None
    candidates: list[Path] = []
    rel_path = Path(archive_rel_path)
    if rel_path.is_absolute():
        candidates.append(rel_path)
    candidates.append(Path(storage_root) / rel_path)
    if index_dir is not None:
        candidates.append(Path(index_dir) / Path(archive_rel_path).name)
    for cand in candidates:
        try:
            if cand.is_file():
                return cand.resolve()
        except OSError:
            continue
    return candidates[-1].resolve() if candidates else None


@dataclass
class ProfileVectors:
    profile_id: int
    video_id: str
    identity_key: str
    person_index: int
    identity_source: str
    face_vectors: list[np.ndarray] = field(default_factory=list)
    face_qualities: list[float] = field(default_factory=list)
    face_widths: list[float] = field(default_factory=list)
    body_vectors: list[np.ndarray] = field(default_factory=list)
    primary_face: np.ndarray | None = None
    primary_body: np.ndarray | None = None
    segment_vector_count: int = 0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "profile_id": int(self.profile_id),
            "video_id": self.video_id,
            "identity_key": self.identity_key,
            "person_index": int(self.person_index),
            "identity_source": self.identity_source,
            "face_vector_count": len(self.face_vectors),
            "body_vector_count": len(self.body_vectors),
            "segment_vector_count": int(self.segment_vector_count),
            "has_primary_face": self.primary_face is not None,
            "has_primary_body": self.primary_body is not None,
            "warnings": list(self.warnings),
        }


def load_profile_vectors(
    profile,
    *,
    storage_root: Path,
    index_dir: Path | None = None,
    cache: MultiArchiveVectorCache | None = None,
    max_prototypes: int = CROSS_VIDEO_MAX_FACE_PROTOTYPES,
    face_quality_min: float = CROSS_VIDEO_FACE_QUALITY_MIN,
    face_min_width_px: float = CROSS_VIDEO_FACE_MIN_WIDTH_PX,
) -> ProfileVectors:
    vec_cache = cache or MultiArchiveVectorCache()
    max_p = max(1, int(max_prototypes))
    p_id = int(getattr(profile, "id"))
    v_id = str(getattr(profile, "video_id"))
    idx_dir = Path(index_dir) if index_dir is not None else (Path(storage_root) / "faiss_indexes" / v_id)

    warnings: list[str] = []
    primary_face = None
    rel_f, key_f = parse_embedding_ref(str(getattr(profile, "face_embedding_ref", "") or ""))
    if rel_f and key_f:
        archive_path = resolve_archive_path(storage_root, rel_f, idx_dir)
        if archive_path is not None:
            primary_face = _valid_vec(vec_cache.get_vector(archive_path, key_f))
    if primary_face is None:
        warnings.append("primary_face_embedding_unavailable")

    primary_body = None
    rel_b, key_b = parse_embedding_ref(str(getattr(profile, "body_embedding_ref", "") or ""))
    if rel_b and key_b:
        archive_path = resolve_archive_path(storage_root, rel_b, idx_dir)
        if archive_path is not None:
            primary_body = _valid_vec(vec_cache.get_vector(archive_path, key_b))
    if primary_body is None:
        warnings.append("primary_body_embedding_unavailable")

    sidecar_path = idx_dir / SEGMENT_VECTOR_ARCHIVE_NAME
    sidecar = vec_cache.get_archive(sidecar_path) if sidecar_path.is_file() else {}
    if not sidecar:
        warnings.append("segment_vectors_missing_using_primary_only")

    face_candidates: list[tuple[float, float, np.ndarray]] = []
    best_q = float(getattr(profile, "best_face_quality_score", 0.0) or 0.0)
    if primary_face is not None and primary_face.size == FACE_EMBEDDING_DIM:
        face_candidates.append((best_q if best_q > 0 else 1.0, 0.0, primary_face))

    seg_face_keys = sorted(k for k in sidecar.keys() if k.startswith(LINK_KEY_PREFIX) and k.endswith("__face"))
    body_entries: list[tuple[float, np.ndarray]] = []
    segment_link_ids: set[str] = set()

    for fkey in seg_face_keys:
        link_tag = fkey[len(LINK_KEY_PREFIX):-len("__face")]
        segment_link_ids.add(link_tag)
        arr = _valid_vec(sidecar.get(fkey))
        if arr is None or arr.size != FACE_EMBEDDING_DIM:
            continue
        fq = _scalar_float(sidecar, f"{LINK_KEY_PREFIX}{link_tag}__fq", 0.0)
        fw = _scalar_float(sidecar, f"{LINK_KEY_PREFIX}{link_tag}__fw", 0.0)
        face_candidates.append((fq if fq > 0 else 1.0, fw, arr))

    for bkey in sorted(k for k in sidecar.keys() if k.startswith(LINK_KEY_PREFIX) and k.endswith("__body")):
        link_tag = bkey[len(LINK_KEY_PREFIX):-len("__body")]
        segment_link_ids.add(link_tag)
        arr = _valid_vec(sidecar.get(bkey))
        if arr is None:
            continue
        body_entries.append((_scalar_float(sidecar, f"{LINK_KEY_PREFIX}{link_tag}__fq", 0.0), arr))

    ordered_faces = sorted(face_candidates, key=lambda item: item[0], reverse=True)
    face_vectors: list[np.ndarray] = []
    face_qualities: list[float] = []
    face_widths: list[float] = []
    seen_face: set[bytes] = set()
    if primary_face is not None and primary_face.size == FACE_EMBEDDING_DIM:
        best_primary_q = best_q if best_q > 0 else 1.0
        if best_primary_q >= float(face_quality_min):
            face_vectors.append(primary_face)
            face_qualities.append(best_primary_q)
            face_widths.append(0.0)
            seen_face.add(primary_face.tobytes())
    for q, fw, vec in ordered_faces:
        if q < float(face_quality_min):
            continue
        if fw > 0.0 and fw < float(face_min_width_px):
            continue
        k = vec.tobytes()
        if k in seen_face:
            continue
        seen_face.add(k)
        face_vectors.append(vec)
        face_qualities.append(q)
        face_widths.append(fw)
        if len(face_vectors) >= max_p:
            break

    body_vectors: list[np.ndarray] = []
    seen_body: set[bytes] = set()
    if primary_body is not None:
        body_vectors.append(primary_body)
        seen_body.add(primary_body.tobytes())
    for _fq, vec in sorted(body_entries, key=lambda item: item[0], reverse=True):
        k = vec.tobytes()
        if k in seen_body:
            continue
        seen_body.add(k)
        body_vectors.append(vec)
        if len(body_vectors) >= max_p:
            break

    return ProfileVectors(
        profile_id=p_id,
        video_id=v_id,
        identity_key=str(getattr(profile, "identity_key", "") or ""),
        person_index=int(getattr(profile, "person_index", 0) or 0),
        identity_source=str(getattr(profile, "identity_source", "") or ""),
        face_vectors=face_vectors,
        face_qualities=face_qualities,
        face_widths=face_widths,
        body_vectors=body_vectors,
        primary_face=primary_face if primary_face is not None and primary_face.size == FACE_EMBEDDING_DIM else None,
        primary_body=primary_body,
        segment_vector_count=len(segment_link_ids),
        warnings=warnings,
    )


def write_segment_vector_archive(index_dir: Path, link_vectors: dict[int, dict]) -> Path | None:
    """Atomically persist per-appearance vectors keyed by IdentityTrackLink.id.

    link_vectors: {link_id: {"face": vec|None, "body": vec|None, "face_quality": float, "face_width_px": float}}
    """
    target_dir = Path(index_dir)
    final_path = target_dir / SEGMENT_VECTOR_ARCHIVE_NAME
    payload: dict[str, np.ndarray] = {}
    for link_id, item in (link_vectors or {}).items():
        if not link_id:
            continue
        tag = f"{LINK_KEY_PREFIX}{int(link_id)}"
        face = item.get("face") if isinstance(item, dict) else None
        body = item.get("body") if isinstance(item, dict) else None
        fq = float((item.get("face_quality") or 0.0) if isinstance(item, dict) else 0.0)
        fw = float((item.get("face_width_px") or 0.0) if isinstance(item, dict) else 0.0)
        has_any = False
        if face is not None:
            arr = np.asarray(face, dtype=np.float32).reshape(-1)
            if arr.size > 0 and np.all(np.isfinite(arr)):
                payload[f"{tag}__face"] = arr
                has_any = True
        if body is not None:
            arr_b = np.asarray(body, dtype=np.float32).reshape(-1)
            if arr_b.size > 0 and np.all(np.isfinite(arr_b)):
                payload[f"{tag}__body"] = arr_b
                has_any = True
        if has_any:
            payload[f"{tag}__fq"] = np.float32(fq)
            payload[f"{tag}__fw"] = np.float32(fw)

    if not payload:
        final_path.unlink(missing_ok=True)
        return None

    target_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = target_dir / f"{SEGMENT_VECTOR_ARCHIVE_NAME}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp_path, "wb") as fh:
            np.savez(fh, **payload)
        os.replace(tmp_path, final_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return final_path


def _file_sig(path: Path | None) -> list[int] | None:
    if path is None:
        return None
    try:
        st = Path(path).stat()
        return [int(st.st_mtime_ns), int(st.st_size)]
    except OSError:
        return None


def profile_fingerprint(profile, sidecar_path: Path | None = None) -> str:
    upd = getattr(profile, "updated_at", None)
    data = {
        "id": int(getattr(profile, "id")),
        "video_id": str(getattr(profile, "video_id")),
        "identity_key": str(getattr(profile, "identity_key", "") or ""),
        "person_index": int(getattr(profile, "person_index", 0) or 0),
        "identity_source": str(getattr(profile, "identity_source", "") or ""),
        "best_face_quality_score": float(getattr(profile, "best_face_quality_score", 0.0) or 0.0),
        "face_embedding_ref": str(getattr(profile, "face_embedding_ref", "") or ""),
        "body_embedding_ref": str(getattr(profile, "body_embedding_ref", "") or ""),
        "appearance_count": int(getattr(profile, "appearance_count", 0) or 0),
        "first_seen_sec": round(float(getattr(profile, "first_seen_sec", 0.0) or 0.0), 4),
        "last_seen_sec": round(float(getattr(profile, "last_seen_sec", 0.0) or 0.0), 4),
        "updated_at": upd.isoformat() if upd is not None else "",
        "sidecar_sig": _file_sig(sidecar_path),
    }
    raw = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:32]


def video_profile_signature(profiles: Sequence, index_dir: Path) -> str:
    sidecar_sig = _file_sig(Path(index_dir) / SEGMENT_VECTOR_ARCHIVE_NAME)
    archive_sig = _file_sig(Path(index_dir) / "identity_embeddings.npz")
    items = sorted(
        (
            int(p.id),
            str(getattr(p, "identity_key", "") or ""),
            str(getattr(p, "face_embedding_ref", "") or ""),
            str(getattr(p, "body_embedding_ref", "") or ""),
            (getattr(p, "updated_at", None).isoformat() if getattr(p, "updated_at", None) is not None else ""),
            float(getattr(p, "best_face_quality_score", 0.0) or 0.0),
        )
        for p in profiles
    )
    raw = json.dumps({"profiles": items, "sidecar": sidecar_sig, "archive": archive_sig}, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:32]
