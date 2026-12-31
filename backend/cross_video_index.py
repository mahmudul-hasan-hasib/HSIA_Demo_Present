from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import faiss
from sqlalchemy import select
import numpy as np

import cross_video
from cross_video import CrossVideoConfig, MultiArchiveVectorCache
from database import IdentityProfile

logger = logging.getLogger(__name__)

INDEX_MANIFEST_VERSION = 1
DEFAULT_BODY_DIM = 512

_LOCKS_GUARD = threading.Lock()
_DIR_LOCKS: dict[str, threading.RLock] = {}
_DIR_REBUILD_LOCKS: dict[str, threading.Lock] = {}


class CrossVideoIndexBusyError(RuntimeError):
    pass


def _locks_for_dir(path: Path) -> tuple[threading.RLock, threading.Lock]:
    key = str(Path(path).resolve())
    with _LOCKS_GUARD:
        if key not in _DIR_LOCKS:
            _DIR_LOCKS[key] = threading.RLock()
            _DIR_REBUILD_LOCKS[key] = threading.Lock()
        return _DIR_LOCKS[key], _DIR_REBUILD_LOCKS[key]


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _atomic_npz(path: Path, payload: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp, "wb") as fh:
            np.savez(fh, **payload)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _atomic_faiss(path: Path, index) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        faiss.write_index(index, str(tmp))
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _empty_manifest() -> dict:
    return {
        "version": INDEX_MANIFEST_VERSION,
        "generation_id": uuid.uuid4().hex,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "videos": {},
        "face_count": 0,
        "body_count": 0,
        "face_dim": int(cross_video.FACE_EMBEDDING_DIM),
        "body_dim": DEFAULT_BODY_DIM,
    }


class CrossVideoSearchIndex:
    """FAISS IndexFlatIP primary-vector index over per-video IdentityProfile vectors.

    Only primary face (SFace 128-D) and primary body (OSNet) vectors are indexed in
    face.index / body.index; multi-prototype re-ranking happens over ProfileVectors
    bundles in memory. Unchanged videos are skipped during sync via DB + file-stat
    signatures without opening their NPZ archives.
    """

    def __init__(
        self,
        index_dir: Path,
        storage_root: Path,
        indexes_dir: Path,
        lru_max_files: int = 16,
        lru_max_bytes: int = 256 * 1024 * 1024,
    ) -> None:
        self.index_dir = Path(index_dir)
        self.storage_root = Path(storage_root)
        self.indexes_dir = Path(indexes_dir)
        self.manifest_path = self.index_dir / "manifest.json"
        self.vectors_path = self.index_dir / "vectors.npz"
        self.face_index_path = self.index_dir / "face.index"
        self.body_index_path = self.index_dir / "body.index"

        self._lock, self._rebuild_lock = _locks_for_dir(self.index_dir)
        self.vector_cache = MultiArchiveVectorCache(max_files=lru_max_files, max_bytes=lru_max_bytes)
        self.manifest = _empty_manifest()
        self.body_dim = DEFAULT_BODY_DIM
        self.face_vectors = np.zeros((0, int(cross_video.FACE_EMBEDDING_DIM)), dtype=np.float32)
        self.face_profile_ids = np.zeros((0,), dtype=np.int64)
        self.face_video_ids = np.zeros((0,), dtype="<U64")
        self.body_vectors = np.zeros((0, DEFAULT_BODY_DIM), dtype=np.float32)
        self.body_profile_ids = np.zeros((0,), dtype=np.int64)
        self.body_video_ids = np.zeros((0,), dtype="<U64")
        self.face_index = faiss.IndexFlatIP(int(cross_video.FACE_EMBEDDING_DIM))
        self.body_index = faiss.IndexFlatIP(DEFAULT_BODY_DIM)
        self._loaded = False
        self.last_sync_summary: dict = {}

    def _ensure_loaded(self) -> None:
        with self._lock:
            if self._loaded:
                return
            self._loaded = True
            try:
                if not self.manifest_path.is_file() or not self.vectors_path.is_file():
                    return
                manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                if not isinstance(manifest, dict) or not isinstance(manifest.get("videos"), dict):
                    return
                with np.load(self.vectors_path, allow_pickle=False) as zf:
                    face_vecs = np.array(zf["face_vectors"], dtype=np.float32, copy=True)
                    face_pids = np.array(zf["face_profile_ids"], dtype=np.int64, copy=True)
                    face_vids = np.array(zf["face_video_ids"], dtype="<U64", copy=True)
                    body_vecs = np.array(zf["body_vectors"], dtype=np.float32, copy=True)
                    body_pids = np.array(zf["body_profile_ids"], dtype=np.int64, copy=True)
                    body_vids = np.array(zf["body_video_ids"], dtype="<U64", copy=True)

                n_face = int(manifest.get("face_count", -1))
                n_body = int(manifest.get("body_count", -1))
                if not (
                    face_vecs.ndim == 2 and face_vecs.shape[1] == int(cross_video.FACE_EMBEDDING_DIM)
                    and face_vecs.shape[0] == n_face and face_pids.shape[0] == n_face and face_vids.shape[0] == n_face
                    and body_vecs.ndim == 2 and body_vecs.shape[0] == n_body
                    and body_pids.shape[0] == n_body and body_vids.shape[0] == n_body
                ):
                    logger.warning("Cross-video vectors.npz shape mismatch; will rebuild on sync")
                    return

                self.manifest = manifest
                self.body_dim = int(manifest.get("body_dim") or (body_vecs.shape[1] if body_vecs.size else DEFAULT_BODY_DIM))
                self.face_vectors = face_vecs
                self.face_profile_ids = face_pids
                self.face_video_ids = face_vids
                self.body_vectors = body_vecs
                self.body_profile_ids = body_pids
                self.body_video_ids = body_vids
                self._rebuild_or_load_faiss()
            except Exception as exc:
                logger.warning("Could not load cross-video index from disk (%s); will rebuild on sync", exc)
                self.manifest = _empty_manifest()

    def _rebuild_or_load_faiss(self) -> None:
        fdim = int(cross_video.FACE_EMBEDDING_DIM)
        fidx = None
        try:
            if self.face_index_path.is_file():
                cand = faiss.read_index(str(self.face_index_path))
                if cand.d == fdim and cand.ntotal == self.face_vectors.shape[0]:
                    fidx = cand
        except Exception as exc:
            logger.warning("Could not read face.index (%s); rebuilding from vectors.npz", exc)
        if fidx is None:
            fidx = faiss.IndexFlatIP(fdim)
            if self.face_vectors.shape[0] > 0:
                fidx.add(np.ascontiguousarray(self.face_vectors, dtype=np.float32))
        self.face_index = fidx

        bdim = int(self.body_dim)
        bidx = None
        try:
            if self.body_index_path.is_file():
                cand = faiss.read_index(str(self.body_index_path))
                if cand.d == bdim and cand.ntotal == self.body_vectors.shape[0]:
                    bidx = cand
        except Exception as exc:
            logger.warning("Could not read body.index (%s); rebuilding from vectors.npz", exc)
        if bidx is None:
            bidx = faiss.IndexFlatIP(bdim)
            if self.body_vectors.shape[0] > 0:
                bidx.add(np.ascontiguousarray(self.body_vectors, dtype=np.float32))
        self.body_index = bidx

    def _persist_locked(self) -> None:
        self.manifest["face_count"] = int(self.face_vectors.shape[0])
        self.manifest["body_count"] = int(self.body_vectors.shape[0])
        self.manifest["face_dim"] = int(cross_video.FACE_EMBEDDING_DIM)
        self.manifest["body_dim"] = int(self.body_dim)
        self.manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
        self.index_dir.mkdir(parents=True, exist_ok=True)
        _atomic_npz(
            self.vectors_path,
            {
                "face_vectors": self.face_vectors.astype(np.float32),
                "face_profile_ids": self.face_profile_ids.astype(np.int64),
                "face_video_ids": self.face_video_ids.astype("<U64"),
                "body_vectors": self.body_vectors.astype(np.float32),
                "body_profile_ids": self.body_profile_ids.astype(np.int64),
                "body_video_ids": self.body_video_ids.astype("<U64"),
            },
        )
        _atomic_faiss(self.face_index_path, self.face_index)
        _atomic_faiss(self.body_index_path, self.body_index)
        _atomic_json(self.manifest_path, self.manifest)

    def sync(
        self,
        db,
        video_ids: Iterable[str] | None = None,
        force: bool = False,
        cfg: CrossVideoConfig | None = None,
    ) -> dict:
        c = cfg or CrossVideoConfig()
        with self._lock:
            self._ensure_loaded()
            all_db_vids = sorted(
                {
                    str(v)
                    for v in db.execute(select(IdentityProfile.video_id).distinct()).scalars().all()
                    if v
                }
            )

            if video_ids is None:
                to_check = sorted(set(all_db_vids) | set(self.manifest["videos"].keys()))
            else:
                to_check = sorted({str(v) for v in video_ids if v})

            rows_by_vid: dict[str, list[IdentityProfile]] = {v: [] for v in to_check}
            if to_check:
                profiles = (
                    db.query(IdentityProfile)
                    .filter(IdentityProfile.video_id.in_(to_check))
                    .all()
                )
                for p in profiles:
                    rows_by_vid.setdefault(str(p.video_id), []).append(p)

            dirty: list[tuple[str, list, str]] = []
            removed: list[str] = []
            unchanged: list[str] = []
            new_sigs: dict[str, str] = {}
            for vid in to_check:
                rows = rows_by_vid.get(vid, [])
                if not rows:
                    if vid in self.manifest["videos"]:
                        removed.append(vid)
                    continue
                sig = cross_video.video_profile_signature(rows, self.indexes_dir / vid)
                new_sigs[vid] = sig
                prev = self.manifest["videos"].get(vid)
                if force or prev is None or prev.get("signature") != sig:
                    dirty.append((vid, rows, sig))
                else:
                    unchanged.append(vid)

            needs_file_persist = (
                bool(dirty)
                or bool(removed)
                or not self.manifest_path.is_file()
                or not self.vectors_path.is_file()
                or self.face_index.ntotal != self.face_vectors.shape[0]
                or self.body_index.ntotal != self.body_vectors.shape[0]
            )

            if needs_file_persist:
                changed_set = {v for v, _r, _s in dirty} | set(removed)
                face_keep = np.array(
                    [vid not in changed_set for vid in self.face_video_ids.tolist()], dtype=bool
                )
                body_keep = np.array(
                    [vid not in changed_set for vid in self.body_video_ids.tolist()], dtype=bool
                )

                f_vecs_parts = [self.face_vectors[face_keep]] if face_keep.any() else []
                f_pids_parts = [self.face_profile_ids[face_keep]] if face_keep.any() else []
                f_vids_parts = [self.face_video_ids[face_keep]] if face_keep.any() else []

                b_vecs_parts = [self.body_vectors[body_keep]] if body_keep.any() else []
                b_pids_parts = [self.body_profile_ids[body_keep]] if body_keep.any() else []
                b_vids_parts = [self.body_video_ids[body_keep]] if body_keep.any() else []

                expected_b_dim: int | None = int(b_vecs_parts[0].shape[1]) if b_vecs_parts else None
                for vid, rows, sig in dirty:
                    f_list: list[np.ndarray] = []
                    f_pids: list[int] = []
                    b_list: list[np.ndarray] = []
                    b_pids: list[int] = []
                    for p in rows:
                        pv = cross_video.load_profile_vectors(
                            p,
                            storage_root=self.storage_root,
                            index_dir=self.indexes_dir / vid,
                            cache=self.vector_cache,
                            max_prototypes=c.max_prototypes,
                        )
                        if pv.primary_face is not None and pv.primary_face.size == int(cross_video.FACE_EMBEDDING_DIM):
                            f_list.append(pv.primary_face)
                            f_pids.append(int(p.id))
                        if pv.primary_body is not None and (
                            expected_b_dim is None or pv.primary_body.size == expected_b_dim
                        ):
                            if expected_b_dim is None:
                                expected_b_dim = int(pv.primary_body.size)
                            b_list.append(pv.primary_body)
                            b_pids.append(int(p.id))

                    if f_list:
                        f_vecs_parts.append(np.stack(f_list).astype(np.float32))
                        f_pids_parts.append(np.asarray(f_pids, dtype=np.int64))
                        f_vids_parts.append(np.full(len(f_list), vid, dtype="<U64"))
                    if b_list:
                        stacked_b = np.stack(b_list).astype(np.float32)
                        b_vecs_parts.append(stacked_b)
                        b_pids_parts.append(np.asarray(b_pids, dtype=np.int64))
                        b_vids_parts.append(np.full(len(b_list), vid, dtype="<U64"))

                    self.manifest["videos"][vid] = {
                        "signature": sig,
                        "profile_count": len(rows),
                        "profile_ids": sorted(int(p.id) for p in rows),
                        "face_primary_count": len(f_list),
                        "body_primary_count": len(b_list),
                    }

                for vid in removed:
                    self.manifest["videos"].pop(vid, None)

                self.body_dim = int(expected_b_dim or DEFAULT_BODY_DIM)
                self.face_vectors = (
                    np.concatenate(f_vecs_parts, axis=0).astype(np.float32)
                    if f_vecs_parts
                    else np.zeros((0, int(cross_video.FACE_EMBEDDING_DIM)), dtype=np.float32)
                )
                self.face_profile_ids = (
                    np.concatenate(f_pids_parts).astype(np.int64)
                    if f_pids_parts
                    else np.zeros((0,), dtype=np.int64)
                )
                self.face_video_ids = (
                    np.concatenate(f_vids_parts).astype("<U64")
                    if f_vids_parts
                    else np.zeros((0,), dtype="<U64")
                )
                self.body_vectors = (
                    np.concatenate(b_vecs_parts, axis=0).astype(np.float32)
                    if b_vecs_parts
                    else np.zeros((0, self.body_dim), dtype=np.float32)
                )
                self.body_profile_ids = (
                    np.concatenate(b_pids_parts).astype(np.int64)
                    if b_pids_parts
                    else np.zeros((0,), dtype=np.int64)
                )
                self.body_video_ids = (
                    np.concatenate(b_vids_parts).astype("<U64")
                    if b_vids_parts
                    else np.zeros((0,), dtype="<U64")
                )

                self.face_index = faiss.IndexFlatIP(int(cross_video.FACE_EMBEDDING_DIM))
                if self.face_vectors.shape[0] > 0:
                    self.face_index.add(np.ascontiguousarray(self.face_vectors, dtype=np.float32))
                self.body_index = faiss.IndexFlatIP(self.body_dim)
                if self.body_vectors.shape[0] > 0:
                    self.body_index.add(np.ascontiguousarray(self.body_vectors, dtype=np.float32))

                self.manifest["generation_id"] = uuid.uuid4().hex
                self._persist_locked()

            summary = {
                "generation_id": self.manifest.get("generation_id", ""),
                "changed_videos": sorted([v for v, _r, _s in dirty] + removed),
                "dirty_videos": sorted(v for v, _r, _s in dirty),
                "removed_videos": sorted(removed),
                "unchanged_videos": sorted(unchanged),
                "indexed_video_count": len(self.manifest["videos"]),
                "face_vectors": int(self.face_vectors.shape[0]),
                "body_vectors": int(self.body_vectors.shape[0]),
                "persisted": bool(needs_file_persist),
            }
            self.last_sync_summary = summary
            return summary

    def rebuild(self, db, cfg: CrossVideoConfig | None = None) -> dict:
        if not self._rebuild_lock.acquire(blocking=False):
            raise CrossVideoIndexBusyError("Cross-video index rebuild is already in progress")
        try:
            return self.sync(db, video_ids=None, force=True, cfg=cfg)
        finally:
            self._rebuild_lock.release()

    def dirty_video_ids(self, db) -> list[str]:
        with self._lock:
            self._ensure_loaded()
            rows = db.query(IdentityProfile).all()
            grouped: dict[str, list] = {}
            for p in rows:
                grouped.setdefault(str(p.video_id), []).append(p)
            out: set[str] = set(self.manifest["videos"].keys()) - set(grouped.keys())
            for vid, items in grouped.items():
                sig = cross_video.video_profile_signature(items, self.indexes_dir / vid)
                prev = self.manifest["videos"].get(vid)
                if prev is None or prev.get("signature") != sig:
                    out.add(vid)
            return sorted(out)

    def status(self, db=None) -> dict:
        with self._lock:
            self._ensure_loaded()
            dirty = self.dirty_video_ids(db) if db is not None else []
            return {
                "index_dir_name": self.index_dir.name,
                "generation_id": self.manifest.get("generation_id", ""),
                "updated_at": self.manifest.get("updated_at"),
                "indexed_video_count": len(self.manifest.get("videos", {})),
                "indexed_profile_count": sum(
                    int(v.get("profile_count", 0)) for v in self.manifest.get("videos", {}).values()
                ),
                "face_vectors": int(self.face_vectors.shape[0]),
                "body_vectors": int(self.body_vectors.shape[0]),
                "face_index_ntotal": int(self.face_index.ntotal),
                "body_index_ntotal": int(self.body_index.ntotal),
                "dirty_video_count": len(dirty),
                "dirty_video_ids": dirty,
                "is_synced": len(dirty) == 0,
                "rebuild_in_progress": self._rebuild_lock.locked(),
                "per_video": {
                    vid: {
                        "profile_count": int(info.get("profile_count", 0)),
                        "face_primary_count": int(info.get("face_primary_count", 0)),
                        "body_primary_count": int(info.get("body_primary_count", 0)),
                    }
                    for vid, info in sorted(self.manifest.get("videos", {}).items())
                },
                "lru_cache": self.vector_cache.stats(),
            }

    def retrieve(
        self,
        query_face: np.ndarray | None,
        query_body: np.ndarray | None,
        top_k: int,
        allowed_video_ids: Iterable[str] | None = None,
    ) -> list[dict]:
        with self._lock:
            self._ensure_loaded()
            k_pre = max(int(top_k) * 4, 100)
            face_hits: dict[int, tuple[float, int]] = {}
            body_hits: dict[int, tuple[float, int]] = {}

            allowed_set = set(str(v) for v in allowed_video_ids) if allowed_video_ids is not None else None

            qf = cross_video._valid_vec(query_face)
            if qf is not None and qf.size == int(cross_video.FACE_EMBEDDING_DIM) and self.face_vectors.shape[0] > 0:
                pairs: list[tuple[float, int]] = []
                if allowed_set is None:
                    kq = min(k_pre, int(self.face_index.ntotal))
                    scores, idxs = self.face_index.search(qf.reshape(1, -1).astype(np.float32), kq)
                    for s, i in zip(scores[0].tolist(), idxs[0].tolist()):
                        if int(i) < 0 or int(i) >= self.face_profile_ids.shape[0]:
                            continue
                        pairs.append((float(s), int(i)))
                else:
                    mask = np.isin(self.face_video_ids, list(allowed_set))
                    cand = np.nonzero(mask)[0]
                    if cand.size:
                        sims = self.face_vectors[cand] @ qf
                        order = np.argsort(-sims, kind="stable")[:k_pre]
                        for j in order.tolist():
                            idx = int(cand[j])
                            pairs.append((float(sims[j]), idx))
                for rank, (s, idx) in enumerate(pairs, start=1):
                    pid = int(self.face_profile_ids[idx])
                    if pid not in face_hits or rank < face_hits[pid][1]:
                        face_hits[pid] = (float(s), rank)

            qb = cross_video._valid_vec(query_body)
            if qb is not None and qb.size == self.body_dim and self.body_vectors.shape[0] > 0:
                bpairs: list[tuple[float, int]] = []
                if allowed_set is None:
                    kb = min(k_pre, int(self.body_index.ntotal))
                    scores, idxs = self.body_index.search(qb.reshape(1, -1).astype(np.float32), kb)
                    for s, i in zip(scores[0].tolist(), idxs[0].tolist()):
                        if int(i) < 0 or int(i) >= self.body_profile_ids.shape[0]:
                            continue
                        bpairs.append((float(s), int(i)))
                else:
                    mask = np.isin(self.body_video_ids, list(allowed_set))
                    cand = np.nonzero(mask)[0]
                    if cand.size:
                        sims = self.body_vectors[cand] @ qb
                        order = np.argsort(-sims, kind="stable")[:k_pre]
                        for j in order.tolist():
                            idx = int(cand[j])
                            bpairs.append((float(sims[j]), idx))
                for rank, (s, idx) in enumerate(bpairs, start=1):
                    pid = int(self.body_profile_ids[idx])
                    if pid not in body_hits or rank < body_hits[pid][1]:
                        body_hits[pid] = (float(s), rank)

            out: list[dict] = []
            for pid in set(face_hits) | set(body_hits):
                sources: list[str] = []
                if pid in face_hits:
                    sources.append("face")
                if pid in body_hits:
                    sources.append("body")
                f_sim, f_rank = face_hits.get(pid, (None, None))
                b_sim, b_rank = body_hits.get(pid, (None, None))
                rscore = max(x for x in (f_sim, b_sim) if x is not None)
                out.append(
                    {
                        "profile_id": int(pid),
                        "retrieval_sources": ",".join(sources),
                        "face_retrieval_rank": f_rank,
                        "face_retrieval_similarity": round(float(f_sim), 4) if f_sim is not None else None,
                        "body_retrieval_rank": b_rank,
                        "body_retrieval_similarity": round(float(b_sim), 4) if b_sim is not None else None,
                        "retrieval_score": float(rscore),
                    }
                )
            out.sort(key=lambda item: (-item["retrieval_score"], item["profile_id"]))
            return out
