from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sqlite3
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

import cross_video
import migrate_db
from cross_video_index import CrossVideoSearchIndex
from database import Base, IdentityProfile, IdentityTrackLink, VideoJob


def _wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    phat = successes / n
    denom = 1 + (z * z / n)
    center = (phat + (z * z) / (2 * n)) / denom
    margin = (z / denom) * math.sqrt((phat * (1 - phat) / n) + ((z * z) / (4 * n * n)))
    return (max(0.0, center - margin), min(1.0, center + margin))


def _copy_db(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(src)
    try:
        out = sqlite3.connect(dst)
        try:
            conn.backup(out)
            out.commit()
        finally:
            out.close()
    finally:
        conn.close()


def _rss_bytes() -> int | None:
    # Best-effort process working set / RSS.
    try:
        import psutil  # type: ignore

        return int(psutil.Process(os.getpid()).memory_info().rss)
    except Exception:
        pass
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return int(counters.WorkingSetSize)
    except Exception:
        pass
    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KB; macOS reports bytes.
        if rss < 10_000_000:
            return int(rss * 1024)
        return int(rss)
    except Exception:
        return None


def _profile_source(profile: IdentityProfile) -> str:
    return str(profile.identity_source or "body")


def _pair_key(a: int, b: int) -> str:
    lo, hi = sorted((int(a), int(b)))
    return f"{lo}:{hi}"


def cmd_status(args) -> int:
    db_path = Path(args.db)
    storage = Path(args.storage_root)
    indexes = storage / "faiss_indexes"
    idx = CrossVideoSearchIndex(storage / "cross_video_index", storage, indexes)
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False}, future=True)
    Session = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False, future=True)
    try:
        with Session() as db:
            videos = db.execute(select(VideoJob)).scalars().all()
            profiles = db.execute(select(IdentityProfile)).scalars().all()
            by_video: dict[str, int] = {}
            for p in profiles:
                by_video[p.video_id] = by_video.get(p.video_id, 0) + 1
            status = idx.status(db)
        print(json.dumps({
            "db": str(db_path),
            "video_count": len(videos),
            "identity_profile_count": len(profiles),
            "videos_with_profiles": len(by_video),
            "profiles_per_video": by_video,
            "index": status,
        }, indent=2))
        if not profiles:
            print("NOTE: no identity profiles found. Cross-video search has nothing to index yet; build identities per completed video first.")
        return 0
    finally:
        engine.dispose()


def _load_profiles_for_videos(db, video_ids: list[str]) -> list[IdentityProfile]:
    if not video_ids:
        return []
    return (
        db.execute(select(IdentityProfile).where(IdentityProfile.video_id.in_(video_ids)).order_by(IdentityProfile.video_id, IdentityProfile.person_index))
        .scalars()
        .all()
    )


def _build_index_on_temp_copy(args, video_ids: list[str] | None = None) -> dict:
    src_db = Path(args.db)
    storage = Path(args.storage_root)
    indexes = storage / "faiss_indexes"
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        work_db = td_path / "eval.sqlite"
        _copy_db(src_db, work_db)
        engine = create_engine(f"sqlite:///{work_db}", connect_args={"check_same_thread": False}, future=True)
        Session = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False, future=True)
        try:
            with Session() as db:
                migrate_db.ensure_cross_video_schema(sqlite3.connect(work_db)) if False else None
            # ensure schema on temp copy using same helper
            conn = sqlite3.connect(work_db)
            try:
                migrate_db.ensure_cross_video_schema(conn)
            finally:
                conn.close()
            with Session() as db:
                all_profile_vids = sorted({str(v) for v in db.execute(select(IdentityProfile.video_id).distinct()).scalars().all() if v})
                vids = sorted(set(video_ids or all_profile_vids))
                profiles = _load_profiles_for_videos(db, vids)
                if not profiles:
                    return {
                        "benchmark": "not_measured",
                        "reason": "no identity profiles available for selected videos",
                        "selected_video_ids": vids,
                        "profile_count": 0,
                    }
                idx_dir = td_path / "cross_video_index"
                idx = CrossVideoSearchIndex(idx_dir, storage, indexes)
                t0 = time.perf_counter()
                summary = idx.sync(db, video_ids=vids)
                cold_s = time.perf_counter() - t0
                t1 = time.perf_counter()
                summary2 = idx.sync(db, video_ids=vids)
                warm_s = time.perf_counter() - t1
                rss = _rss_bytes()
                # search benchmark: use first profile with embedding as query
                source = None
                for p in profiles:
                    if p.face_embedding_ref or p.body_embedding_ref:
                        source = p
                        break
                search_times = []
                candidate_counts = []
                if source is not None:
                    cfg = cross_video.CrossVideoConfig()
                    src_vec = cross_video.load_profile_vectors(source, storage_root=storage, index_dir=indexes / source.video_id, cache=idx.vector_cache, max_prototypes=cfg.max_prototypes)
                    qf = src_vec.primary_face or (src_vec.face_vectors[0] if src_vec.face_vectors else None)
                    qb = src_vec.primary_body or (src_vec.body_vectors[0] if src_vec.body_vectors else None)
                    allowed = [v for v in vids if v != source.video_id]
                    for _ in range(10):
                        t = time.perf_counter()
                        hits = idx.retrieve(qf, qb, top_k=50, allowed_video_ids=allowed)
                        search_times.append((time.perf_counter() - t) * 1000.0)
                        candidate_counts.append(len(hits))
                result = {
                    "benchmark": "measured",
                    "selected_video_ids": vids,
                    "profile_count": len(profiles),
                    "cold_sync_seconds": round(cold_s, 4),
                    "warm_sync_seconds": round(warm_s, 4),
                    "warm_sync_persisted": bool(summary2.get("persisted")),
                    "face_vectors": int(summary.get("face_vectors", 0)),
                    "body_vectors": int(summary.get("body_vectors", 0)),
                    "search_runs": len(search_times),
                    "search_ms_p50": round(statistics.median(search_times), 3) if search_times else None,
                    "search_ms_p95": round(sorted(search_times)[max(0, int(math.ceil(0.95 * len(search_times))) - 1)], 3) if search_times else None,
                    "search_candidate_count_mean": round(statistics.mean(candidate_counts), 3) if candidate_counts else None,
                    "rss_bytes_best_effort": rss,
                    "index_dir_bytes": sum(p.stat().st_size for p in idx_dir.rglob("*") if p.is_file()),
                    "note": "Benchmark uses temp DB copy; real DB/storage not modified. Cross-video candidate generation excludes ambiguous/below-threshold per decision policy.",
                }
                return result
        finally:
            engine.dispose()


def cmd_benchmark(args) -> int:
    video_ids = [v for v in (args.video_ids or []) if v]
    result = _build_index_on_temp_copy(args, video_ids=video_ids or None)
    print(json.dumps(result, indent=2))
    return 0


def cmd_calibrate(args) -> int:
    src_db = Path(args.db)
    storage = Path(args.storage_root)
    indexes = storage / "faiss_indexes"
    labels_path = Path(args.labels) if args.labels else None
    labels = None
    if labels_path and labels_path.is_file():
        labels = json.loads(labels_path.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        work_db = td_path / "eval.sqlite"
        _copy_db(src_db, work_db)
        engine = create_engine(f"sqlite:///{work_db}", connect_args={"check_same_thread": False}, future=True)
        Session = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False, future=True)
        try:
            conn = sqlite3.connect(work_db)
            try:
                migrate_db.ensure_cross_video_schema(conn)
            finally:
                conn.close()
            with Session() as db:
                profiles = db.execute(select(IdentityProfile).order_by(IdentityProfile.video_id, IdentityProfile.person_index)).scalars().all()
                if len(profiles) < 2:
                    print(json.dumps({
                        "calibration": "not_measured",
                        "reason": "fewer than 2 identity profiles available",
                        "profile_count": len(profiles),
                        "labels_loaded": bool(labels),
                    }, indent=2))
                    return 0

                # Use profiles from distinct videos only for cross-video scoring distribution.
                by_video: dict[str, list[IdentityProfile]] = {}
                for p in profiles:
                    by_video.setdefault(p.video_id, []).append(p)
                vids = list(by_video.keys())
                if len(vids) < 2:
                    print(json.dumps({
                        "calibration": "not_measured",
                        "reason": "need profiles in at least 2 videos for cross-video calibration",
                        "videos_with_profiles": vids,
                        "profile_count": len(profiles),
                    }, indent=2))
                    return 0

                cfg = cross_video.CrossVideoConfig()
                idx = CrossVideoSearchIndex(td_path / "cv_index", storage, indexes)
                idx.sync(db, video_ids=vids)
                cache = idx.vector_cache
                pairs = []
                # sample up to N pairs across video boundaries
                max_pairs = int(args.max_pairs)
                for i, va in enumerate(vids):
                    for vb in vids[i + 1:]:
                        for pa in by_video[va][:20]:
                            pva = cross_video.load_profile_vectors(pa, storage_root=storage, index_dir=indexes / va, cache=cache, max_prototypes=cfg.max_prototypes)
                            for pb in by_video[vb][:20]:
                                pvb = cross_video.load_profile_vectors(pb, storage_root=storage, index_dir=indexes / vb, cache=cache, max_prototypes=cfg.max_prototypes)
                                d = cross_video.decide_cross_video_match(
                                    pva.face_vectors, pvb.face_vectors, pva.body_vectors, pvb.body_vectors,
                                    source_face_qualities=pva.face_qualities, target_face_qualities=pvb.face_qualities,
                                    source_face_widths=pva.face_widths, target_face_widths=pvb.face_widths,
                                    cfg=cfg,
                                )
                                pairs.append({
                                    "a": pa.id, "b": pb.id,
                                    "a_video": va, "b_video": vb,
                                    "a_source": pa.identity_source, "b_source": pb.identity_source,
                                    "face_similarity": d.face_similarity,
                                    "body_similarity": d.body_similarity,
                                    "matched": d.matched,
                                    "ambiguous": d.ambiguous,
                                    "rejected": d.rejected,
                                    "reason": d.reason,
                                    "method": d.method,
                                })
                                if len(pairs) >= max_pairs:
                                    break
                            if len(pairs) >= max_pairs:
                                break
                        if len(pairs) >= max_pairs:
                            break
                    if len(pairs) >= max_pairs:
                        break

                def _dist(vals):
                    vals = [float(v) for v in vals if v is not None]
                    if not vals:
                        return None
                    arr = np.array(vals, dtype=np.float32)
                    return {
                        "count": int(arr.size),
                        "min": round(float(arr.min()), 4),
                        "p10": round(float(np.quantile(arr, 0.10)), 4),
                        "p50": round(float(np.quantile(arr, 0.50)), 4),
                        "p90": round(float(np.quantile(arr, 0.90)), 4),
                        "max": round(float(arr.max()), 4),
                        "mean": round(float(arr.mean()), 4),
                    }

                report = {
                    "calibration": "distribution_measured_without_ground_truth_labels" if not labels else "measured_with_labels",
                    "profile_count": len(profiles),
                    "videos_with_profiles": vids,
                    "pair_count": len(pairs),
                    "face_similarity_distribution": _dist([p["face_similarity"] for p in pairs]),
                    "body_similarity_distribution": _dist([p["body_similarity"] for p in pairs]),
                    "decision_counts": {
                        "matched": sum(1 for p in pairs if p["matched"]),
                        "ambiguous": sum(1 for p in pairs if p["ambiguous"]),
                        "rejected": sum(1 for p in pairs if p["rejected"] and not p["matched"]),
                    },
                    "labels_loaded": bool(labels),
                }

                if labels:
                    # labels format: {"positives": [[idA,idB],...], "negatives": [[idA,idB],...]}
                    pos = {_pair_key(a, b) for a, b in labels.get("positives", [])}
                    neg = {_pair_key(a, b) for a, b in labels.get("negatives", [])}
                    labeled = [p for p in pairs if _pair_key(p["a"], p["b"]) in pos or _pair_key(p["a"], p["b"]) in neg]
                    tp = fp = tn = fn = 0
                    for p in labeled:
                        k = _pair_key(p["a"], p["b"])
                        is_pos = k in pos
                        pred = bool(p["matched"])
                        if is_pos and pred:
                            tp += 1
                        elif is_pos and not pred:
                            fn += 1
                        elif (not is_pos) and pred:
                            fp += 1
                        else:
                            tn += 1
                    n_pos = tp + fn
                    n_neg = tn + fp
                    precision = tp / (tp + fp) if (tp + fp) else None
                    recall = tp / (tp + fn) if (tp + fn) else None
                    fpr = fp / (fp + tn) if (fp + tn) else None
                    fnr = fn / (fn + tp) if (fn + tp) else None
                    report["metrics"] = {
                        "labeled_pairs": len(labeled),
                        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
                        "precision": round(precision, 4) if precision is not None else None,
                        "recall": round(recall, 4) if recall is not None else None,
                        "fpr": round(fpr, 4) if fpr is not None else None,
                        "fnr": round(fnr, 4) if fnr is not None else None,
                        "precision_ci95": [round(x, 4) for x in _wilson(tp, tp + fp)] if (tp + fp) else None,
                        "recall_ci95": [round(x, 4) for x in _wilson(tp, tp + fn)] if (tp + fn) else None,
                        "n_pos": n_pos,
                        "n_neg": n_neg,
                    }
                else:
                    report["metrics"] = "not measured — labels unavailable"
                    report["note"] = (
                        "No ground-truth cross-video labels were provided. "
                        "Reported values are score distributions only, not precision/recall/FPR/FNR. "
                        "Do not treat same-footage clips as cross-camera accuracy evidence."
                    )

                print(json.dumps(report, indent=2))
                return 0
        finally:
            engine.dispose()


def main() -> int:
    parser = argparse.ArgumentParser(description="Cross-video search evaluation/calibration (read-only source DB; uses temp DB copy)")
    parser.add_argument("--db", default=str(Path(__file__).resolve().parent.parent / "storage" / "db.sqlite"))
    parser.add_argument("--storage-root", default=str(Path(__file__).resolve().parent.parent / "storage"))
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_status = sub.add_parser("status")
    p_status.set_defaults(func=cmd_status)

    p_bench = sub.add_parser("benchmark")
    p_bench.add_argument("--video-ids", nargs="*")
    p_bench.set_defaults(func=cmd_benchmark)

    p_cal = sub.add_parser("calibrate")
    p_cal.add_argument("--labels", default="")
    p_cal.add_argument("--max-pairs", type=int, default=2000)
    p_cal.add_argument("--video-ids", nargs="*")
    p_cal.set_defaults(func=cmd_calibrate)

    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
