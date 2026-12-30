from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import threading
import uuid
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import select

from config import (
    ALLOWED_IMAGE_EXTENSIONS,
    CROP_SIZE,
    CROPS_DIR,
    DEFAULT_CONF,
    DEFAULT_MODEL,
    DEFAULT_REID_THRESHOLD,
    FACE_CROP_PADDING,
    FACE_CROP_SIZE,
    FRAME_MATCH_WINDOW,
    INDEXES_DIR,
    MODEL_CHOICES,
    STORAGE_DIR,
    TRACK_SAMPLE_HZ,
    UPLOADS_DIR,
)
from database import GlobalPerson, IdentityProfile, IdentityTrackLink, SessionLocal, VideoJob, VisitSegment, init_db
from identity import (
    EMBEDDING_ARCHIVE_NAME,
    FACE_MODEL_NAME,
    IdentityProfileManager,
    save_embedding_archive,
)
from pipeline import (
    EmbeddingExtractor,
    VisitSegment as PipelineVisitSegment,
    FaceCaptureRuntime,
    VectorIndex,
    run_pipeline,
)
from tracking import BestShotSelector
from video_formats import VideoConversionError, transcode_to_browser_mp4

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("vigilai")

LIVE_FRAME_BOXES: dict[str, dict[int, list[dict]]] = {}
LIVE_LOCK = threading.RLock()
JOB_LOCKS: dict[str, threading.Lock] = {}
JOB_LOCKS_GUARD = threading.Lock()
INFERENCE_LOCK = threading.Lock()
PREVIEW_LOCK = threading.Lock()
ACTIVE_JOBS: set[str] = set()


def job_lock(video_id: str) -> threading.Lock:
    with JOB_LOCKS_GUARD:
        return JOB_LOCKS.setdefault(video_id, threading.Lock())


def try_acquire_job(video_id: str) -> bool:
    with JOB_LOCKS_GUARD:
        if video_id in ACTIVE_JOBS:
            return False
        ACTIVE_JOBS.add(video_id)
        return True


def release_job(video_id: str) -> None:
    with JOB_LOCKS_GUARD:
        ACTIVE_JOBS.discard(video_id)

for _directory in (UPLOADS_DIR, CROPS_DIR, INDEXES_DIR, STORAGE_DIR):
    _directory.mkdir(parents=True, exist_ok=True)

init_db()
app = FastAPI(title="Regnox CCTV Human Analytics API", version="1.0.0")


@app.exception_handler(HTTPException)
async def http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
    detail = exc.detail if isinstance(exc.detail, str) else json.dumps(exc.detail)
    return JSONResponse(status_code=exc.status_code, content={"detail": detail, "status_code": exc.status_code})


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={"detail": "Invalid request", "errors": exc.errors(), "status_code": 422},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled API error")
    return JSONResponse(
        status_code=500,
        content={"detail": f"{type(exc).__name__}: {exc}", "status_code": 500},
    )


@app.on_event("startup")
def recover_interrupted_jobs() -> None:
    with SessionLocal() as db:
        stale = db.execute(select(VideoJob).where(VideoJob.status.in_(["queued", "processing"]))).scalars().all()
        for job in stale:
            job.status = "failed"
            job.stage = "Processing interrupted"
            job.error_message = "Processing was interrupted by a server restart. Please reprocess the video."
        if stale:
            db.commit()
        # Ensure no stale in-memory locks survive restart state.
        with JOB_LOCKS_GUARD:
            ACTIVE_JOBS.clear()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/media", StaticFiles(directory=str(STORAGE_DIR)), name="media")


class VisitOut(BaseModel):
    visit_id: int
    visit_number: int
    raw_track_id: int
    entry_sec: float
    exit_sec: float
    duration_sec: float
    entry_frame: int
    exit_frame: int
    best_crop_url: str
    bbox_timeline: list[dict] = []


class PersonOut(BaseModel):
    id: int
    display_number: int = 0
    person_index: int = 0
    label: str
    crop_url: str
    description: str
    total_visits: int
    total_dwell_sec: float
    first_seen_sec: float
    last_seen_sec: float
    longest_stay_sec: float
    morning: bool
    mean_similarity: float
    visits: list[VisitOut] = []


class IdentityAppearanceOut(BaseModel):
    appearance_id: int = 0
    visit_segment_id: int | None = None
    raw_track_id: int = 0
    entry_sec: float = 0.0
    exit_sec: float = 0.0
    duration_sec: float = 0.0
    best_crop_url: str = ""
    face_crop_url: str = ""
    match_method: str = "new_profile"
    match_confidence: float = 0.0
    face_similarity: float | None = None
    body_similarity: float | None = None


class IdentityProfileOut(BaseModel):
    id: int
    video_id: str
    identity_key: str
    person_index: int
    label: str
    identity_source: str
    best_face_crop_url: str = ""
    best_body_crop_url: str = ""
    best_face_quality_score: float = 0.0
    has_face_embedding: bool = False
    has_body_embedding: bool = False
    embedding_model: str = ""
    identity_confidence: float = 0.0
    first_seen_sec: float = 0.0
    last_seen_sec: float = 0.0
    total_dwell_sec: float = 0.0
    total_span_sec: float = 0.0
    longest_stay_sec: float = 0.0
    appearance_count: int = 0
    track_ids: list[int] = []
    match_methods: list[str] = []


class IdentityDetailOut(IdentityProfileOut):
    appearances: list[IdentityAppearanceOut] = []


class JobSummary(BaseModel):
    id: str
    filename: str
    original_name: str
    video_url: str
    status: str
    stage: str
    progress_pct: float
    detected_count: int
    visit_count: int
    model_name: str
    conf_threshold: float
    reid_threshold: float
    fps: float
    frame_count: int
    width: int
    height: int
    duration_sec: float
    device: str
    reid_backend: str
    error_message: str | None = None


class KpisOut(BaseModel):
    total_unique_people: int
    total_appearances: int
    average_dwell_sec: float
    longest_stay_sec: float
    longest_stay_person_id: int | None = None


class StatusOut(JobSummary):
    active_video_id: str
    kpis: KpisOut


class BoxOut(BaseModel):
    global_id: int
    display_label: str
    track_id: int
    visit_number: int
    timestamp: float = 0.0
    dwell_sec: float
    confidence: float
    bbox: list[float]
    norm_bbox: list[float]
    global_person_id: int = 0
    visit_id: int = 0
    raw_track_id: int = 0
    bbox_norm: list[float] = []
    current_dwell_sec: float = 0.0
    conf: float = 0.0
    crop_url: str = ""


class BoxesOut(BaseModel):
    frame_idx: int
    frame_sec: float
    timestamp: float = 0.0
    width: int
    height: int
    boxes: list[BoxOut]


class TrackKeyframeOut(BaseModel):
    timestamp: float
    bbox: list[float]
    norm_bbox: list[float] = []
    confidence: float = 0.0
    dwell_sec: float = 0.0


class TrackSeriesOut(BaseModel):
    global_id: int
    display_label: str
    track_id: int
    visit_number: int
    keyframes: list[TrackKeyframeOut]


class TracksOut(BaseModel):
    fps: float
    duration_sec: float
    width: int
    height: int
    sample_hz: float
    tracks: list[TrackSeriesOut]


class SearchHit(BaseModel):
    person: PersonOut
    similarity_pct: float
    score: float
    jump_to_timestamps: list[float]
    best_match_visit: float | None = None


class TextSearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(20, ge=1, le=200)
    min_dwell_sec: float = 0.0
    min_visits: int = 0
    stayed_gt_sec: float = 0.0
    morning_only: bool = False


def persist_identity_profiles_for_video(
    db,
    video_id: str,
    identity_entries: list[dict],
    segment_row_by_segment_id: dict[int, VisitSegment] | None = None,
) -> dict[str, IdentityProfile]:
    """Idempotently write per-video identity profiles + links inside an open DB transaction.

    Restart/reprocessing safe: replaces only this video's profile rows atomically.
    """
    segment_row_by_segment_id = segment_row_by_segment_id or {}
    existing_profile_ids = [
        row[0]
        for row in db.execute(
            select(IdentityProfile.id).where(IdentityProfile.video_id == video_id)
        ).all()
    ]
    if existing_profile_ids:
        db.query(IdentityTrackLink).filter(
            IdentityTrackLink.identity_profile_id.in_(existing_profile_ids)
        ).delete(synchronize_session=False)
    db.query(IdentityProfile).filter(IdentityProfile.video_id == video_id).delete()
    db.flush()

    profile_row_by_key: dict[str, IdentityProfile] = {}
    for entry in identity_entries or []:
        p_row = IdentityProfile(
            video_id=video_id,
            identity_key=str(entry.get("identity_key")),
            person_index=int(entry.get("person_index") or 1),
            identity_source=str(entry.get("identity_source") or "body"),
            best_face_crop_path=str(entry.get("best_face_crop_path") or ""),
            best_face_quality_score=float(entry.get("best_face_quality_score") or 0.0),
            best_body_crop_path=str(entry.get("best_body_crop_path") or ""),
            face_embedding_ref=str(entry.get("face_embedding_ref") or ""),
            body_embedding_ref=str(entry.get("body_embedding_ref") or ""),
            embedding_model=str(entry.get("embedding_model") or ""),
            identity_confidence=float(entry.get("identity_confidence") or 0.0),
            first_seen_sec=float(entry.get("first_seen_sec") or 0.0),
            last_seen_sec=float(entry.get("last_seen_sec") or 0.0),
            total_dwell_sec=float(entry.get("total_dwell_sec") or 0.0),
            appearance_count=int(entry.get("appearance_count") or len(entry.get("appearances") or [])),
            track_ids_json=json.dumps(entry.get("track_ids") or []),
        )
        db.add(p_row)
        db.flush()
        profile_row_by_key[p_row.identity_key] = p_row
        for app in entry.get("appearances") or []:
            linked_seg = segment_row_by_segment_id.get(int(app.get("segment_id") or 0))
            db.add(
                IdentityTrackLink(
                    video_id=video_id,
                    identity_profile_id=p_row.id,
                    visit_segment_id=int(linked_seg.id) if linked_seg is not None and linked_seg.id is not None else None,
                    raw_track_id=int(app.get("raw_track_id") or 0),
                    entry_sec=float(app.get("entry_sec") or 0.0),
                    exit_sec=float(app.get("exit_sec") or 0.0),
                    duration_sec=float(app.get("duration_sec") or 0.0),
                    best_crop_path=str(app.get("best_crop_path") or ""),
                    face_crop_path=str(app.get("face_crop_path") or ""),
                    match_method=str(app.get("match_method") or "new_profile"),
                    match_confidence=float(app.get("match_confidence") or 0.0),
                    face_similarity=app.get("face_similarity"),
                    body_similarity=app.get("body_similarity"),
                )
            )
    db.flush()
    return profile_row_by_key


def serialize_identity_profile(profile: IdentityProfile, db=None) -> IdentityDetailOut:
    links = list(profile.track_links or [])
    if not links and db is not None:
        links = (
            db.execute(
                select(IdentityTrackLink)
                .where(IdentityTrackLink.identity_profile_id == profile.id)
                .order_by(IdentityTrackLink.entry_sec)
            )
            .scalars()
            .all()
        )
    links = sorted(links, key=lambda item: (item.entry_sec, item.id or 0))
    track_ids: list[int] = []
    match_methods: list[str] = []
    appearances: list[IdentityAppearanceOut] = []
    longest_stay = 0.0
    for item in links:
        tid = int(item.raw_track_id)
        if tid not in track_ids:
            track_ids.append(tid)
        if item.match_method and item.match_method not in match_methods:
            match_methods.append(item.match_method)
        longest_stay = max(longest_stay, float(item.duration_sec or 0.0))
        appearances.append(
            IdentityAppearanceOut(
                appearance_id=int(item.id or 0),
                visit_segment_id=int(item.visit_segment_id) if item.visit_segment_id is not None else None,
                raw_track_id=tid,
                entry_sec=round(float(item.entry_sec), 2),
                exit_sec=round(float(item.exit_sec), 2),
                duration_sec=round(float(item.duration_sec), 2),
                best_crop_url=f"/media/{item.best_crop_path}" if item.best_crop_path else "",
                face_crop_url=f"/media/{item.face_crop_path}" if item.face_crop_path else "",
                match_method=item.match_method or "new_profile",
                match_confidence=round(float(item.match_confidence), 4),
                face_similarity=round(float(item.face_similarity), 4) if item.face_similarity is not None else None,
                body_similarity=round(float(item.body_similarity), 4) if item.body_similarity is not None else None,
            )
        )
    try:
        stored_tracks = [int(t) for t in json.loads(profile.track_ids_json or "[]")]
    except Exception:
        stored_tracks = []
    for tid in stored_tracks:
        if tid not in track_ids:
            track_ids.append(tid)

    first_seen = round(float(profile.first_seen_sec), 2)
    last_seen = round(float(profile.last_seen_sec), 2)
    return IdentityDetailOut(
        id=int(profile.id),
        video_id=str(profile.video_id),
        identity_key=str(profile.identity_key),
        person_index=int(profile.person_index),
        label=f"Identity #{int(profile.person_index):03d}",
        identity_source=str(profile.identity_source or "body"),
        best_face_crop_url=f"/media/{profile.best_face_crop_path}" if profile.best_face_crop_path else "",
        best_body_crop_url=f"/media/{profile.best_body_crop_path}" if profile.best_body_crop_path else "",
        best_face_quality_score=round(float(profile.best_face_quality_score or 0.0), 4),
        has_face_embedding=bool(profile.face_embedding_ref),
        has_body_embedding=bool(profile.body_embedding_ref),
        embedding_model=str(profile.embedding_model or ""),
        identity_confidence=round(float(profile.identity_confidence or 0.0), 4),
        first_seen_sec=first_seen,
        last_seen_sec=last_seen,
        total_dwell_sec=round(float(profile.total_dwell_sec or 0.0), 2),
        total_span_sec=round(max(0.0, last_seen - first_seen), 2),
        longest_stay_sec=round(longest_stay, 2),
        appearance_count=int(profile.appearance_count or len(appearances)),
        track_ids=track_ids,
        match_methods=match_methods,
        appearances=appearances,
    )


def person_display_numbers(db, video_id: str) -> dict[int, int]:
    rows = (
        db.execute(
            select(GlobalPerson.id, GlobalPerson.person_index).where(GlobalPerson.video_id == video_id)
        )
        .all()
    )
    return {int(db_id): int(index) for db_id, index in rows}


def serialize_person(person: GlobalPerson, db=None, display_number: int | None = None) -> PersonOut:
    number = int(display_number or getattr(person, "person_index", 0) or person.id)
    visits = person.visits
    if visits is None and db is not None:
        visits = (
            db.execute(
                select(VisitSegment)
                .where(VisitSegment.global_person_id == person.id)
                .order_by(VisitSegment.entry_sec)
            )
            .scalars()
            .all()
        )
    visits = visits or []
    return PersonOut(
        id=int(person.id),
        display_number=number,
        person_index=number,
        label=f"Person #{number:03d}",
        crop_url=f"/media/{person.best_crop_path}" if person.best_crop_path else "",
        description=person.description,
        total_visits=person.total_visits,
        total_dwell_sec=round(person.total_dwell_sec, 2),
        first_seen_sec=round(person.first_seen_sec, 2),
        last_seen_sec=round(person.last_seen_sec, 2),
        longest_stay_sec=round(person.longest_stay_sec, 2),
        morning=bool(person.morning),
        mean_similarity=round(person.mean_similarity, 4),
        visits=[
            VisitOut(
                visit_id=visit.id,
                visit_number=idx,
                raw_track_id=visit.raw_track_id,
                entry_sec=round(visit.entry_sec, 2),
                exit_sec=round(visit.exit_sec, 2),
                duration_sec=round(visit.duration_sec, 2),
                entry_frame=visit.entry_frame,
                exit_frame=visit.exit_frame,
                best_crop_url=f"/media/{visit.best_crop_path}" if visit.best_crop_path else "",
                bbox_timeline=json.loads(visit.bbox_timeline or "[]"),
            )
            for idx, visit in enumerate(visits, start=1)
        ],
    )


def serialize_job(job: VideoJob) -> JobSummary:
    return JobSummary(
        id=job.id,
        filename=job.filename,
        original_name=job.original_name,
        video_url=f"/api/videos/{job.id}/preview",
        status=job.status,
        stage=job.stage,
        progress_pct=round(job.progress_pct, 1),
        detected_count=job.detected_count,
        visit_count=job.visit_count,
        model_name=job.model_name,
        conf_threshold=job.conf_threshold,
        reid_threshold=job.reid_threshold,
        fps=job.fps,
        frame_count=job.frame_count,
        width=job.width,
        height=job.height,
        duration_sec=round(job.duration_sec, 2),
        device=job.device,
        reid_backend=job.reid_backend,
        error_message=job.error_message,
    )


def compute_kpis(db, video_id: str) -> KpisOut:
    people = db.execute(select(GlobalPerson).where(GlobalPerson.video_id == video_id)).scalars().all()
    total_unique = len(people)
    total_appearances = sum(p.total_visits for p in people)
    avg_dwell = sum(p.total_dwell_sec for p in people) / total_unique if total_unique else 0.0
    longest_people = sorted(people, key=lambda p: p.longest_stay_sec, reverse=True)
    return KpisOut(
        total_unique_people=total_unique,
        total_appearances=total_appearances,
        average_dwell_sec=round(avg_dwell, 2),
        longest_stay_sec=round(longest_people[0].longest_stay_sec, 2) if longest_people else 0.0,
        longest_stay_person_id=longest_people[0].id if longest_people else None,
    )


def nearest_live_boxes(video_id: str, frame_idx: int) -> list[dict]:
    with LIVE_LOCK:
        store = LIVE_FRAME_BOXES.get(video_id)
        snapshot = dict(store) if store is not None else None
    if not snapshot:
        return []
    for delta in range(0, FRAME_MATCH_WINDOW + 1):
        for candidate in ([frame_idx] if delta == 0 else [frame_idx - delta, frame_idx + delta]):
            if candidate >= 0 and snapshot.get(candidate):
                return snapshot[candidate]
    return []


def live_people(video_id: str, fps: float) -> list[PersonOut]:
    with LIVE_LOCK:
        store = LIVE_FRAME_BOXES.get(video_id)
        snapshot = dict(store) if store is not None else None
    if not snapshot:
        return []
    grouped: dict[int, list[dict]] = {}
    for frame_idx in sorted(snapshot):
        for box in snapshot[frame_idx]:
            grouped.setdefault(int(box["track_id"]), []).append(box)
    result: list[PersonOut] = []
    for track_id, boxes in sorted(grouped.items()):
        first_t = min(float(b["timestamp"]) for b in boxes)
        last_t = max(float(b["timestamp"]) for b in boxes)
        dwell = last_t - first_t + (1.0 / fps if fps > 0 else 0.0)
        hour = (8 * 3600 + first_t) / 3600.0
        result.append(
            PersonOut(
                id=track_id,
                display_number=track_id,
                person_index=track_id,
                label=f"Person #{track_id:03d}",
                crop_url="",
                description="Live detection",
                total_visits=1,
                total_dwell_sec=round(dwell, 2),
                first_seen_sec=round(first_t, 2),
                last_seen_sec=round(last_t, 2),
                longest_stay_sec=round(dwell, 2),
                morning=5.0 <= hour < 12.0,
                mean_similarity=1.0,
                visits=[],
            )
        )
    return result


def live_track_series(video_id: str, job: VideoJob) -> dict:
    with LIVE_LOCK:
        store = LIVE_FRAME_BOXES.get(video_id)
        snapshot = dict(store) if store is not None else None
    tracks: list[dict] = []
    if snapshot:
        grouped: dict[int, list[dict]] = {}
        for frame_idx in sorted(snapshot):
            for box in snapshot[frame_idx]:
                grouped.setdefault(int(box["track_id"]), []).append(box)
        min_step = 1.0 / TRACK_SAMPLE_HZ
        for track_id, boxes in sorted(grouped.items()):
            keyframes: list[dict] = []
            last_t = -1e9
            for box in boxes:
                t = float(box["timestamp"])
                if t - last_t < min_step and keyframes:
                    continue
                keyframes.append(
                    {
                        "timestamp": round(t, 3),
                        "bbox": box["bbox"],
                        "norm_bbox": box["norm_bbox"],
                        "confidence": float(box.get("confidence", 0.0)),
                        "dwell_sec": float(box.get("dwell_sec", 0.0)),
                    }
                )
                last_t = t
            if keyframes:
                tracks.append(
                    {
                        "global_id": track_id,
                        "display_label": f"Person #{track_id:03d}",
                        "track_id": track_id,
                        "visit_number": 1,
                        "keyframes": keyframes,
                    }
                )
    return {
        "fps": job.fps,
        "duration_sec": job.duration_sec,
        "width": job.width,
        "height": job.height,
        "sample_hz": TRACK_SAMPLE_HZ,
        "tracks": tracks,
    }


def remap_index_people(video_id: str, person_id_map: dict[int, tuple[int, int]]) -> None:
    index_dir = INDEXES_DIR / video_id
    if not index_dir.exists() or not person_id_map:
        return
    db_ids = {old: pair[0] for old, pair in person_id_map.items()}
    index_by_db_id = {pair[0]: pair[1] for pair in person_id_map.values()}
    for name in ("frames.json", "tracks.json"):
        path = index_dir / name
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if name == "frames.json":
            for boxes in data.values():
                for box in boxes:
                    for key in ("global_id", "global_person_id"):
                        if key in box and int(box[key]) in db_ids:
                            box[key] = db_ids[int(box[key])]
                    pid = int(box.get("global_id", 0))
                    if pid in index_by_db_id:
                        box["person_index"] = index_by_db_id[pid]
                        box["display_label"] = f"Person #{index_by_db_id[pid]:03d}"
        else:
            for track in data.get("tracks", []):
                old = int(track.get("global_id", 0))
                if old in db_ids:
                    track["global_id"] = db_ids[old]
                pid = int(track.get("global_id", 0))
                if pid in index_by_db_id:
                    track["person_index"] = index_by_db_id[pid]
                    track["display_label"] = f"Person #{index_by_db_id[pid]:03d}"
        path.write_text(json.dumps(data), encoding="utf-8")
    meta_path = index_dir / "index_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["person_ids"] = [
            db_ids[int(pid)]
            for pid in meta.get("person_ids", [])
            if int(pid) in db_ids
        ]
        meta_path.write_text(json.dumps(meta), encoding="utf-8")


def rewrite_staged_index_paths(staging_id: str, video_id: str) -> None:
    index_dir = INDEXES_DIR / staging_id
    old_prefix = f"crops/{staging_id}/"
    new_prefix = f"crops/{video_id}/"

    def rewrite(value):
        if isinstance(value, str):
            return value.replace(old_prefix, new_prefix)
        if isinstance(value, list):
            return [rewrite(item) for item in value]
        if isinstance(value, dict):
            return {key: rewrite(item) for key, item in value.items()}
        return value

    for path in index_dir.glob("*.json"):
        content = json.loads(path.read_text(encoding="utf-8"))
        path.write_text(json.dumps(rewrite(content)), encoding="utf-8")


def promote_staged_artifacts(
    video_id: str,
    staging_id: str,
) -> tuple[list[tuple[Path, Path]], list[Path]]:
    roots = (INDEXES_DIR, CROPS_DIR)
    sources = [root / staging_id for root in roots]
    if any(not source.is_dir() for source in sources):
        raise FileNotFoundError(f"Staged artifacts are incomplete for video {video_id}")

    backups: list[tuple[Path, Path]] = []
    promoted: list[Path] = []
    try:
        for root, source in zip(roots, sources):
            target = root / video_id
            backup = root / f".{video_id}.backup-{staging_id}"
            if target.exists():
                os.replace(target, backup)
                backups.append((target, backup))
            os.replace(source, target)
            promoted.append(target)
    except Exception:
        restore_artifacts(backups, promoted)
        raise
    return backups, promoted


def restore_artifacts(backups: list[tuple[Path, Path]], promoted: list[Path]) -> None:
    for target in reversed(promoted):
        if target.exists():
            shutil.rmtree(target)
    for target, backup in reversed(backups):
        if backup.exists():
            os.replace(backup, target)


def remove_staged_artifacts(staging_id: str) -> None:
    for root in (INDEXES_DIR, CROPS_DIR):
        staged = root / staging_id
        if staged.exists():
            shutil.rmtree(staged, ignore_errors=True)


def write_progress(video_id: str, pct: float, stage: str, detected_count: int) -> None:
    with SessionLocal() as db:
        job = db.get(VideoJob, video_id)
        if job is None:
            return
        job.progress_pct = float(pct)
        job.stage = stage
        job.detected_count = int(detected_count)
        db.commit()


def process_video_job(video_id: str) -> None:
    if not try_acquire_job(video_id):
        logger.warning("Video %s is already being processed; skipping duplicate run", video_id)
        return
    try:
        with INFERENCE_LOCK:
            _process_video_job_locked(video_id)
    finally:
        release_job(video_id)


def _process_video_job_locked(video_id: str) -> None:
    with SessionLocal() as db:
        job = db.get(VideoJob, video_id)
        if job is None:
            return
        job.status = "processing"
        job.stage = "Initializing AI models"
        job.error_message = None
        job.progress_pct = 0.0
        db.commit()
        video_path = UPLOADS_DIR / job.filename
        frame_count = job.frame_count
        model_name = job.model_name
        conf_threshold = job.conf_threshold
        reid_threshold = job.reid_threshold

    with LIVE_LOCK:
        LIVE_FRAME_BOXES[video_id] = {}

    staging_id = f"{video_id}_run_{uuid.uuid4().hex}"
    def on_metadata(fps: float, total_frames: int, width: int, height: int, duration_sec: float) -> None:
        nonlocal frame_count
        frame_count = total_frames
        with SessionLocal() as db:
            job = db.get(VideoJob, video_id)
            if job is None:
                return
            job.fps = fps
            job.frame_count = total_frames
            job.width = width
            job.height = height
            job.duration_sec = round(duration_sec, 2)
            db.commit()

    def on_live_frames(frame_idx: int, batch: dict[int, list[dict]], tracked: int) -> None:
        formatted: dict[int, list[dict]] = {}
        for idx, detections in batch.items():
            rows: list[dict] = []
            for det in detections:
                track_id = int(det["track_id"])
                timestamp = float(det.get("timestamp", det.get("timestamp_sec", 0.0)))
                dwell = round(max(0.0, timestamp - float(det.get("entry_sec", 0.0))), 3)
                rows.append(
                    {
                        "global_id": track_id,
                        "display_label": f"Person #{track_id:03d}",
                        "track_id": track_id,
                        "visit_number": 1,
                        "timestamp": round(timestamp, 3),
                        "dwell_sec": dwell,
                        "confidence": float(det.get("confidence", det.get("conf", 0.0))),
                        "bbox": det["bbox"],
                        "norm_bbox": det["norm_bbox"],
                        "global_person_id": track_id,
                        "raw_track_id": track_id,
                        "crop_url": "",
                    }
                )
            formatted[idx] = rows
        with LIVE_LOCK:
            store = LIVE_FRAME_BOXES.get(video_id)
            if store is not None:
                store.update(formatted)
        pct = 5.0 + 68.0 * (frame_idx + 1) / max(1, frame_count)
        write_progress(video_id, round(pct, 1), "Detecting & tracking people", tracked)

    try:
        result = run_pipeline(
            video_id=staging_id,
            video_path=video_path,
            model_name=model_name,
            conf_threshold=conf_threshold,
            reid_threshold=reid_threshold,
            progress=lambda pct, stage, count: write_progress(video_id, pct, stage, count),
            on_metadata=on_metadata,
            live_sink=on_live_frames,
        )
        old_crop_prefix = f"crops/{staging_id}/"
        new_crop_prefix = f"crops/{video_id}/"
        for person in result["people"]:
            person.best_crop_path = person.best_crop_path.replace(old_crop_prefix, new_crop_prefix)
        for segment in result["segments"]:
            segment.best_crop_path = segment.best_crop_path.replace(old_crop_prefix, new_crop_prefix)
        old_index_prefix = f"faiss_indexes/{staging_id}/"
        new_index_prefix = f"faiss_indexes/{video_id}/"
        for segment in result["segments"]:
            if segment.best_face_crop_path:
                segment.best_face_crop_path = segment.best_face_crop_path.replace(old_crop_prefix, new_crop_prefix)
        identity_entries = result.get("identity_profiles") or []
        for entry in identity_entries:
            for key in ("best_face_crop_path", "best_body_crop_path"):
                entry[key] = str(entry.get(key) or "").replace(old_crop_prefix, new_crop_prefix)
            for key in ("face_embedding_ref", "body_embedding_ref"):
                entry[key] = (
                    str(entry.get(key) or "")
                    .replace(old_crop_prefix, new_crop_prefix)
                    .replace(old_index_prefix, new_index_prefix)
                )
            for app in entry.get("appearances", []):
                app["best_crop_path"] = str(app.get("best_crop_path") or "").replace(old_crop_prefix, new_crop_prefix)
                app["face_crop_path"] = str(app.get("face_crop_path") or "").replace(old_crop_prefix, new_crop_prefix)
        rewrite_staged_index_paths(staging_id, video_id)
        with SessionLocal() as db:
            artifact_backups: list[tuple[Path, Path]] = []
            promoted_artifacts: list[Path] = []
            try:
                db.query(VisitSegment).filter(VisitSegment.video_id == video_id).delete()
                db.query(GlobalPerson).filter(GlobalPerson.video_id == video_id).delete()
                db.flush()
                person_id_map: dict[int, tuple[int, int]] = {}
                person_indices = [int(person.person_index) for person in result["people"]]
                if any(index < 1 for index in person_indices) or len(set(person_indices)) != len(person_indices):
                    raise ValueError("Pipeline returned duplicate or invalid per-video person indices")
                for person in result["people"]:
                    person_index = int(person.person_index)
                    row = GlobalPerson(
                        video_id=video_id,
                        person_index=person_index,
                        best_crop_path=person.best_crop_path,
                        description=person.description,
                        total_visits=person.total_visits,
                        total_dwell_sec=person.total_dwell_sec,
                        first_seen_sec=person.first_seen_sec,
                        last_seen_sec=person.last_seen_sec,
                        longest_stay_sec=person.longest_stay_sec,
                        morning=person.morning,
                        mean_similarity=person.mean_similarity,
                    )
                    db.add(row)
                    db.flush()
                    person_id_map[person_index] = (int(row.id), person_index)
                segment_row_by_segment_id: dict[int, VisitSegment] = {}
                for segment in result["segments"]:
                    mapped = person_id_map.get(int(segment.global_person_id)) if segment.global_person_id is not None else None
                    seg_row = VisitSegment(
                            video_id=video_id,
                            global_person_id=mapped[0] if mapped else None,
                            raw_track_id=segment.raw_track_id,
                            entry_sec=round(segment.entry_sec, 3),
                            exit_sec=round(segment.exit_sec, 3),
                            duration_sec=round(segment.duration_sec, 3),
                            entry_frame=segment.entry_frame,
                            exit_frame=segment.exit_frame,
                            bbox_timeline=json.dumps(segment.bbox_timeline),
                            best_crop_path=segment.best_crop_path,
                            description=segment.description,
                        )
                    db.add(seg_row)
                    segment_row_by_segment_id[int(segment.segment_id)] = seg_row
                db.flush()

                persist_identity_profiles_for_video(db, video_id, identity_entries, segment_row_by_segment_id)

                artifact_backups, promoted_artifacts = promote_staged_artifacts(video_id, staging_id)
                remap_index_people(video_id, person_id_map)
                job = db.get(VideoJob, video_id)
                if job is not None:
                    job.status = "completed"
                    job.stage = "Completed"
                    job.progress_pct = 100.0
                    job.detected_count = len(result["people"])
                    job.visit_count = len(result["segments"])
                    job.fps = result["fps"]
                    job.frame_count = result["frame_count"]
                    job.width = result["width"]
                    job.height = result["height"]
                    job.duration_sec = result["duration_sec"]
                    job.device = result["device"]
                    job.reid_backend = result["reid_backend"]
                    job.error_message = None
                db.commit()
            except Exception:
                db.rollback()
                restore_artifacts(artifact_backups, promoted_artifacts)
                raise
            for _target, backup in artifact_backups:
                shutil.rmtree(backup, ignore_errors=True)
    except Exception as exc:
        logger.exception("Video processing failed for %s", video_id)
        with SessionLocal() as db:
            job = db.get(VideoJob, video_id)
            if job is not None:
                job.status = "failed"
                job.stage = "Processing failed"
                job.error_message = f"{type(exc).__name__}: {exc}"
                db.commit()
    finally:
        remove_staged_artifacts(staging_id)
        with LIVE_LOCK:
            LIVE_FRAME_BOXES.pop(video_id, None)


def get_job_or_404(db, video_id: str) -> VideoJob:
    job = db.get(VideoJob, video_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Video job not found")
    return job


@app.get("/api/health")
def health():
    import torch

    return {
        "status": "ok",
        "cuda_available": bool(torch.cuda.is_available()),
        "device": "cuda:0" if torch.cuda.is_available() else "cpu",
        "model_choices": MODEL_CHOICES,
    }


@app.get("/api/videos", response_model=list[JobSummary])
def list_videos():
    with SessionLocal() as db:
        jobs = db.execute(select(VideoJob).order_by(VideoJob.created_at.desc(), VideoJob.id.desc())).scalars().all()
        return [serialize_job(job) for job in jobs]


@app.get("/api/videos/{video_id}/preview")
def video_preview(video_id: str):
    with SessionLocal() as db:
        job = get_job_or_404(db, video_id)
        source_path = UPLOADS_DIR / job.filename
        original_name = job.original_name
        is_normalized = job.filename.endswith(".normalized.mp4")

    if not source_path.is_file():
        raise HTTPException(status_code=404, detail="Uploaded video file is missing")
    if is_normalized:
        return FileResponse(source_path, media_type="video/mp4")

    preview_path = UPLOADS_DIR / f"{video_id}.preview.mp4"
    with PREVIEW_LOCK:
        if not preview_path.is_file():
            try:
                transcode_to_browser_mp4(source_path, preview_path)
            except FileNotFoundError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            except VideoConversionError as exc:
                raise HTTPException(
                    status_code=415,
                    detail=f"Could not prepare a browser preview for {original_name}: {exc}",
                ) from exc
    return FileResponse(preview_path, media_type="video/mp4")


@app.post("/api/videos/upload", response_model=JobSummary, status_code=201)
async def upload_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    model_name: str = Form(DEFAULT_MODEL),
    conf_threshold: float = Form(DEFAULT_CONF),
    reid_threshold: float = Form(DEFAULT_REID_THRESHOLD),
):
    original_name = Path(file.filename or "footage.mp4").name
    ext = Path(original_name).suffix.lower()
    if model_name not in MODEL_CHOICES:
        raise HTTPException(status_code=400, detail=f"Unsupported model: {model_name}")
    if not (0.05 <= conf_threshold <= 1.0):
        raise HTTPException(status_code=400, detail="conf_threshold must be between 0.05 and 1")
    if not (0.1 <= reid_threshold <= 1.0):
        raise HTTPException(status_code=400, detail="reid_threshold must be between 0.1 and 1")

    video_id = uuid.uuid4().hex
    source_path = UPLOADS_DIR / f"{video_id}.upload{ext or '.bin'}"
    stored_name = f"{video_id}.normalized.mp4"
    destination = UPLOADS_DIR / stored_name
    try:
        with source_path.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                out.write(chunk)
        file_size = source_path.stat().st_size
        if file_size == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")

        try:
            await asyncio.to_thread(transcode_to_browser_mp4, source_path, destination)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except VideoConversionError as exc:
            raise HTTPException(
                status_code=415,
                detail=f"Unsupported or unreadable video: {exc}",
            ) from exc
        source_path.unlink(missing_ok=True)
        file_size = destination.stat().st_size

        with SessionLocal() as db:
            job = VideoJob(
                id=video_id,
                filename=stored_name,
                original_name=original_name,
                file_size=file_size,
                model_name=model_name,
                conf_threshold=conf_threshold,
                reid_threshold=reid_threshold,
                status="queued",
                stage="Queued for indexing",
            )
            db.add(job)
            db.commit()
            summary = serialize_job(job)
    except Exception:
        source_path.unlink(missing_ok=True)
        destination.unlink(missing_ok=True)
        raise

    background_tasks.add_task(process_video_job, video_id)
    return summary


@app.post("/api/videos/{video_id}/reprocess", response_model=JobSummary)
@app.post("/api/videos/{video_id}/retry", response_model=JobSummary, include_in_schema=False)
def reprocess_video(video_id: str, background_tasks: BackgroundTasks):
    with JOB_LOCKS_GUARD:
        if video_id in ACTIVE_JOBS:
            raise HTTPException(status_code=409, detail="This video is already processing")
    with SessionLocal() as db:
        job = get_job_or_404(db, video_id)
        video_path = UPLOADS_DIR / job.filename
        if not video_path.exists():
            raise HTTPException(status_code=404, detail="Uploaded video file is missing")
        # Mark processing early to avoid duplicate queueing from rapid clicks.
        job.status = "queued"
        job.stage = "Queued for reprocessing"
        job.progress_pct = 0.0
        job.error_message = None
        db.commit()
        summary = serialize_job(job)
    background_tasks.add_task(process_video_job, video_id)
    return summary


@app.get("/api/videos/{video_id}/status", response_model=StatusOut)
def video_status(video_id: str):
    with SessionLocal() as db:
        job = get_job_or_404(db, video_id)
        return StatusOut(**serialize_job(job).model_dump(), active_video_id=job.id, kpis=compute_kpis(db, video_id))


@app.get("/api/videos/{video_id}/people")
def list_people(
    video_id: str,
    sort_by: Literal["dwell", "visits", "entry"] = "dwell",
    min_dwell_sec: float = 0.0,
    min_visits: int = 0,
    search_id: str = "",
    morning_only: bool = False,
    limit: int = Query(500, ge=1, le=2000),
    offset: int = Query(0, ge=0),
    include_bbox_timeline: bool = True,
):
    with SessionLocal() as db:
        job = get_job_or_404(db, video_id)
        needle = search_id.lower().replace("person", "").replace("#", "").strip()
        if job.status == "processing":
            people = live_people(video_id, job.fps or 25.0)
        else:
            people = []
        if not people:
            people = db.execute(select(GlobalPerson).where(GlobalPerson.video_id == video_id)).scalars().all()
            display_nums = person_display_numbers(db, video_id)
        else:
            display_nums = {}
        filtered = [
            p
            for p in people
            if p.total_dwell_sec >= min_dwell_sec
            and p.total_visits >= min_visits
            and (not morning_only or p.morning)
            and (
                not needle
                or needle in str(display_nums.get(p.id, p.display_number or p.id)).zfill(3)
                or needle in p.description.lower()
            )
        ]
        if sort_by == "visits":
            filtered.sort(key=lambda p: (p.total_visits, p.total_dwell_sec), reverse=True)
        elif sort_by == "entry":
            filtered.sort(key=lambda p: p.first_seen_sec)
        else:
            filtered.sort(key=lambda p: p.total_dwell_sec, reverse=True)
        page = filtered[offset : offset + limit]
        if display_nums:
            people_out = [serialize_person(p, db, display_nums[p.id]) for p in page]
        else:
            people_out = [PersonOut(**p.model_dump()) for p in page]
        if not include_bbox_timeline:
            for person in people_out:
                for visit in person.visits:
                    visit.bbox_timeline = []
        return {"total": len(filtered), "people": [p.model_dump() for p in people_out]}


def _representative_timeline_samples(row: VisitSegment, max_samples: int = 5) -> list[tuple[int, float, list[float]]]:
    try:
        raw = json.loads(row.bbox_timeline) if isinstance(row.bbox_timeline, str) else (row.bbox_timeline or [])
    except Exception:
        raw = []
    if not isinstance(raw, list) or not raw:
        return []
    items = [
        item for item in raw
        if isinstance(item, dict) and item.get("bbox") and item.get("frame_idx") is not None
    ]
    if not items:
        return []
    items.sort(key=lambda x: int(x.get("frame_idx") or 0))
    bucket_count = min(max_samples, len(items))
    chosen: list[tuple[int, float, list[float]]] = []
    for b in range(bucket_count):
        lo = b * len(items) // bucket_count
        hi = max(lo + 1, (b + 1) * len(items) // bucket_count)
        chunk = items[lo:hi]
        best = max(chunk, key=lambda x: float(x.get("conf") or 0.0))
        bbox = [float(v) for v in list(best["bbox"])[:4]]
        if len(bbox) == 4 and (bbox[2] - bbox[0]) > 8 and (bbox[3] - bbox[1]) > 8:
            fidx = max(0, int(best.get("frame_idx") or 0))
            fsec = float(best.get("frame_sec") or best.get("timestamp") or 0.0)
            chosen.append((fidx, fsec, bbox))
    seen: set[int] = set()
    out: list[tuple[int, float, list[float]]] = []
    for item in chosen:
        if item[0] not in seen:
            seen.add(item[0])
            out.append(item)
    return out


def build_identities_from_indexed_visits(db, video_id: str) -> list[IdentityDetailOut]:
    job = get_job_or_404(db, video_id)
    if job.status == "processing" or video_id in ACTIVE_JOBS:
        raise HTTPException(status_code=409, detail="Video is currently processing; try again when indexing finishes")

    seg_rows = (
        db.execute(
            select(VisitSegment)
            .where(VisitSegment.video_id == video_id)
            .order_by(VisitSegment.entry_sec, VisitSegment.id)
        )
        .scalars()
        .all()
    )
    people_rows = db.execute(select(GlobalPerson).where(GlobalPerson.video_id == video_id)).scalars().all()
    person_by_id = {int(r.id): r for r in people_rows}

    vi = VectorIndex.load(video_id)
    reid_vectors = getattr(vi, "_reid_vectors", None)
    vi_pos_by_id = {int(pid): i for i, pid in enumerate(vi.person_ids)}

    mgr = IdentityProfileManager(video_id)
    runtime = FaceCaptureRuntime()
    face_dir = STORAGE_DIR / "crops" / video_id / "faces"
    face_dir.mkdir(parents=True, exist_ok=True)

    seg_by_db_id: dict[int, VisitSegment] = {int(r.id): r for r in seg_rows}
    seg_dc_by_db_id: dict[int, PipelineVisitSegment] = {
        int(r.id): PipelineVisitSegment(
            segment_id=int(r.id),
            raw_track_id=int(r.raw_track_id),
            entry_sec=float(r.entry_sec),
            exit_sec=float(r.exit_sec),
            duration_sec=float(r.duration_sec),
            best_crop_path=str(r.best_crop_path or ""),
        )
        for r in seg_rows
    }

    schedule: dict[int, list[tuple[int, float, list[float]]]] = {}
    body_pick: dict[int, tuple[float, int, list[float]]] = {}
    for r in seg_rows:
        samples = _representative_timeline_samples(r, max_samples=3)
        for fidx, fsec, bbox in samples:
            schedule.setdefault(fidx, []).append((int(r.id), fsec, bbox))
            area = max(0.0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
            prev = body_pick.get(int(r.id))
            if prev is None or area > prev[0]:
                body_pick[int(r.id)] = (area, fidx, bbox)

    body_target_owner: dict[int, list[tuple[int, list[float]]]] = {}
    for db_seg_id, (_area, fidx, bbox) in body_pick.items():
        body_target_owner.setdefault(fidx, []).append((db_seg_id, bbox))
    body_crops: dict[int, np.ndarray] = {}

    video_path = UPLOADS_DIR / job.filename
    if schedule and video_path.is_file():
        cap = cv2.VideoCapture(str(video_path))
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or job.fps or 25.0) or 25.0
            cur = 0
            for target in sorted(schedule.keys()):
                while cur < target:
                    if not cap.grab():
                        break
                    cur += 1
                if cur < target:
                    break
                ok, frame = cap.read()
                cur = target + 1
                if not ok or frame is None:
                    continue
                for db_seg_id, fsec, bbox in schedule[target]:
                    seg_dc = seg_dc_by_db_id.get(db_seg_id)
                    if seg_dc is None:
                        continue
                    runtime.consider(
                        segment=seg_dc,
                        track_id=db_seg_id,
                        frame_bgr=frame,
                        frame_idx=int(target),
                        frame_sec=float(fsec) if fsec else float(target) / fps,
                        person_bbox=bbox,
                        face_dir=face_dir,
                    )
                for db_seg_id, bbox in body_target_owner.get(target, ()):
                    if db_seg_id not in body_crops:
                        crop = BestShotSelector.crop_from_bbox(frame, bbox)
                        if crop is not None and crop.size > 0:
                            body_crops[db_seg_id] = crop
        finally:
            cap.release()

    per_visit_body: dict[int, np.ndarray] = {}
    if body_crops:
        try:
            extractor = EmbeddingExtractor()
            for db_seg_id, crop in body_crops.items():
                try:
                    vec = extractor.encode_reid(crop)
                    if vec is not None and np.all(np.isfinite(vec)):
                        per_visit_body[db_seg_id] = np.asarray(vec, dtype=np.float32)
                except Exception as exc:
                    logger.warning("Body embedding skipped for segment %s: %s", db_seg_id, exc)
        except Exception as exc:
            logger.warning("Body ReID unavailable during identity rebuild (%s); using stored index vectors", exc)

    for row in seg_rows:
        seg_dc = seg_dc_by_db_id[int(row.id)]
        body_emb = per_visit_body.get(int(row.id))
        if body_emb is None and row.global_person_id is not None:
            person_row = person_by_id.get(int(row.global_person_id))
            if person_row is not None and reid_vectors is not None:
                pos = vi_pos_by_id.get(int(person_row.id))
                if pos is None:
                    pos = vi_pos_by_id.get(int(person_row.person_index))
                if pos is not None and 0 <= pos < len(reid_vectors):
                    body_emb = np.asarray(reid_vectors[pos], dtype=np.float32)

        mgr.associate_segment(
            segment_id=int(row.id),
            raw_track_id=int(row.raw_track_id),
            entry_sec=float(row.entry_sec),
            exit_sec=float(row.exit_sec),
            duration_sec=float(row.duration_sec),
            body_embedding=body_emb,
            face_embedding=seg_dc.face_embedding,
            face_quality=float(seg_dc.best_face_quality_score or 0.0),
            best_crop_path=str(row.best_crop_path or ""),
            face_crop_path=str(seg_dc.best_face_crop_path or ""),
        )

    refs = save_embedding_archive(INDEXES_DIR / video_id, mgr)
    archive_rel = f"faiss_indexes/{video_id}/{EMBEDDING_ARCHIVE_NAME}"
    entries = mgr.to_summary_list()
    for entry in entries:
        face_key, body_key = refs.get(entry["identity_key"], ("", ""))
        entry["face_embedding_ref"] = f"{archive_rel}#{face_key}" if face_key else ""
        entry["body_embedding_ref"] = f"{archive_rel}#{body_key}" if body_key else ""

    persist_identity_profiles_for_video(db, video_id, entries, seg_by_db_id)
    db.commit()
    ordered = (
        db.execute(
            select(IdentityProfile)
            .where(IdentityProfile.video_id == video_id)
            .order_by(IdentityProfile.person_index, IdentityProfile.id)
        )
        .scalars()
        .all()
    )
    return [serialize_identity_profile(r, db) for r in ordered]


@app.post("/api/videos/{video_id}/identities/build", response_model=list[IdentityProfileOut])
def build_video_identities(video_id: str):
    with SessionLocal() as db:
        return build_identities_from_indexed_visits(db, video_id)


@app.get("/api/videos/{video_id}/identities", response_model=list[IdentityProfileOut])
def list_video_identities(video_id: str):
    with SessionLocal() as db:
        get_job_or_404(db, video_id)
        rows = (
            db.execute(
                select(IdentityProfile)
                .where(IdentityProfile.video_id == video_id)
                .order_by(IdentityProfile.person_index, IdentityProfile.id)
            )
            .scalars()
            .all()
        )
        return [serialize_identity_profile(row, db) for row in rows]


def _get_video_identity_or_404(db, video_id: str, identity_id: int) -> IdentityProfile:
    row = db.get(IdentityProfile, identity_id)
    if row is None or row.video_id != video_id:
        raise HTTPException(status_code=404, detail="Identity not found for this video")
    return row


@app.get("/api/videos/{video_id}/identities/{identity_id}", response_model=IdentityDetailOut)
def get_video_identity(video_id: str, identity_id: int):
    with SessionLocal() as db:
        get_job_or_404(db, video_id)
        row = _get_video_identity_or_404(db, video_id, identity_id)
        return serialize_identity_profile(row, db)


@app.get("/api/videos/{video_id}/identities/{identity_id}/tracks", response_model=list[int])
def get_video_identity_tracks(video_id: str, identity_id: int):
    with SessionLocal() as db:
        get_job_or_404(db, video_id)
        row = _get_video_identity_or_404(db, video_id, identity_id)
        return serialize_identity_profile(row, db).track_ids


@app.get("/api/videos/{video_id}/identities/{identity_id}/appearances", response_model=list[IdentityAppearanceOut])
def get_video_identity_appearances(video_id: str, identity_id: int):
    with SessionLocal() as db:
        get_job_or_404(db, video_id)
        row = _get_video_identity_or_404(db, video_id, identity_id)
        return serialize_identity_profile(row, db).appearances


@app.get("/api/videos/{video_id}/frames/{frame_idx}/boxes", response_model=BoxesOut)
def frame_boxes(video_id: str, frame_idx: int):
    if frame_idx < 0:
        raise HTTPException(status_code=400, detail="frame_idx must be >= 0")
    with SessionLocal() as db:
        job = get_job_or_404(db, video_id)
        width = max(1, job.width)
        height = max(1, job.height)
        frames_file = INDEXES_DIR / video_id / "frames.json"
        boxes: list[dict] = []
        if job.status == "processing":
            boxes = nearest_live_boxes(video_id, frame_idx)
        elif job.status == "completed":
            with LIVE_LOCK:
                LIVE_FRAME_BOXES.pop(video_id, None)
        if not boxes and frames_file.exists():
            data = json.loads(frames_file.read_text(encoding="utf-8"))
            for delta in range(0, FRAME_MATCH_WINDOW + 1):
                candidates = [frame_idx] if delta == 0 else [frame_idx - delta, frame_idx + delta]
                for candidate in candidates:
                    if candidate >= 0 and data.get(str(candidate)):
                        boxes = data[str(candidate)]
                        break
                if boxes:
                    break
        if not boxes:
            display_nums = person_display_numbers(db, video_id)
            segments = db.execute(select(VisitSegment).where(VisitSegment.video_id == video_id)).scalars().all()
            best_delta = FRAME_MATCH_WINDOW + 1
            nearest: list[dict] = []
            for segment in segments:
                for item in json.loads(segment.bbox_timeline or "[]"):
                    delta = abs(int(item.get("frame_idx", -9999)) - frame_idx)
                    if delta <= FRAME_MATCH_WINDOW and segment.global_person_id:
                        if delta < best_delta:
                            best_delta = delta
                            nearest = []
                        if delta == best_delta:
                            nearest.append(
                                {
                                    "global_id": segment.global_person_id,
                                    "display_label": f"Person #{display_nums.get(segment.global_person_id, segment.global_person_id):03d}",
                                    "track_id": item.get("track_id", segment.raw_track_id),
                                    "visit_number": 1,
                                    "timestamp": float(item.get("timestamp", item.get("timestamp_sec", item.get("frame_sec", 0.0)))),
                                    "dwell_sec": round(max(0.0, float(item.get("frame_sec", 0.0)) - segment.entry_sec), 2),
                                    "confidence": item.get("conf", 0.0),
                                    "bbox": item["bbox"],
                                    "crop_url": f"/media/{segment.best_crop_path}",
                                    "norm_bbox": [
                                        round(float(item["bbox"][0]) / width, 5),
                                        round(float(item["bbox"][1]) / height, 5),
                                        round(float(item["bbox"][2]) / width, 5),
                                        round(float(item["bbox"][3]) / height, 5),
                                    ],
                                    "bbox_norm": [
                                        round(float(item["bbox"][0]) / width, 5),
                                        round(float(item["bbox"][1]) / height, 5),
                                        round(float(item["bbox"][2]) / width, 5),
                                        round(float(item["bbox"][3]) / height, 5),
                                    ],
                                    "visit_id": segment.id,
                                }
                            )
            boxes = nearest
        resolved: list[BoxOut] = []
        for box in boxes:
            x1, y1, x2, y2 = box["bbox"]
            global_id = int(box.get("global_id", box.get("global_person_id", 0)))
            norm_bbox = box.get("norm_bbox") or box.get("bbox_norm") or [
                round(float(x1) / width, 5),
                round(float(y1) / height, 5),
                round(float(x2) / width, 5),
                round(float(y2) / height, 5),
            ]
            conf = float(box.get("confidence", box.get("conf", 0.0)))
            dwell = round(float(box.get("dwell_sec", box.get("current_dwell_sec", 0.0))), 2)
            track_id = int(box.get("track_id", box.get("raw_track_id", 0)))
            resolved.append(
                BoxOut(
                    global_id=global_id,
                    display_label=box.get("display_label") or f"Person #{global_id:03d}",
                    track_id=track_id,
                    visit_number=int(box.get("visit_number", 1)),
                    timestamp=round(float(box.get("timestamp", box.get("timestamp_sec", frame_idx / job.fps if job.fps else 0.0))), 3),
                    dwell_sec=dwell,
                    confidence=round(conf, 4),
                    bbox=[float(x1), float(y1), float(x2), float(y2)],
                    norm_bbox=[float(v) for v in norm_bbox],
                    global_person_id=global_id,
                    visit_id=int(box.get("visit_id", 0)),
                    raw_track_id=track_id,
                    bbox_norm=[float(v) for v in norm_bbox],
                    current_dwell_sec=dwell,
                    conf=round(conf, 4),
                    crop_url=box.get("crop_url", ""),
                )
            )
        frame_sec = round(frame_idx / job.fps, 3) if job.fps else 0.0
        return BoxesOut(
            frame_idx=frame_idx,
            frame_sec=frame_sec,
            timestamp=frame_sec,
            width=job.width,
            height=job.height,
            boxes=resolved,
        )


@app.get("/api/videos/{video_id}/tracks", response_model=TracksOut)
def video_tracks(video_id: str):
    with SessionLocal() as db:
        job = get_job_or_404(db, video_id)
    if job.status == "processing":
        live_tracks = live_track_series(video_id, job)
        if live_tracks["tracks"]:
            return TracksOut(**live_tracks)
    tracks_file = INDEXES_DIR / video_id / "tracks.json"
    if tracks_file.exists():
        data = json.loads(tracks_file.read_text(encoding="utf-8"))
        return TracksOut(**data)
    return TracksOut(
        fps=job.fps,
        duration_sec=job.duration_sec,
        width=job.width,
        height=job.height,
        sample_hz=5.0,
        tracks=[],
    )


def build_search_hits(
    db,
    video_id: str,
    scored: list[tuple[int, float]],
    top_k: int,
    min_dwell_sec: float,
    min_visits: int,
    stayed_gt_sec: float,
    morning_only: bool,
) -> list[SearchHit]:
    people = {
        p.id: p
        for p in db.execute(select(GlobalPerson).where(GlobalPerson.video_id == video_id)).scalars().all()
    }
    display_nums = person_display_numbers(db, video_id)
    hits: list[SearchHit] = []
    for person_id, score in scored:
        person = people.get(person_id)
        if person is None:
            continue
        if person.total_dwell_sec < min_dwell_sec or person.longest_stay_sec < stayed_gt_sec:
            continue
        if person.total_visits < min_visits or (morning_only and not person.morning):
            continue
        visits = sorted(person.visits or [], key=lambda v: v.entry_sec)
        hits.append(
            SearchHit(
                person=serialize_person(person, db, display_nums.get(person.id)),
                similarity_pct=round(max(0.0, min(1.0, score)) * 100, 1),
                score=round(float(score), 4),
                jump_to_timestamps=[round(v.entry_sec, 2) for v in visits],
                best_match_visit=round(visits[0].entry_sec, 2) if visits else None,
            )
        )
        if len(hits) >= top_k:
            break
    return hits


@app.post("/api/videos/{video_id}/search/image")
async def search_by_image(
    video_id: str,
    file: UploadFile = File(...),
    top_k: int = Form(20),
    min_dwell_sec: float = Form(0.0),
    min_visits: int = Form(0),
    stayed_gt_sec: float = Form(0.0),
    morning_only: bool = Form(False),
):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Upload a JPG, PNG, WEBP, or BMP image")
    raw = np.frombuffer(await file.read(), dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Could not decode reference image")
    crop = cv2.resize(image, CROP_SIZE, interpolation=cv2.INTER_AREA)

    with SessionLocal() as db:
        get_job_or_404(db, video_id)
        index = VectorIndex.load(video_id)
        if not index.person_ids:
            return {"query_type": "image", "total": 0, "results": []}
        extractor = EmbeddingExtractor()
        reid_vec = extractor.encode_reid(crop)
        clip_vec = extractor.encode_clip_image(crop)
        reid_hits = dict(index.search(reid_vec, "reid", k=max(top_k * 3, 50)))
        clip_hits = dict(index.search(clip_vec, "clip", k=max(top_k * 3, 50)))
        scored = [
            (pid, 0.85 * reid_hits.get(pid, 0.0) + 0.15 * clip_hits.get(pid, 0.0))
            for pid in set(reid_hits) | set(clip_hits)
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        hits = build_search_hits(
            db, video_id, scored, top_k, min_dwell_sec, min_visits, stayed_gt_sec, morning_only
        )
        return {
            "query_type": "image",
            "backend": extractor.reid_backend,
            "total": len(hits),
            "results": [hit.model_dump() for hit in hits],
        }


@app.post("/api/videos/{video_id}/search/text")
def search_by_text(video_id: str, request: TextSearchRequest):
    with SessionLocal() as db:
        get_job_or_404(db, video_id)
        index = VectorIndex.load(video_id)
        if not index.person_ids:
            return {"query_type": "text", "query": request.query, "total": 0, "results": []}
        extractor = EmbeddingExtractor()
        query_text = request.query.strip()
        if not query_text.lower().startswith(("a photo", "a person", "person")):
            query_text = f"a photo of a person wearing {query_text}"
        text_vec = extractor.encode_clip_text(query_text)
        scored = index.search(text_vec, "clip", k=max(request.top_k * 3, 50))
        hits = build_search_hits(
            db,
            video_id,
            scored,
            request.top_k,
            request.min_dwell_sec,
            request.min_visits,
            request.stayed_gt_sec,
            request.morning_only,
        )
        return {
            "query_type": "text",
            "query": request.query,
            "total": len(hits),
            "results": [hit.model_dump() for hit in hits],
        }
