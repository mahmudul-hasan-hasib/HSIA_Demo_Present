from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import threading
import time
import uuid
from datetime import datetime, timezone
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
    CROSS_VIDEO_INDEX_DIR,
    CROSS_VIDEO_DEFAULT_TOP_K,
    CROSS_VIDEO_MAX_TOP_K,
    CROSS_VIDEO_INDEX_LRU_MAX_BYTES,
    CROSS_VIDEO_INDEX_LRU_MAX_FILES,
)
from database import (
    CrossVideoCandidate,
    CrossVideoSearch,
    GlobalPerson,
    IdentityProfile,
    IdentityTrackLink,
    SessionLocal,
    VideoJob,
    VisitSegment,
    init_db,
)
import cross_video
from cross_video_index import CrossVideoSearchIndex, CrossVideoIndexBusyError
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
CROSS_VIDEO_INDEX = CrossVideoSearchIndex(
    CROSS_VIDEO_INDEX_DIR,
    STORAGE_DIR,
    INDEXES_DIR,
    lru_max_files=CROSS_VIDEO_INDEX_LRU_MAX_FILES,
    lru_max_bytes=CROSS_VIDEO_INDEX_LRU_MAX_BYTES,
)
CROSS_VIDEO_ACTIVE: set[int] = set()
CROSS_VIDEO_CANCEL: set[int] = set()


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
    # Additive cross-video schema migration (creates missing tables only; never rewrites Stage 1/2 data).
    import sqlite3 as _sqlite3
    from migrate_db import ensure_cross_video_schema as _ensure_cross_video_schema
    from config import DB_PATH as _DB_PATH
    _conn = _sqlite3.connect(_DB_PATH)
    try:
        _ensure_cross_video_schema(_conn)
    finally:
        _conn.close()

    with SessionLocal() as db:
        stale = db.execute(select(VideoJob).where(VideoJob.status.in_(["queued", "processing"]))).scalars().all()
        for job in stale:
            job.status = "failed"
            job.stage = "Processing interrupted"
            job.error_message = "Processing was interrupted by a server restart. Please reprocess the video."
        stale_searches = db.execute(
            select(CrossVideoSearch).where(CrossVideoSearch.status.in_(["queued", "running"]))
        ).scalars().all()
        now = datetime.now(timezone.utc)
        for search in stale_searches:
            search.status = "interrupted"
            search.stage = "Interrupted by server restart"
            search.cancel_requested = False
            search.error_message = "Cross-video search was interrupted by a server restart. Run the search again."
            search.completed_at = now
            search.updated_at = now
        if stale or stale_searches:
            db.commit()
        # Ensure no stale in-memory locks survive restart state.
        with JOB_LOCKS_GUARD:
            ACTIVE_JOBS.clear()
        CROSS_VIDEO_ACTIVE.clear()
        CROSS_VIDEO_CANCEL.clear()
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
    face_thumb_url: str = ""
    identity_source: str = "body_fallback"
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
    match_source: str = "body"
    debug_scores: dict[str, float | str | None] = {}


class TextSearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(20, ge=1, le=200)
    min_dwell_sec: float = 0.0
    min_visits: int = 0
    stayed_gt_sec: float = 0.0
    morning_only: bool = False

class CrossVideoTargetOut(BaseModel):
    identity_id: int
    video_id: str
    identity_key: str
    person_index: int
    label: str
    identity_source: str
    appearance_count: int
    first_seen_sec: float
    last_seen_sec: float
    total_dwell_sec: float
    best_face_crop_url: str = ""
    best_body_crop_url: str = ""
    face_embedding_available: bool = False
    body_embedding_available: bool = False
    video_original_name: str = ""
    video_status: str = ""


class CrossVideoSearchRequest(BaseModel):
    source_identity_id: int = Field(..., ge=1)
    top_k: int = Field(CROSS_VIDEO_DEFAULT_TOP_K, ge=1, le=CROSS_VIDEO_MAX_TOP_K)
    video_ids: list[str] | None = None
    exclude_source_video: bool = True
    min_confidence: float = Field(0.0, ge=0.0, le=1.0)
    settings: dict | None = None


class CrossVideoReviewRequest(BaseModel):
    review_status: Literal["confirmed", "rejected", "unreviewed"]
    review_note: str = ""


class CrossVideoIndexStatusOut(BaseModel):
    index_dir_name: str
    generation_id: str
    updated_at: str | None = None
    indexed_video_count: int
    indexed_profile_count: int
    face_vectors: int
    body_vectors: int
    face_index_ntotal: int
    body_index_ntotal: int
    dirty_video_count: int
    dirty_video_ids: list[str] = []
    is_synced: bool
    rebuild_in_progress: bool
    per_video: dict[str, dict] = {}


class CrossVideoSearchStatusOut(BaseModel):
    search_id: int
    source_video_id: str
    source_identity_profile_id: int
    source_identity_key: str
    source_person_index: int
    source_fingerprint: str = ""
    status: str
    stage: str
    progress_pct: float
    processed_videos: int
    total_videos: int
    top_k: int
    exclude_source_video: bool
    min_confidence: float
    requested_target_video_ids: list[str] = []
    resolved_target_video_ids: list[str] = []
    video_availability: list[dict] = []
    is_partial: bool = False
    candidate_count: int = 0
    rejected_count: int = 0
    ambiguous_rejected_count: int = 0
    below_min_confidence_count: int = 0
    compared_count: int = 0
    cancel_requested: bool = False
    error_message: str | None = None
    duration_ms: int = 0
    created_at: str | None = None
    started_at: str | None = None
    completed_at: str | None = None
    updated_at: str | None = None


class CrossVideoCandidateOut(BaseModel):
    candidate_id: int
    search_id: int
    video_id: str
    video_original_name: str = ""
    video_status: str = ""
    identity_profile_id: int
    identity_key: str
    person_index: int
    label: str
    identity_source: str
    rank: int
    method: str
    internal_confidence: float
    face_similarity: float | None = None
    face_max_similarity: float | None = None
    body_similarity: float | None = None
    supporting_face_pairs: int = 0
    face_prototypes_used: int = 0
    retrieval_sources: str = ""
    face_retrieval_rank: int | None = None
    body_retrieval_rank: int | None = None
    reason: str = ""
    explanation: str = ""
    warnings: list[str] = []
    profile_fingerprint: str = ""
    review_status: str = "unreviewed"
    review_note: str = ""
    reviewed_at: str | None = None
    review_updated_at: str | None = None
    best_face_crop_url: str = ""
    best_body_crop_url: str = ""
    first_seen_sec: float = 0.0
    last_seen_sec: float = 0.0
    total_dwell_sec: float = 0.0
    appearance_count: int = 0
    snapshot: dict = {}


class CrossVideoSearchResultsOut(BaseModel):
    search: CrossVideoSearchStatusOut
    total: int
    total_before_review_filter: int
    limit: int
    offset: int
    video_counts: list[dict] = []
    candidates: list[CrossVideoCandidateOut] = []


def persist_identity_profiles_for_video(
    db,
    video_id: str,
    identity_entries: list[dict],
    segment_row_by_segment_id: dict[int, VisitSegment] | None = None,
    segment_vector_data: dict | None = None,
    archive_dir: Path | None = None,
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
    created_links: list[tuple[IdentityTrackLink, int]] = []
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
            app_seg_id = int(app.get("segment_id") or 0)
            linked_seg = segment_row_by_segment_id.get(app_seg_id)
            link_row = IdentityTrackLink(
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
            db.add(link_row)
            created_links.append((link_row, app_seg_id))
    db.flush()

    target_archive_dir = Path(archive_dir) if archive_dir is not None else (INDEXES_DIR / video_id)
    link_vectors: dict[int, dict] = {}
    if segment_vector_data:
        for link_row, app_seg_id in created_links:
            if not link_row.id:
                continue
            raw_vec = segment_vector_data.get(int(app_seg_id))
            if raw_vec is None:
                continue
            if isinstance(raw_vec, dict):
                link_vectors[int(link_row.id)] = {
                    "face": raw_vec.get("face"),
                    "body": raw_vec.get("body"),
                    "face_quality": float(raw_vec.get("face_quality") or 0.0),
                    "face_width_px": float(raw_vec.get("face_width_px") or 0.0),
                }
            elif isinstance(raw_vec, (tuple, list)) and len(raw_vec) >= 4:
                link_vectors[int(link_row.id)] = {
                    "face": raw_vec[0],
                    "body": raw_vec[1],
                    "face_quality": float(raw_vec[2] or 0.0),
                    "face_width_px": float(raw_vec[3] or 0.0),
                }
    cross_video.write_segment_vector_archive(target_archive_dir, link_vectors)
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

                persist_identity_profiles_for_video(
                    db,
                    video_id,
                    identity_entries,
                    segment_row_by_segment_id,
                    segment_vector_data=result.get("identity_segment_vectors"),
                    archive_dir=INDEXES_DIR / staging_id,
                )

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



def _utc_iso(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return dt.isoformat()
    return str(value)


def _json_load(value, default):
    if value in (None, "", "null"):
        return default
    try:
        parsed = json.loads(value)
        return default if parsed is None else parsed
    except Exception:
        return default


def _json_dump(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _profile_snapshot(profile: IdentityProfile, video: VideoJob | None = None) -> dict:
    return {
        "video_id": profile.video_id,
        "video_original_name": video.original_name if video else "",
        "video_status": video.status if video else "",
        "identity_profile_id": int(profile.id),
        "identity_key": profile.identity_key,
        "person_index": int(profile.person_index),
        "label": f"Identity #{int(profile.person_index):03d}",
        "identity_source": profile.identity_source or "body",
        "best_face_crop_url": f"/media/{profile.best_face_crop_path}" if profile.best_face_crop_path else "",
        "best_body_crop_url": f"/media/{profile.best_body_crop_path}" if profile.best_body_crop_path else "",
        "best_face_quality_score": round(float(profile.best_face_quality_score or 0.0), 4),
        "face_embedding_available": bool(profile.face_embedding_ref),
        "body_embedding_available": bool(profile.body_embedding_ref),
        "appearance_count": int(profile.appearance_count or 0),
        "first_seen_sec": round(float(profile.first_seen_sec or 0.0), 3),
        "last_seen_sec": round(float(profile.last_seen_sec or 0.0), 3),
        "total_dwell_sec": round(float(profile.total_dwell_sec or 0.0), 3),
    }


def _serialize_cross_video_search(row: CrossVideoSearch) -> CrossVideoSearchStatusOut:
    return CrossVideoSearchStatusOut(
        search_id=int(row.id),
        source_video_id=row.source_video_id,
        source_identity_profile_id=int(row.source_identity_profile_id),
        source_identity_key=row.source_identity_key or "",
        source_person_index=int(row.source_person_index or 0),
        source_fingerprint=row.source_fingerprint or "",
        status=row.status,
        stage=row.stage or "",
        progress_pct=round(float(row.progress_pct or 0.0), 2),
        processed_videos=int(row.processed_videos or 0),
        total_videos=int(row.total_videos or 0),
        top_k=int(row.top_k or 0),
        exclude_source_video=bool(row.exclude_source_video),
        min_confidence=round(float(row.min_confidence or 0.0), 4),
        requested_target_video_ids=_json_load(row.requested_target_video_ids_json, []),
        resolved_target_video_ids=_json_load(row.resolved_target_video_ids_json, []),
        video_availability=_json_load(row.video_availability_json, []),
        is_partial=bool(row.is_partial),
        candidate_count=int(row.candidate_count or 0),
        rejected_count=int(row.rejected_count or 0),
        ambiguous_rejected_count=int(row.ambiguous_rejected_count or 0),
        below_min_confidence_count=int(row.below_min_confidence_count or 0),
        compared_count=int(row.compared_count or 0),
        cancel_requested=bool(row.cancel_requested),
        error_message=row.error_message,
        duration_ms=int(row.duration_ms or 0),
        created_at=_utc_iso(row.created_at),
        started_at=_utc_iso(row.started_at),
        completed_at=_utc_iso(row.completed_at),
        updated_at=_utc_iso(row.updated_at),
    )


def _serialize_cross_video_candidate(row: CrossVideoCandidate) -> CrossVideoCandidateOut:
    snap = _json_load(row.profile_snapshot_json, {})
    return CrossVideoCandidateOut(
        candidate_id=int(row.id),
        search_id=int(row.search_id),
        video_id=row.video_id,
        video_original_name=snap.get("video_original_name", ""),
        video_status=snap.get("video_status", ""),
        identity_profile_id=int(row.identity_profile_id),
        identity_key=row.identity_key or "",
        person_index=int(row.person_index or 0),
        label=f"Identity #{int(row.person_index or 0):03d}",
        identity_source=row.identity_source or "body",
        rank=int(row.rank or 0),
        method=row.method or "face",
        internal_confidence=round(float(row.internal_confidence or 0.0), 4),
        face_similarity=round(float(row.face_similarity), 4) if row.face_similarity is not None else None,
        face_max_similarity=round(float(row.face_max_similarity), 4) if row.face_max_similarity is not None else None,
        body_similarity=round(float(row.body_similarity), 4) if row.body_similarity is not None else None,
        supporting_face_pairs=int(row.supporting_face_pairs or 0),
        face_prototypes_used=int(row.face_prototypes_used or 0),
        retrieval_sources=row.retrieval_sources or "",
        face_retrieval_rank=int(row.face_retrieval_rank) if row.face_retrieval_rank is not None else None,
        body_retrieval_rank=int(row.body_retrieval_rank) if row.body_retrieval_rank is not None else None,
        reason=row.reason or "",
        explanation=row.explanation or "",
        warnings=_json_load(row.warnings_json, []),
        profile_fingerprint=row.profile_fingerprint or "",
        review_status=row.review_status or "unreviewed",
        review_note=row.review_note or "",
        reviewed_at=_utc_iso(row.reviewed_at),
        review_updated_at=_utc_iso(row.review_updated_at),
        best_face_crop_url=snap.get("best_face_crop_url", ""),
        best_body_crop_url=snap.get("best_body_crop_url", ""),
        first_seen_sec=float(snap.get("first_seen_sec", 0.0) or 0.0),
        last_seen_sec=float(snap.get("last_seen_sec", 0.0) or 0.0),
        total_dwell_sec=float(snap.get("total_dwell_sec", 0.0) or 0.0),
        appearance_count=int(snap.get("appearance_count", 0) or 0),
        snapshot=snap,
    )


def _cross_video_search_or_404(db, search_id: int) -> CrossVideoSearch:
    row = db.get(CrossVideoSearch, int(search_id))
    if row is None:
        raise HTTPException(status_code=404, detail="Cross-video search not found")
    return row


def _resolve_cross_video_targets(db, payload: CrossVideoSearchRequest, source: IdentityProfile) -> tuple[list[str], list[dict]]:
    requested = [str(v).strip() for v in (payload.video_ids or []) if str(v).strip()]
    requested = list(dict.fromkeys(requested))
    all_jobs = db.execute(select(VideoJob)).scalars().all()
    jobs_by_id = {j.id: j for j in all_jobs}
    profile_vids = {str(v) for v in db.execute(select(IdentityProfile.video_id).distinct()).scalars().all() if v}
    if requested:
        missing = [vid for vid in requested if vid not in jobs_by_id]
        if missing:
            raise HTTPException(status_code=400, detail=f"Unknown target video_id(s): {', '.join(missing[:10])}")
        candidate_video_ids = requested
    else:
        candidate_video_ids = [vid for vid in jobs_by_id.keys() if vid in profile_vids]

    availability: list[dict] = []
    resolved: list[str] = []
    for vid in candidate_video_ids:
        if payload.exclude_source_video and vid == source.video_id:
            availability.append({"video_id": vid, "status": "skipped_source", "reason": "Source video excluded"})
            continue
        job = jobs_by_id.get(vid)
        if job is None:
            availability.append({"video_id": vid, "status": "missing", "reason": "Video not found"})
            continue
        if job.status != "completed":
            availability.append({"video_id": vid, "status": "unavailable", "reason": f"Video status is {job.status}"})
            continue
        if vid not in profile_vids:
            availability.append({"video_id": vid, "status": "unavailable", "reason": "No identity profiles built for this video"})
            continue
        availability.append({"video_id": vid, "status": "included", "reason": "", "original_name": job.original_name})
        resolved.append(vid)

    resolved = list(dict.fromkeys(resolved))
    if not resolved:
        reasons = [a for a in availability if a.get("status") not in {"included", "skipped_source"}]
        detail = "No eligible completed videos with identity profiles were available for cross-video search."
        if reasons:
            detail += f" {reasons[0].get('video_id')}: {reasons[0].get('reason')}"
        raise HTTPException(status_code=400, detail=detail)
    return resolved, availability


def _update_cross_video_search(search_id: int, **fields) -> None:
    with SessionLocal() as db:
        row = db.get(CrossVideoSearch, search_id)
        if row is None:
            return
        for key, value in fields.items():
            setattr(row, key, value)
        row.updated_at = datetime.now(timezone.utc)
        db.commit()

def _run_cross_video_search(search_id: int) -> None:
    started = time.perf_counter()
    try:
        with SessionLocal() as db:
            row = _cross_video_search_or_404(db, search_id)
            if row.status == "cancelled":
                return
            row.status = "running"
            row.stage = "Loading source identity"
            row.progress_pct = 1.0
            row.started_at = datetime.now(timezone.utc)
            row.updated_at = row.started_at
            row.error_message = None
            source_profile_id = int(row.source_identity_profile_id)
            top_k = int(row.top_k or CROSS_VIDEO_DEFAULT_TOP_K)
            min_confidence = float(row.min_confidence or 0.0)
            exclude_source_video = bool(row.exclude_source_video)
            settings = _json_load(row.settings_json, {})
            resolved_targets = [str(v) for v in (_json_load(row.resolved_target_video_ids_json, []) or [])]
            db.commit()

        cfg = cross_video.CrossVideoConfig.from_overrides(settings)
        with SessionLocal() as db:
            source = db.get(IdentityProfile, source_profile_id)
            if source is None:
                raise RuntimeError("Source identity profile no longer exists")
            source_video = db.get(VideoJob, source.video_id)
            source_snapshot = _profile_snapshot(source, source_video)
            src_vectors = cross_video.load_profile_vectors(
                source,
                storage_root=STORAGE_DIR,
                index_dir=INDEXES_DIR / source.video_id,
                cache=CROSS_VIDEO_INDEX.vector_cache,
                max_prototypes=cfg.max_prototypes,
                face_quality_min=cfg.face_quality_min,
                face_min_width_px=cfg.face_min_width_px,
            )
            source_video_id = source.video_id
        _update_cross_video_search(search_id, source_snapshot_json=_json_dump(source_snapshot), source_fingerprint=cross_video.profile_fingerprint(source, INDEXES_DIR / source_video_id / cross_video.SEGMENT_VECTOR_ARCHIVE_NAME))

        _update_cross_video_search(search_id, stage="Syncing cross-video index", progress_pct=8.0)
        with SessionLocal() as db:
            CROSS_VIDEO_INDEX.sync(db, video_ids=resolved_targets + [source_video_id], cfg=cfg)

        _update_cross_video_search(search_id, stage="Retrieving ranked candidates", progress_pct=18.0)
        q_face = src_vectors.primary_face if src_vectors.primary_face is not None else (src_vectors.face_vectors[0] if src_vectors.face_vectors else None)
        q_body = src_vectors.primary_body if src_vectors.primary_body is not None else (src_vectors.body_vectors[0] if src_vectors.body_vectors else None)
        retrieval = CROSS_VIDEO_INDEX.retrieve(q_face, q_body, top_k=top_k, allowed_video_ids=resolved_targets)

        # dedupe by profile_id preserving best retrieval score order
        deduped: list[dict] = []
        seen_pids: set[int] = set()
        for item in retrieval:
            pid = int(item["profile_id"])
            if pid in seen_pids:
                continue
            seen_pids.add(pid)
            deduped.append(item)

        candidates: list[dict] = []
        compared_count = 0
        rejected_count = 0
        ambiguous_rejected_count = 0
        below_min_confidence_count = 0
        total = max(1, len(deduped))
        availability = []
        with SessionLocal() as db:
            cur = db.get(CrossVideoSearch, search_id)
            availability = _json_load(cur.video_availability_json, []) if cur else []
        availability_by_video = {a.get("video_id"): a for a in availability if isinstance(a, dict)}

        for idx, item in enumerate(deduped, start=1):
            if search_id in CROSS_VIDEO_CANCEL:
                with SessionLocal() as db:
                    cur = db.get(CrossVideoSearch, search_id)
                    if cur is not None:
                        cur.status = "cancelled"
                        cur.stage = "Cancelled"
                        cur.cancel_requested = True
                        cur.completed_at = datetime.now(timezone.utc)
                        cur.duration_ms = int((time.perf_counter() - started) * 1000)
                        cur.updated_at = cur.completed_at
                        db.commit()
                return

            with SessionLocal() as db:
                cur = db.get(CrossVideoSearch, search_id)
                if cur is None:
                    return
                if cur.cancel_requested:
                    CROSS_VIDEO_CANCEL.add(search_id)
                    cur.status = "cancelled"
                    cur.stage = "Cancelled"
                    cur.completed_at = datetime.now(timezone.utc)
                    cur.duration_ms = int((time.perf_counter() - started) * 1000)
                    cur.updated_at = cur.completed_at
                    db.commit()
                    return

                target = db.get(IdentityProfile, int(item["profile_id"]))
                if target is None:
                    continue
                if exclude_source_video and target.video_id == source_video_id:
                    continue
                if resolved_targets and target.video_id not in set(resolved_targets):
                    continue
                job = db.get(VideoJob, target.video_id)
                if job is None or job.status != "completed":
                    av = availability_by_video.get(target.video_id)
                    if av is not None:
                        av["status"] = "partial"
                        av["reason"] = "Target video became unavailable during search"
                    continue

                target_vectors = cross_video.load_profile_vectors(
                    target,
                    storage_root=STORAGE_DIR,
                    index_dir=INDEXES_DIR / target.video_id,
                    cache=CROSS_VIDEO_INDEX.vector_cache,
                    max_prototypes=cfg.max_prototypes,
                    face_quality_min=cfg.face_quality_min,
                    face_min_width_px=cfg.face_min_width_px,
                )
                decision = cross_video.decide_cross_video_match(
                    src_vectors.face_vectors,
                    target_vectors.face_vectors,
                    src_vectors.body_vectors,
                    target_vectors.body_vectors,
                    source_face_qualities=src_vectors.face_qualities,
                    target_face_qualities=target_vectors.face_qualities,
                    source_face_widths=src_vectors.face_widths,
                    target_face_widths=target_vectors.face_widths,
                    cfg=cfg,
                )
                compared_count += 1
                if decision.ambiguous:
                    ambiguous_rejected_count += 1
                elif not decision.matched:
                    rejected_count += 1
                elif float(decision.internal_confidence) < min_confidence:
                    below_min_confidence_count += 1
                else:
                    snap = _profile_snapshot(target, job)
                    fp = cross_video.profile_fingerprint(target, INDEXES_DIR / target.video_id / cross_video.SEGMENT_VECTOR_ARCHIVE_NAME)
                    candidates.append({
                        "video_id": target.video_id,
                        "identity_profile_id": int(target.id),
                        "identity_key": target.identity_key,
                        "person_index": int(target.person_index or 0),
                        "identity_source": target.identity_source or "body",
                        "method": decision.method,
                        "internal_confidence": float(decision.internal_confidence),
                        "face_similarity": decision.face_similarity,
                        "face_max_similarity": decision.face_max_similarity,
                        "body_similarity": decision.body_similarity,
                        "supporting_face_pairs": int(decision.supporting_face_pairs),
                        "face_prototypes_used": int(decision.face_prototypes_used),
                        "retrieval_sources": item.get("retrieval_sources", ""),
                        "face_retrieval_rank": item.get("face_retrieval_rank"),
                        "body_retrieval_rank": item.get("body_retrieval_rank"),
                        "reason": decision.reason,
                        "explanation": decision.explanation,
                        "warnings_json": _json_dump(decision.warnings),
                        "profile_fingerprint": fp,
                        "profile_snapshot_json": _json_dump(snap),
                    })

            if idx % 10 == 0 or idx == len(deduped):
                pct = 18.0 + 75.0 * (idx / total)
                _update_cross_video_search(
                    search_id,
                    stage="Comparing candidate identities",
                    progress_pct=round(min(95.0, pct), 2),
                    processed_videos=min(len(resolved_targets), idx),
                    total_videos=len(resolved_targets),
                    compared_count=compared_count,
                    candidate_count=len(candidates),
                    rejected_count=rejected_count,
                    ambiguous_rejected_count=ambiguous_rejected_count,
                    below_min_confidence_count=below_min_confidence_count,
                    video_availability_json=_json_dump(list(availability_by_video.values())),
                )

        candidates.sort(
            key=lambda c: (
                -float(c.get("internal_confidence") or 0.0),
                -(float(c["face_similarity"]) if c.get("face_similarity") is not None else -1.0),
                -(float(c["body_similarity"]) if c.get("body_similarity") is not None else -1.0),
                c.get("video_id", ""),
                int(c.get("identity_profile_id", 0)),
            )
        )
        trimmed = candidates[:top_k]
        for rank, c in enumerate(trimmed, start=1):
            c["rank"] = rank

        is_partial = any(a.get("status") not in {"included", "skipped_source"} for a in availability_by_video.values())
        with SessionLocal() as db:
            cur = db.get(CrossVideoSearch, search_id)
            if cur is None:
                return
            if cur.cancel_requested or search_id in CROSS_VIDEO_CANCEL:
                cur.status = "cancelled"
                cur.stage = "Cancelled"
                cur.completed_at = datetime.now(timezone.utc)
                cur.duration_ms = int((time.perf_counter() - started) * 1000)
                cur.updated_at = cur.completed_at
                db.commit()
                return
            db.query(CrossVideoCandidate).filter(CrossVideoCandidate.search_id == search_id).delete()
            for c in trimmed:
                db.add(CrossVideoCandidate(search_id=search_id, **c))
            cur.status = "completed"
            cur.stage = "Completed"
            cur.progress_pct = 100.0
            cur.processed_videos = len(resolved_targets)
            cur.total_videos = len(resolved_targets)
            cur.candidate_count = len(trimmed)
            cur.rejected_count = rejected_count
            cur.ambiguous_rejected_count = ambiguous_rejected_count
            cur.below_min_confidence_count = below_min_confidence_count
            cur.compared_count = compared_count
            cur.is_partial = bool(is_partial)
            cur.video_availability_json = _json_dump(list(availability_by_video.values()))
            cur.completed_at = datetime.now(timezone.utc)
            cur.duration_ms = int((time.perf_counter() - started) * 1000)
            cur.updated_at = cur.completed_at
            db.commit()
    except Exception as exc:
        logger.exception("Cross-video search %s failed", search_id)
        with SessionLocal() as db:
            cur = db.get(CrossVideoSearch, search_id)
            if cur is not None:
                cur.status = "failed"
                cur.stage = "Failed"
                cur.error_message = str(exc)
                cur.completed_at = datetime.now(timezone.utc)
                cur.duration_ms = int((time.perf_counter() - started) * 1000)
                cur.updated_at = cur.completed_at
                db.commit()
    finally:
        CROSS_VIDEO_CANCEL.discard(search_id)
        CROSS_VIDEO_ACTIVE.discard(search_id)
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

    segment_vectors: dict[int, tuple] = {}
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
        face_vec_seg = seg_dc.face_embedding if seg_dc.face_embedding is not None else None
        if face_vec_seg is not None or body_emb is not None:
            segment_vectors[int(row.id)] = (
                face_vec_seg,
                body_emb,
                float(seg_dc.best_face_quality_score or 0.0) if face_vec_seg is not None else 0.0,
                float(getattr(seg_dc, "face_width_px", 0) or 0),
            )

    refs = save_embedding_archive(INDEXES_DIR / video_id, mgr)
    archive_rel = f"faiss_indexes/{video_id}/{EMBEDDING_ARCHIVE_NAME}"
    entries = mgr.to_summary_list()
    for entry in entries:
        face_key, body_key = refs.get(entry["identity_key"], ("", ""))
        entry["face_embedding_ref"] = f"{archive_rel}#{face_key}" if face_key else ""
        entry["body_embedding_ref"] = f"{archive_rel}#{body_key}" if body_key else ""

    persist_identity_profiles_for_video(
        db, video_id, entries, seg_by_db_id, segment_vector_data=segment_vectors
    )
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


@app.get("/api/cross-video/targets", response_model=list[CrossVideoTargetOut])
def list_cross_video_targets():
    with SessionLocal() as db:
        jobs = {j.id: j for j in db.execute(select(VideoJob)).scalars().all()}
        rows = (
            db.execute(select(IdentityProfile).order_by(IdentityProfile.video_id, IdentityProfile.person_index, IdentityProfile.id))
            .scalars()
            .all()
        )
        out: list[CrossVideoTargetOut] = []
        for p in rows:
            job = jobs.get(p.video_id)
            if job is None or job.status != "completed":
                continue
            out.append(
                CrossVideoTargetOut(
                    identity_id=int(p.id),
                    video_id=p.video_id,
                    identity_key=p.identity_key,
                    person_index=int(p.person_index or 0),
                    label=f"Identity #{int(p.person_index or 0):03d}",
                    identity_source=p.identity_source or "body",
                    appearance_count=int(p.appearance_count or 0),
                    first_seen_sec=round(float(p.first_seen_sec or 0.0), 3),
                    last_seen_sec=round(float(p.last_seen_sec or 0.0), 3),
                    total_dwell_sec=round(float(p.total_dwell_sec or 0.0), 3),
                    best_face_crop_url=f"/media/{p.best_face_crop_path}" if p.best_face_crop_path else "",
                    best_body_crop_url=f"/media/{p.best_body_crop_path}" if p.best_body_crop_path else "",
                    face_embedding_available=bool(p.face_embedding_ref),
                    body_embedding_available=bool(p.body_embedding_ref),
                    video_original_name=job.original_name,
                    video_status=job.status,
                )
            )
        return out


@app.get("/api/cross-video/index/status", response_model=CrossVideoIndexStatusOut)
def get_cross_video_index_status():
    with SessionLocal() as db:
        st = CROSS_VIDEO_INDEX.status(db)
    return CrossVideoIndexStatusOut(**st)


@app.post("/api/cross-video/index/rebuild")
def rebuild_cross_video_index():
    with SessionLocal() as db:
        try:
            summary = CROSS_VIDEO_INDEX.rebuild(db)
        except CrossVideoIndexBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        st = CROSS_VIDEO_INDEX.status(db)
    return {"status": "ok", "summary": summary, "index": st}


@app.post("/api/cross-video/search", status_code=202, response_model=CrossVideoSearchStatusOut)
def create_cross_video_search(payload: CrossVideoSearchRequest, background_tasks: BackgroundTasks):
    with SessionLocal() as db:
        source = db.get(IdentityProfile, int(payload.source_identity_id))
        if source is None:
            raise HTTPException(status_code=404, detail="Source identity profile not found")
        source_job = db.get(VideoJob, source.video_id)
        if source_job is None:
            raise HTTPException(status_code=404, detail="Source video not found")
        if source_job.status != "completed":
            raise HTTPException(status_code=409, detail="Source video is not completed/indexed")
        if not source.face_embedding_ref and not source.body_embedding_ref:
            raise HTTPException(status_code=422, detail="Source identity has no stored embeddings; rebuild identities for that video first")

        settings = payload.settings or {}
        # validate early
        cross_video.CrossVideoConfig.from_overrides(settings)

        resolved_targets, availability = _resolve_cross_video_targets(db, payload, source)
        snap = _profile_snapshot(source, source_job)
        fp = cross_video.profile_fingerprint(source, INDEXES_DIR / source.video_id / cross_video.SEGMENT_VECTOR_ARCHIVE_NAME)
        row = CrossVideoSearch(
            source_video_id=source.video_id,
            source_identity_profile_id=int(source.id),
            source_identity_key=source.identity_key,
            source_person_index=int(source.person_index or 0),
            source_fingerprint=fp,
            source_snapshot_json=_json_dump(snap),
            status="queued",
            stage="Queued",
            progress_pct=0.0,
            top_k=int(payload.top_k),
            exclude_source_video=bool(payload.exclude_source_video),
            min_confidence=float(payload.min_confidence),
            requested_target_video_ids_json=_json_dump(payload.video_ids or []),
            resolved_target_video_ids_json=_json_dump(resolved_targets),
            video_availability_json=_json_dump(availability),
            settings_json=_json_dump(settings),
            total_videos=len(resolved_targets),
        )
        db.add(row)
        db.commit()
        db.refresh(row)
        search_id = int(row.id)
        CROSS_VIDEO_ACTIVE.add(search_id)
        out = _serialize_cross_video_search(row)

    background_tasks.add_task(_run_cross_video_search, search_id)
    return out


@app.get("/api/cross-video/search/{search_id}", response_model=CrossVideoSearchStatusOut)
def get_cross_video_search(search_id: int):
    with SessionLocal() as db:
        row = _cross_video_search_or_404(db, search_id)
        return _serialize_cross_video_search(row)


@app.get("/api/cross-video/search/{search_id}/results", response_model=CrossVideoSearchResultsOut)
def get_cross_video_search_results(
    search_id: int,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    include_rejected: bool = Query(False),
):
    with SessionLocal() as db:
        search = _cross_video_search_or_404(db, search_id)
        base_q = select(CrossVideoCandidate).where(CrossVideoCandidate.search_id == search_id)
        all_rows = db.execute(base_q.order_by(CrossVideoCandidate.rank.asc(), CrossVideoCandidate.id.asc())).scalars().all()
        total_before = len(all_rows)
        filtered = list(all_rows) if include_rejected else [r for r in all_rows if r.review_status != "rejected"]
        page = filtered[offset: offset + limit]

        counts: dict[str, dict] = {}
        for r in filtered:
            item = counts.setdefault(
                r.video_id,
                {
                    "video_id": r.video_id,
                    "video_original_name": (_json_load(r.profile_snapshot_json, {}) or {}).get("video_original_name", ""),
                    "candidate_count": 0,
                    "top_internal_confidence": 0.0,
                },
            )
            item["candidate_count"] += 1
            item["top_internal_confidence"] = max(item["top_internal_confidence"], float(r.internal_confidence or 0.0))

        return CrossVideoSearchResultsOut(
            search=_serialize_cross_video_search(search),
            total=len(filtered),
            total_before_review_filter=total_before,
            limit=limit,
            offset=offset,
            video_counts=sorted(counts.values(), key=lambda x: (-x["top_internal_confidence"], x["video_id"])),
            candidates=[_serialize_cross_video_candidate(r) for r in page],
        )


@app.post("/api/cross-video/search/{search_id}/cancel", response_model=CrossVideoSearchStatusOut)
def cancel_cross_video_search(search_id: int):
    with SessionLocal() as db:
        row = _cross_video_search_or_404(db, search_id)
        if row.status in {"queued", "running"}:
            row.cancel_requested = True
            row.stage = "Cancel requested"
            row.updated_at = datetime.now(timezone.utc)
            CROSS_VIDEO_CANCEL.add(int(row.id))
            db.commit()
            db.refresh(row)
        return _serialize_cross_video_search(row)


def _appearance_cross_video_detail(source: IdentityProfile, target: IdentityProfile) -> dict:
    # No per-appearance cross-video comparison persisted; compute from segment sidecar when possible.
    src_dir = INDEXES_DIR / source.video_id
    tgt_dir = INDEXES_DIR / target.video_id
    src_sidecar = src_dir / cross_video.SEGMENT_VECTOR_ARCHIVE_NAME
    tgt_sidecar = tgt_dir / cross_video.SEGMENT_VECTOR_ARCHIVE_NAME
    cache = CROSS_VIDEO_INDEX.vector_cache
    src_vecs = cache.get_archive(src_sidecar) if src_sidecar.is_file() else {}
    tgt_vecs = cache.get_archive(tgt_sidecar) if tgt_sidecar.is_file() else {}
    available = bool(src_vecs) and bool(tgt_vecs)
    return {"available": available, "src_sidecar": str(src_sidecar) if src_sidecar.is_file() else "", "tgt_sidecar": str(tgt_sidecar) if tgt_sidecar.is_file() else "", "cache": cache}


def _serialize_identity_appearance_rows(rows: list[IdentityTrackLink]) -> list[dict]:
    out = []
    for item in rows:
        out.append({
            "appearance_id": int(item.id or 0),
            "visit_segment_id": int(item.visit_segment_id) if item.visit_segment_id is not None else None,
            "raw_track_id": int(item.raw_track_id),
            "entry_sec": round(float(item.entry_sec or 0.0), 3),
            "exit_sec": round(float(item.exit_sec or 0.0), 3),
            "duration_sec": round(float(item.duration_sec or 0.0), 3),
            "best_crop_url": f"/media/{item.best_crop_path}" if item.best_crop_path else "",
            "face_crop_url": f"/media/{item.face_crop_path}" if item.face_crop_path else "",
            "match_method": item.match_method or "new_profile",
            "match_confidence": round(float(item.match_confidence or 0.0), 4),
        })
    return out


def _cross_video_appearance_comparison(source: IdentityProfile, target: IdentityProfile, source_links: list[IdentityTrackLink], target_links: list[IdentityTrackLink]) -> list[dict]:
    src_dir = INDEXES_DIR / source.video_id
    tgt_dir = INDEXES_DIR / target.video_id
    src_sidecar = src_dir / cross_video.SEGMENT_VECTOR_ARCHIVE_NAME
    tgt_sidecar = tgt_dir / cross_video.SEGMENT_VECTOR_ARCHIVE_NAME
    cache = CROSS_VIDEO_INDEX.vector_cache
    src_vecs = cache.get_archive(src_sidecar) if src_sidecar.is_file() else {}
    tgt_vecs = cache.get_archive(tgt_sidecar) if tgt_sidecar.is_file() else {}
    if not src_vecs or not tgt_vecs:
        return []

    # pick best source face/body from sidecar for simple per-target-appearance comparison
    src_face = None
    src_body = None
    src_face_q = -1.0
    src_body_q = -1.0
    for link in source_links:
        tag = f"link_{int(link.id)}"
        fv = src_vecs.get(f"{tag}__face")
        bv = src_vecs.get(f"{tag}__body")
        fq = float(np.asarray(src_vecs.get(f"{tag}__fq", np.array([0.0], dtype=np.float32))).reshape(-1)[0]) if f"{tag}__fq" in src_vecs else 0.0
        if fv is not None and fq >= src_face_q:
            src_face = np.asarray(fv, dtype=np.float32).reshape(-1)
            src_face_q = fq
        if bv is not None and fq >= src_body_q:
            src_body = np.asarray(bv, dtype=np.float32).reshape(-1)
            src_body_q = fq

    rows = []
    for link in target_links:
        tag = f"link_{int(link.id)}"
        fv = tgt_vecs.get(f"{tag}__face")
        bv = tgt_vecs.get(f"{tag}__body")
        face_sim = None
        body_sim = None
        if src_face is not None and fv is not None:
            face_sim = cross_video._unit_similarity(src_face, np.asarray(fv, dtype=np.float32).reshape(-1))
        if src_body is not None and bv is not None:
            body_sim = cross_video._unit_similarity(src_body, np.asarray(bv, dtype=np.float32).reshape(-1))
        rows.append({
            "appearance_id": int(link.id),
            "face_similarity": round(float(face_sim), 4) if face_sim is not None else None,
            "body_similarity": round(float(body_sim), 4) if body_sim is not None else None,
            "similarity_basis": "segment_vectors" if (face_sim is not None or body_sim is not None) else "not_available",
        })
    return rows


@app.get("/api/cross-video/candidates/{candidate_id}")
def get_cross_video_candidate(candidate_id: int):
    with SessionLocal() as db:
        cand = db.get(CrossVideoCandidate, int(candidate_id))
        if cand is None:
            raise HTTPException(status_code=404, detail="Cross-video candidate not found")
        search = db.get(CrossVideoSearch, int(cand.search_id))
        source = db.get(IdentityProfile, int(cand.search.source_identity_profile_id)) if search else None
        target = db.get(IdentityProfile, int(cand.identity_profile_id))
        source_video = db.get(VideoJob, source.video_id) if source else None
        target_video = db.get(VideoJob, target.video_id) if target else None

        source_links = []
        target_links = []
        if source is not None:
            source_links = db.execute(select(IdentityTrackLink).where(IdentityTrackLink.identity_profile_id == source.id).order_by(IdentityTrackLink.entry_sec, IdentityTrackLink.id)).scalars().all()
        if target is not None:
            target_links = db.execute(select(IdentityTrackLink).where(IdentityTrackLink.identity_profile_id == target.id).order_by(IdentityTrackLink.entry_sec, IdentityTrackLink.id)).scalars().all()

        source_payload = _profile_snapshot(source, source_video) if source else _json_load(search.source_snapshot_json, {}) if search else {}
        source_payload["appearances"] = _serialize_identity_appearance_rows(source_links)
        target_payload = _profile_snapshot(target, target_video) if target else _json_load(cand.profile_snapshot_json, {})
        target_payload["appearances"] = _serialize_identity_appearance_rows(target_links)

        comparison = _cross_video_appearance_comparison(source, target, source_links, target_links) if source and target else []
        comp_by_id = {c["appearance_id"]: c for c in comparison}
        for app in target_payload.get("appearances", []):
            c = comp_by_id.get(app["appearance_id"])
            if c is None:
                app["cross_video_face_similarity"] = None
                app["cross_video_body_similarity"] = None
                app["similarity_basis"] = "not_available"
            else:
                app["cross_video_face_similarity"] = c["face_similarity"]
                app["cross_video_body_similarity"] = c["body_similarity"]
                app["similarity_basis"] = c["similarity_basis"]

        # current source comparison against target summary (from candidate decision)
        source_payload["comparison_to_candidate"] = {
            "face_similarity": round(float(cand.face_similarity), 4) if cand.face_similarity is not None else None,
            "body_similarity": round(float(cand.body_similarity), 4) if cand.body_similarity is not None else None,
            "similarity_basis": "profile_decision",
        }

        return {
            "candidate": _serialize_cross_video_candidate(cand).model_dump(),
            "search": _serialize_cross_video_search(search).model_dump() if search else None,
            "source": source_payload,
            "target": target_payload,
        }


@app.get("/api/cross-video/identities/{identity_id}/candidates")
def get_cross_video_identity_candidates(identity_id: int, limit: int = Query(100, ge=1, le=500)):
    with SessionLocal() as db:
        source = db.get(IdentityProfile, int(identity_id))
        if source is None:
            raise HTTPException(status_code=404, detail="Identity profile not found")
        # candidates from searches where this identity was the source
        source_search_ids = [r[0] for r in db.execute(select(CrossVideoSearch.id).where(CrossVideoSearch.source_identity_profile_id == int(identity_id))).all()]
        rows = []
        if source_search_ids:
            rows = (
                db.execute(
                    select(CrossVideoCandidate)
                    .where(CrossVideoCandidate.search_id.in_(source_search_ids))
                    .order_by(CrossVideoCandidate.created_at.desc(), CrossVideoCandidate.id.desc())
                    .limit(limit)
                )
                .scalars()
                .all()
            )
        # also include rows where this identity appeared as target candidate
        target_rows = (
            db.execute(
                select(CrossVideoCandidate)
                .where(CrossVideoCandidate.identity_profile_id == int(identity_id))
                .order_by(CrossVideoCandidate.created_at.desc(), CrossVideoCandidate.id.desc())
                .limit(limit)
            )
            .scalars()
            .all()
        )
        by_id = {int(r.id): r for r in rows}
        for r in target_rows:
            by_id.setdefault(int(r.id), r)
        merged = sorted(by_id.values(), key=lambda r: (r.created_at or datetime.min.replace(tzinfo=timezone.utc), int(r.id)), reverse=True)[:limit]
        return {
            "identity_id": int(identity_id),
            "total": len(merged),
            "candidates": [_serialize_cross_video_candidate(r).model_dump() for r in merged],
        }


@app.post("/api/cross-video/candidates/{candidate_id}/review", response_model=CrossVideoCandidateOut)
def review_cross_video_candidate(candidate_id: int, payload: CrossVideoReviewRequest):
    with SessionLocal() as db:
        cand = db.get(CrossVideoCandidate, int(candidate_id))
        if cand is None:
            raise HTTPException(status_code=404, detail="Cross-video candidate not found")
        now = datetime.now(timezone.utc)
        cand.review_status = payload.review_status
        cand.review_note = (payload.review_note or "").strip()
        cand.review_updated_at = now
        if payload.review_status == "unreviewed":
            cand.reviewed_at = None
        else:
            cand.reviewed_at = now
        db.commit()
        db.refresh(cand)
        return _serialize_cross_video_candidate(cand)
