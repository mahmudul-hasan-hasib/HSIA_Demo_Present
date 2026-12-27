from __future__ import annotations

import json
import logging
import uuid
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import select

from config import (
    ALLOWED_EXTENSIONS,
    ALLOWED_IMAGE_EXTENSIONS,
    CROP_SIZE,
    CROPS_DIR,
    DEFAULT_CONF,
    DEFAULT_MODEL,
    DEFAULT_REID_THRESHOLD,
    FRAME_MATCH_WINDOW,
    INDEXES_DIR,
    MODEL_CHOICES,
    STORAGE_DIR,
    UPLOADS_DIR,
)
from database import GlobalPerson, SessionLocal, VideoJob, VisitSegment, init_db
from pipeline import VectorIndex, EmbeddingExtractor, run_pipeline

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("vigilai")

for _directory in (UPLOADS_DIR, CROPS_DIR, INDEXES_DIR, STORAGE_DIR):
    _directory.mkdir(parents=True, exist_ok=True)

init_db()
app = FastAPI(title="VigilAI CCTV Human Analytics API", version="1.0.0")


@app.on_event("startup")
def recover_interrupted_jobs() -> None:
    with SessionLocal() as db:
        stale = db.execute(select(VideoJob).where(VideoJob.status.in_(["queued", "processing"]))).scalars().all()
        for job in stale:
            job.status = "failed"
            job.stage = "Processing interrupted"
            job.error_message = "Processing was interrupted by a server restart. Please re-upload the video."
        if stale:
            db.commit()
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


def serialize_person(person: GlobalPerson, db=None) -> PersonOut:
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
        id=person.id,
        label=f"Person #{person.id:03d}",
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
        video_url=f"/media/uploads/{job.filename}",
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
    with SessionLocal() as db:
        job = db.get(VideoJob, video_id)
        if job is None:
            return
        job.status = "processing"
        job.stage = "Initializing AI models"
        job.error_message = None
        db.commit()
        video_path = UPLOADS_DIR / job.filename

    try:
        result = run_pipeline(
            video_id=video_id,
            video_path=video_path,
            model_name=job.model_name,
            conf_threshold=job.conf_threshold,
            reid_threshold=job.reid_threshold,
            progress=lambda pct, stage, count: write_progress(video_id, pct, stage, count),
        )
        with SessionLocal() as db:
            db.query(GlobalPerson).filter(GlobalPerson.video_id == video_id).delete()
            db.query(VisitSegment).filter(VisitSegment.video_id == video_id).delete()
            db.flush()
            for person in result["people"]:
                db.add(
                    GlobalPerson(
                        id=person.person_id,
                        video_id=video_id,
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
                )
            for segment in result["segments"]:
                db.add(
                    VisitSegment(
                        id=segment.segment_id,
                        video_id=video_id,
                        global_person_id=segment.global_person_id,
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
                )
            job = db.get(VideoJob, video_id)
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
    except Exception as exc:
        logger.exception("Video processing failed for %s", video_id)
        with SessionLocal() as db:
            job = db.get(VideoJob, video_id)
            if job is not None:
                job.status = "failed"
                job.stage = "Processing failed"
                job.error_message = f"{type(exc).__name__}: {exc}"
                db.commit()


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
        jobs = db.execute(select(VideoJob).order_by(VideoJob.created_at.desc())).scalars().all()
        return [serialize_job(job) for job in jobs]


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
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Only MP4, MKV, and AVI files are supported")
    if model_name not in MODEL_CHOICES:
        raise HTTPException(status_code=400, detail=f"Unsupported model: {model_name}")
    if not (0.05 <= conf_threshold <= 1.0):
        raise HTTPException(status_code=400, detail="conf_threshold must be between 0.05 and 1")
    if not (0.1 <= reid_threshold <= 1.0):
        raise HTTPException(status_code=400, detail="reid_threshold must be between 0.1 and 1")

    video_id = uuid.uuid4().hex[:12]
    stored_name = f"{video_id}{ext}"
    destination = UPLOADS_DIR / stored_name
    with destination.open("wb") as out:
        while chunk := await file.read(1024 * 1024):
            out.write(chunk)
    file_size = destination.stat().st_size
    if file_size == 0:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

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

    background_tasks.add_task(process_video_job, video_id)
    return summary


@app.get("/api/videos/{video_id}/status", response_model=StatusOut)
def video_status(video_id: str):
    with SessionLocal() as db:
        job = get_job_or_404(db, video_id)
        return StatusOut(**serialize_job(job).model_dump(), kpis=compute_kpis(db, video_id))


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
):
    with SessionLocal() as db:
        get_job_or_404(db, video_id)
        people = db.execute(select(GlobalPerson).where(GlobalPerson.video_id == video_id)).scalars().all()
        needle = search_id.lower().replace("person", "").replace("#", "").strip()
        filtered = [
            p
            for p in people
            if p.total_dwell_sec >= min_dwell_sec
            and p.total_visits >= min_visits
            and (not morning_only or p.morning)
            and (not needle or needle in str(p.id).zfill(3) or needle in p.description.lower())
        ]
        if sort_by == "visits":
            filtered.sort(key=lambda p: (p.total_visits, p.total_dwell_sec), reverse=True)
        elif sort_by == "entry":
            filtered.sort(key=lambda p: p.first_seen_sec)
        else:
            filtered.sort(key=lambda p: p.total_dwell_sec, reverse=True)
        page = filtered[offset : offset + limit]
        return {"total": len(filtered), "people": [serialize_person(p, db) for p in page]}


@app.get("/api/videos/{video_id}/frames/{frame_idx}/boxes", response_model=BoxesOut)
def frame_boxes(video_id: str, frame_idx: int):
    if frame_idx < 0:
        raise HTTPException(status_code=400, detail="frame_idx must be >= 0")
    with SessionLocal() as db:
        job = get_job_or_404(db, video_id)
        frames_file = INDEXES_DIR / video_id / "frames.json"
        boxes: list[dict] = []
        if frames_file.exists():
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
                                    "display_label": f"Person #{segment.global_person_id:03d}",
                                    "track_id": item.get("track_id", segment.raw_track_id),
                                    "visit_number": 1,
                                    "timestamp": float(item.get("timestamp", item.get("timestamp_sec", item.get("frame_sec", 0.0)))),
                                    "dwell_sec": round(max(0.0, float(item.get("frame_sec", 0.0)) - segment.entry_sec), 2),
                                    "confidence": item.get("conf", 0.0),
                                    "bbox": item["bbox"],
                                    "crop_url": f"/media/{segment.best_crop_path}",
                                }
                            )
            boxes = nearest
        width = max(1, job.width)
        height = max(1, job.height)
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
                person=serialize_person(person, db),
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
