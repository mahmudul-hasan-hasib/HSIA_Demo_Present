from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    event,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

from config import DB_PATH


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class VideoJob(Base):
    __tablename__ = "video_jobs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    original_name: Mapped[str] = mapped_column(String(255), nullable=False)
    file_size: Mapped[int] = mapped_column(Integer, default=0)
    model_name: Mapped[str] = mapped_column(String(64), default="yolo26m.pt")
    conf_threshold: Mapped[float] = mapped_column(Float, default=0.45)
    reid_threshold: Mapped[float] = mapped_column(Float, default=0.75)
    status: Mapped[str] = mapped_column(String(32), default="queued")
    stage: Mapped[str] = mapped_column(String(120), default="Queued")
    progress_pct: Mapped[float] = mapped_column(Float, default=0.0)
    detected_count: Mapped[int] = mapped_column(Integer, default=0)
    visit_count: Mapped[int] = mapped_column(Integer, default=0)
    fps: Mapped[float] = mapped_column(Float, default=0.0)
    frame_count: Mapped[int] = mapped_column(Integer, default=0)
    width: Mapped[int] = mapped_column(Integer, default=0)
    height: Mapped[int] = mapped_column(Integer, default=0)
    duration_sec: Mapped[float] = mapped_column(Float, default=0.0)
    device: Mapped[str] = mapped_column(String(32), default="")
    reid_backend: Mapped[str] = mapped_column(String(64), default="")
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(default=utcnow, onupdate=utcnow)

    people: Mapped[list["GlobalPerson"]] = relationship(
        back_populates="video", cascade="all, delete-orphan"
    )
    segments: Mapped[list["VisitSegment"]] = relationship(
        back_populates="video", cascade="all, delete-orphan"
    )
    identity_profiles: Mapped[list["IdentityProfile"]] = relationship(
        back_populates="video", cascade="all, delete-orphan"
    )


class GlobalPerson(Base):
    __tablename__ = "global_people"
    __table_args__ = (
        UniqueConstraint("video_id", "person_index", name="uq_global_people_video_person_index"),
        {"sqlite_autoincrement": True},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_id: Mapped[str] = mapped_column(ForeignKey("video_jobs.id"), index=True)
    person_index: Mapped[int] = mapped_column(Integer, nullable=False)
    best_crop_path: Mapped[str] = mapped_column(String(255), default="")
    description: Mapped[str] = mapped_column(Text, default="")
    total_visits: Mapped[int] = mapped_column(Integer, default=0)
    total_dwell_sec: Mapped[float] = mapped_column(Float, default=0.0)
    first_seen_sec: Mapped[float] = mapped_column(Float, default=0.0)
    last_seen_sec: Mapped[float] = mapped_column(Float, default=0.0)
    longest_stay_sec: Mapped[float] = mapped_column(Float, default=0.0)
    morning: Mapped[bool] = mapped_column(Boolean, default=False)
    mean_similarity: Mapped[float] = mapped_column(Float, default=1.0)

    video: Mapped[VideoJob] = relationship(back_populates="people")
    visits: Mapped[list["VisitSegment"]] = relationship(
        back_populates="person", order_by="VisitSegment.entry_sec"
    )


class VisitSegment(Base):
    __tablename__ = "visit_segments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    video_id: Mapped[str] = mapped_column(ForeignKey("video_jobs.id"), index=True)
    global_person_id: Mapped[int | None] = mapped_column(
        ForeignKey("global_people.id"), nullable=True, index=True
    )
    raw_track_id: Mapped[int] = mapped_column(Integer, default=0)
    entry_sec: Mapped[float] = mapped_column(Float, default=0.0)
    exit_sec: Mapped[float] = mapped_column(Float, default=0.0)
    duration_sec: Mapped[float] = mapped_column(Float, default=0.0)
    entry_frame: Mapped[int] = mapped_column(Integer, default=0)
    exit_frame: Mapped[int] = mapped_column(Integer, default=0)
    bbox_timeline: Mapped[str] = mapped_column(Text, default="[]")
    best_crop_path: Mapped[str] = mapped_column(String(255), default="")
    description: Mapped[str] = mapped_column(Text, default="")

    video: Mapped[VideoJob] = relationship(back_populates="segments")
    person: Mapped[GlobalPerson | None] = relationship(back_populates="visits")



class IdentityProfile(Base):
    __tablename__ = "identity_profiles"
    __table_args__ = (
        UniqueConstraint("video_id", "identity_key", name="uq_identity_profiles_video_key"),
        {"sqlite_autoincrement": True},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_id: Mapped[str] = mapped_column(ForeignKey("video_jobs.id"), index=True, nullable=False)
    identity_key: Mapped[str] = mapped_column(String(64), nullable=False)
    person_index: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    identity_source: Mapped[str] = mapped_column(String(32), nullable=False, default="body")
    best_face_crop_path: Mapped[str] = mapped_column(String(512), nullable=True, default="")
    best_face_quality_score: Mapped[float] = mapped_column(Float, default=0.0)
    best_body_crop_path: Mapped[str] = mapped_column(String(512), nullable=True, default="")
    face_embedding_ref: Mapped[str] = mapped_column(String(512), default="")
    body_embedding_ref: Mapped[str] = mapped_column(String(512), default="")
    embedding_model: Mapped[str] = mapped_column(String(128), default="")
    identity_confidence: Mapped[float] = mapped_column(Float, default=0.0)
    first_seen_sec: Mapped[float] = mapped_column(Float, default=0.0)
    last_seen_sec: Mapped[float] = mapped_column(Float, default=0.0)
    total_dwell_sec: Mapped[float] = mapped_column(Float, default=0.0)
    appearance_count: Mapped[int] = mapped_column(Integer, default=0)
    track_ids_json: Mapped[str] = mapped_column(Text, default="[]")
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(default=utcnow, onupdate=utcnow)

    video: Mapped[VideoJob] = relationship(back_populates="identity_profiles")
    track_links: Mapped[list["IdentityTrackLink"]] = relationship(
        back_populates="identity", cascade="all, delete-orphan", order_by="IdentityTrackLink.entry_sec"
    )


class IdentityTrackLink(Base):
    __tablename__ = "identity_track_links"
    __table_args__ = {"sqlite_autoincrement": True}

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_id: Mapped[str] = mapped_column(ForeignKey("video_jobs.id"), index=True, nullable=False)
    identity_profile_id: Mapped[int] = mapped_column(
        ForeignKey("identity_profiles.id"), index=True, nullable=False
    )
    visit_segment_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    raw_track_id: Mapped[int] = mapped_column(Integer, default=0)
    entry_sec: Mapped[float] = mapped_column(Float, default=0.0)
    exit_sec: Mapped[float] = mapped_column(Float, default=0.0)
    duration_sec: Mapped[float] = mapped_column(Float, default=0.0)
    best_crop_path: Mapped[str] = mapped_column(String(512), default="")
    face_crop_path: Mapped[str] = mapped_column(String(512), default="")
    match_method: Mapped[str] = mapped_column(String(32), default="new_profile")
    match_confidence: Mapped[float] = mapped_column(Float, default=0.0)
    face_similarity: Mapped[float | None] = mapped_column(Float, nullable=True)
    body_similarity: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)

    identity: Mapped[IdentityProfile] = relationship(back_populates="track_links")


class CrossVideoSearch(Base):
    __tablename__ = "cross_video_searches"
    __table_args__ = {"sqlite_autoincrement": True}

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source_video_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    source_identity_profile_id: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    source_identity_key: Mapped[str] = mapped_column(String(64), default="")
    source_person_index: Mapped[int] = mapped_column(Integer, default=0)
    source_fingerprint: Mapped[str] = mapped_column(String(64), default="")
    source_snapshot_json: Mapped[str] = mapped_column(Text, default="{}")
    status: Mapped[str] = mapped_column(String(32), default="queued", index=True)
    stage: Mapped[str] = mapped_column(String(120), default="Queued")
    progress_pct: Mapped[float] = mapped_column(Float, default=0.0)
    processed_videos: Mapped[int] = mapped_column(Integer, default=0)
    total_videos: Mapped[int] = mapped_column(Integer, default=0)
    top_k: Mapped[int] = mapped_column(Integer, default=50)
    exclude_source_video: Mapped[bool] = mapped_column(Boolean, default=True)
    min_confidence: Mapped[float] = mapped_column(Float, default=0.0)
    requested_target_video_ids_json: Mapped[str] = mapped_column(Text, default="[]")
    resolved_target_video_ids_json: Mapped[str] = mapped_column(Text, default="[]")
    video_availability_json: Mapped[str] = mapped_column(Text, default="[]")
    settings_json: Mapped[str] = mapped_column(Text, default="{}")
    is_partial: Mapped[bool] = mapped_column(Boolean, default=False)
    candidate_count: Mapped[int] = mapped_column(Integer, default=0)
    rejected_count: Mapped[int] = mapped_column(Integer, default=0)
    ambiguous_rejected_count: Mapped[int] = mapped_column(Integer, default=0)
    below_min_confidence_count: Mapped[int] = mapped_column(Integer, default=0)
    compared_count: Mapped[int] = mapped_column(Integer, default=0)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    duration_ms: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    started_at: Mapped[datetime | None] = mapped_column(nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(nullable=True)
    updated_at: Mapped[datetime] = mapped_column(default=utcnow, onupdate=utcnow)


class CrossVideoCandidate(Base):
    __tablename__ = "cross_video_candidates"
    __table_args__ = (
        UniqueConstraint("search_id", "video_id", "identity_profile_id", name="uq_cross_video_candidate_search_target"),
        {"sqlite_autoincrement": True},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    search_id: Mapped[int] = mapped_column(
        ForeignKey("cross_video_searches.id", ondelete="CASCADE"), index=True, nullable=False
    )
    video_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    identity_profile_id: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    identity_key: Mapped[str] = mapped_column(String(64), default="")
    person_index: Mapped[int] = mapped_column(Integer, default=0)
    identity_source: Mapped[str] = mapped_column(String(32), default="body")
    rank: Mapped[int] = mapped_column(Integer, default=0)
    method: Mapped[str] = mapped_column(String(32), default="face")
    internal_confidence: Mapped[float] = mapped_column(Float, default=0.0)
    face_similarity: Mapped[float | None] = mapped_column(Float, nullable=True)
    face_max_similarity: Mapped[float | None] = mapped_column(Float, nullable=True)
    body_similarity: Mapped[float | None] = mapped_column(Float, nullable=True)
    supporting_face_pairs: Mapped[int] = mapped_column(Integer, default=0)
    face_prototypes_used: Mapped[int] = mapped_column(Integer, default=0)
    retrieval_sources: Mapped[str] = mapped_column(String(64), default="")
    face_retrieval_rank: Mapped[int | None] = mapped_column(Integer, nullable=True)
    body_retrieval_rank: Mapped[int | None] = mapped_column(Integer, nullable=True)
    reason: Mapped[str] = mapped_column(String(128), default="")
    explanation: Mapped[str] = mapped_column(Text, default="")
    warnings_json: Mapped[str] = mapped_column(Text, default="[]")
    profile_fingerprint: Mapped[str] = mapped_column(String(64), default="")
    profile_snapshot_json: Mapped[str] = mapped_column(Text, default="{}")
    review_status: Mapped[str] = mapped_column(String(16), default="unreviewed", index=True)
    review_note: Mapped[str] = mapped_column(Text, default="")
    reviewed_at: Mapped[datetime | None] = mapped_column(nullable=True)
    review_updated_at: Mapped[datetime | None] = mapped_column(nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


engine = create_engine(
    f"sqlite:///{DB_PATH}",
    connect_args={"check_same_thread": False},
    future=True,
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False, future=True)


@event.listens_for(engine, "connect")
def _set_sqlite_pragmas(dbapi_connection, _connection_record) -> None:
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA busy_timeout=5000")
    cursor.close()


def init_db() -> None:
    Base.metadata.create_all(bind=engine)
