from __future__ import annotations

import json
import re
import shutil
import sqlite3
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from sqlalchemy.dialects import sqlite as sa_sqlite
from sqlalchemy.schema import CreateTable

from config import DB_PATH, INDEXES_DIR, STORAGE_DIR
from database import CrossVideoCandidate, CrossVideoSearch, GlobalPerson, IdentityProfile, IdentityTrackLink

CROP_INDEX_RE = re.compile(r"person_(\d+)\.jpg$")


def backup_database(conn: sqlite3.Connection) -> Path:
    backup_dir = STORAGE_DIR / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target = backup_dir / f"db_{stamp}.sqlite"
    dst = sqlite3.connect(target)
    try:
        conn.backup(dst)
        dst.commit()
    finally:
        dst.close()
    return target


def global_people_ddl() -> str:
    compiled = str(CreateTable(GlobalPerson.__table__).compile(dialect=sa_sqlite.dialect()))
    return compiled.strip().rstrip(";")


def remap_index_files(video_id: str, id_map: dict[int, int], index_map: dict[int, int]) -> None:
    index_dir = INDEXES_DIR / video_id
    if not index_dir.exists():
        return

    frames_path = index_dir / "frames.json"
    if frames_path.exists():
        data = json.loads(frames_path.read_text(encoding="utf-8"))
        for boxes in data.values():
            for box in boxes:
                for key in ("global_id", "global_person_id"):
                    if key in box:
                        old = int(box[key])
                        box[key] = id_map.get(old, old)
                pid = id_map.get(int(box.get("global_id", 0)))
                if pid is not None:
                    idx = index_map.get(pid)
                    if idx is not None:
                        box["person_index"] = idx
                        box["display_label"] = f"Person #{idx:03d}"
        frames_path.write_text(json.dumps(data), encoding="utf-8")

    tracks_path = index_dir / "tracks.json"
    if tracks_path.exists():
        data = json.loads(tracks_path.read_text(encoding="utf-8"))
        for track in data.get("tracks", []):
            old = int(track["global_id"])
            new = id_map.get(old, old)
            track["global_id"] = new
            idx = index_map.get(new)
            if idx is not None:
                track["person_index"] = idx
                track["display_label"] = f"Person #{idx:03d}"
        tracks_path.write_text(json.dumps(data), encoding="utf-8")

    meta_path = index_dir / "index_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["person_ids"] = [id_map.get(int(pid), int(pid)) for pid in meta.get("person_ids", [])]
        meta_path.write_text(json.dumps(meta), encoding="utf-8")



def identity_tables_ddl() -> list[str]:
    from sqlalchemy.schema import CreateIndex, CreateTable

    tables = [IdentityProfile.__table__, IdentityTrackLink.__table__]
    stmts: list[str] = []
    dialect = sa_sqlite.dialect()
    for table in tables:
        stmts.append(str(CreateTable(table, if_not_exists=True).compile(dialect=dialect)).strip().rstrip(";"))
        for index in table.indexes:
            stmts.append(str(CreateIndex(index, if_not_exists=True).compile(dialect=dialect)).strip().rstrip(";"))
    return stmts


def ensure_identity_schema(conn: sqlite3.Connection) -> None:
    """Additive, idempotent schema upgrade; never drops or rewrites existing tables."""
    existing_tables = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    missing = [
        t for t in ("identity_profiles", "identity_track_links") if t not in existing_tables
    ]
    if not missing:
        for stmt in identity_tables_ddl():
            conn.execute(stmt)
        return
    conn.commit()
    backup = backup_database(conn)
    print(f"Additive migration backup written to {backup}")
    for stmt in identity_tables_ddl():
        conn.execute(stmt)
    conn.commit()


def cross_video_tables_ddl() -> list[str]:
    from sqlalchemy.schema import CreateIndex, CreateTable

    tables = [CrossVideoSearch.__table__, CrossVideoCandidate.__table__]
    stmts: list[str] = []
    dialect = sa_sqlite.dialect()
    for table in tables:
        stmts.append(str(CreateTable(table, if_not_exists=True).compile(dialect=dialect)).strip().rstrip(";"))
        for index in table.indexes:
            stmts.append(str(CreateIndex(index, if_not_exists=True).compile(dialect=dialect)).strip().rstrip(";"))
    return stmts


def ensure_cross_video_schema(conn: sqlite3.Connection) -> bool:
    """Additive, idempotent cross-video schema migration.

    Creates cross_video_searches and cross_video_candidates only; never drops,
    rewrites, or modifies identity_profiles / visit_segments / global_people.
    Returns True when a backup was taken because tables were missing.
    """
    existing_tables = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    missing = [
        t for t in ("cross_video_searches", "cross_video_candidates") if t not in existing_tables
    ]
    if missing:
        conn.commit()
        backup = backup_database(conn)
        print(f"Cross-video additive migration backup written to {backup}")
        for stmt in cross_video_tables_ddl():
            conn.execute(stmt)
        conn.commit()
        return True
    for stmt in cross_video_tables_ddl():
        conn.execute(stmt)
    conn.commit()
    return False


def migrate() -> None:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=OFF")
    ensure_identity_schema(conn)
    backup = backup_database(conn)
    print(f"Backup written to {backup}")

    try:
        conn.execute("BEGIN IMMEDIATE")
        columns = {row["name"]: row for row in conn.execute("PRAGMA table_info(global_people)")}
        old_rows = conn.execute(
            "SELECT rowid AS _rowid, * FROM global_people ORDER BY rowid"
        ).fetchall()
        segment_rows = conn.execute("SELECT * FROM visit_segments").fetchall()
        valid_video_ids = {
            row["id"] for row in conn.execute("SELECT id FROM video_jobs")
        }

        id_map: dict[int, int] = {}
        index_map: dict[int, int] = {}
        new_people: list[dict] = []

        grouped: dict[str, list[sqlite3.Row]] = defaultdict(list)
        for row in old_rows:
            vid = row["video_id"]
            if vid in valid_video_ids:
                grouped[vid].append(row)

        for vid, rows in grouped.items():
            used_indices: set[int] = set()
            for row in sorted(rows, key=lambda r: (r["first_seen_sec"], r["id"])):
                match = CROP_INDEX_RE.search(row["best_crop_path"] or "")
                candidate = int(match.group(1)) if match else 0
                if candidate <= 0 or candidate in used_indices:
                    candidate = 1
                    while candidate in used_indices:
                        candidate += 1
                used_indices.add(candidate)
                crop_rel = f"crops/{vid}/person_{candidate}.jpg"
                old_crop = row["best_crop_path"] or ""
                if old_crop and old_crop != crop_rel and CROP_INDEX_RE.search(old_crop):
                    src = STORAGE_DIR / old_crop
                    dst = STORAGE_DIR / crop_rel
                    if src.exists():
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(src), str(dst))
                new_people.append({**dict(row), "video_id": vid, "person_index": candidate, "best_crop_path": crop_rel})

        conn.execute("DROP TABLE IF EXISTS global_people")
        conn.execute(global_people_ddl())
        for person in new_people:
            cur = conn.execute(
                """
                INSERT INTO global_people (
                    video_id, person_index, best_crop_path, description, total_visits,
                    total_dwell_sec, first_seen_sec, last_seen_sec, longest_stay_sec,
                    morning, mean_similarity
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    person["video_id"],
                    person["person_index"],
                    person["best_crop_path"],
                    person["description"],
                    person["total_visits"],
                    person["total_dwell_sec"],
                    person["first_seen_sec"],
                    person["last_seen_sec"],
                    person["longest_stay_sec"],
                    person["morning"],
                    person["mean_similarity"],
                ),
            )
            old_id = int(person["id"])
            new_id = int(cur.lastrowid)
            id_map[old_id] = new_id
            index_map[new_id] = int(person["person_index"])

        person_by_id = {
            row["id"]: row
            for row in conn.execute("SELECT id, video_id FROM global_people")
        }
        conn.execute("DELETE FROM visit_segments")
        kept_segments = 0
        for seg in segment_rows:
            if seg["video_id"] not in valid_video_ids:
                continue
            old_pid = seg["global_person_id"]
            new_pid = None
            if old_pid is not None:
                mapped = id_map.get(int(old_pid))
                if mapped is not None and person_by_id[mapped]["video_id"] == seg["video_id"]:
                    new_pid = mapped
            conn.execute(
                """
                INSERT INTO visit_segments (
                    id, video_id, global_person_id, raw_track_id, entry_sec, exit_sec,
                    duration_sec, entry_frame, exit_frame, bbox_timeline, best_crop_path, description
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    seg["id"],
                    seg["video_id"],
                    new_pid,
                    seg["raw_track_id"],
                    seg["entry_sec"],
                    seg["exit_sec"],
                    seg["duration_sec"],
                    seg["entry_frame"],
                    seg["exit_frame"],
                    seg["bbox_timeline"],
                    seg["best_crop_path"],
                    seg["description"],
                ),
            )
            kept_segments += 1

        for vid in valid_video_ids:
            remap_index_files(vid, id_map, index_map)

        conn.execute(
            """
            UPDATE video_jobs
            SET detected_count = 0, visit_count = 0, progress_pct = 0,
                stage = 'Ready to reprocess'
            WHERE status = 'failed'
            """
        )
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name='sqlite_sequence'").fetchone():
            conn.execute("DELETE FROM sqlite_sequence WHERE name='global_people' AND (SELECT COALESCE(MAX(id), 0) FROM global_people) = 0")
        conn.commit()
        print(
            f"Migrated {len(new_people)} people ({len(id_map)} id mappings), "
            f"{kept_segments} segments, {len(valid_video_ids)} videos."
        )
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.execute("PRAGMA foreign_keys=ON")
        conn.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Database schema maintenance")
    parser.add_argument(
        "--cross-video-only",
        action="store_true",
        help="Run only additive cross-video tables migration (never rewrites global_people/visit_segments)",
    )
    args = parser.parse_args()
    if args.cross_video_only:
        conn = sqlite3.connect(DB_PATH)
        try:
            ensure_cross_video_schema(conn)
        finally:
            conn.close()
    else:
        migrate()
