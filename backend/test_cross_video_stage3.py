from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

import cross_video
import migrate_db
from cross_video import (
    CrossVideoConfig,
    MultiArchiveVectorCache,
    decide_cross_video_match,
    load_profile_vectors,
    profile_fingerprint,
    video_profile_signature,
    write_segment_vector_archive,
)
from cross_video_index import CrossVideoIndexBusyError
from cross_video_index import CrossVideoSearchIndex
from database import Base, CrossVideoCandidate, CrossVideoSearch, GlobalPerson, IdentityProfile, IdentityTrackLink, VideoJob, VisitSegment


def _vec(dim: int, hot: int, value: float = 1.0) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[hot] = value
    return v


class CrossVideoDecisionTests(unittest.TestCase):
    def test_face_match_not_vetoed_by_low_body(self) -> None:
        cfg = CrossVideoConfig.from_overrides(
            face_match_threshold=0.50,
            face_strong_threshold=0.62,
            face_conflict_threshold=0.34,
            body_match_threshold=0.90,
            body_support_threshold=0.78,
            body_ambiguous_low=0.84,
        )
        d = decide_cross_video_match(
            source_faces=[_vec(128, 0)],
            target_faces=[_vec(128, 0) * 0.99 + _vec(128, 1) * 0.01],
            source_bodies=[_vec(512, 10)],
            target_bodies=[_vec(512, 99)],
            source_face_qualities=[0.9],
            target_face_qualities=[0.9],
            cfg=cfg,
        )
        self.assertTrue(d.matched)
        self.assertFalse(d.rejected)
        self.assertIn(d.method, {"face", "hybrid"})
        self.assertIn("clothing_change_suspected", d.warnings)
        self.assertIsNotNone(d.face_similarity)
        self.assertLess(float(d.body_similarity), 0.2)

    def test_face_conflict_vetoes_body(self) -> None:
        cfg = CrossVideoConfig()
        d = decide_cross_video_match(
            source_faces=[_vec(128, 0)],
            target_faces=[_vec(128, 1)],
            source_bodies=[_vec(512, 7)],
            target_bodies=[_vec(512, 7)],
            source_face_qualities=[0.95],
            target_face_qualities=[0.95],
            cfg=cfg,
        )
        self.assertFalse(d.matched)
        self.assertTrue(d.rejected)
        self.assertEqual(d.reason, "face_conflict_vetoes_body")

    def test_grey_face_needs_body_support(self) -> None:
        cfg = CrossVideoConfig(face_match_threshold=0.60, face_conflict_threshold=0.20, face_strong_threshold=0.8)
        # cosine 0.40: inside grey band [0.20, 0.60)
        a = np.array([1.0, 0.0] + [0.0] * 126, dtype=np.float32)
        b = np.array([0.40, (1.0 - 0.16) ** 0.5] + [0.0] * 126, dtype=np.float32)
        no_body = decide_cross_video_match([a], [b], [], [], source_face_qualities=[1], target_face_qualities=[1], cfg=cfg)
        self.assertFalse(no_body.matched)
        self.assertTrue(no_body.ambiguous)
        self.assertEqual(no_body.reason, "grey_face_without_body_support")
        with_body = decide_cross_video_match(
            [a], [b], [_vec(512, 3)], [_vec(512, 3)],
            source_face_qualities=[1], target_face_qualities=[1], cfg=cfg,
        )
        self.assertTrue(with_body.matched)
        self.assertEqual(with_body.method, "hybrid")

    def test_body_only_requires_high_similarity_and_marks_uncertain(self) -> None:
        cfg = CrossVideoConfig(body_match_threshold=0.9, body_ambiguous_low=0.84)
        d = decide_cross_video_match([], [], [_vec(512, 2)], [_vec(512, 2)], cfg=cfg)
        self.assertTrue(d.matched)
        self.assertEqual(d.method, "body")
        self.assertIn("body_only_identity_uncertain", d.warnings)
        self.assertIsNone(d.face_similarity)

        # cosine 0.86: ambiguous band [0.84, 0.90)
        a = np.array([1.0, 0.0] + [0.0] * 510, dtype=np.float32)
        b = np.array([0.86, (1.0 - 0.86 * 0.86) ** 0.5] + [0.0] * 510, dtype=np.float32)
        amb = decide_cross_video_match([], [], [a], [b], cfg=cfg)
        self.assertFalse(amb.matched)
        self.assertTrue(amb.ambiguous)
        self.assertEqual(amb.reason, "ambiguous_body_only")

    def test_invalid_thresholds_rejected(self) -> None:
        with self.assertRaises(ValueError):
            CrossVideoConfig.from_overrides(face_conflict_threshold=0.7, face_match_threshold=0.5, face_strong_threshold=0.8)
        with self.assertRaises(ValueError):
            CrossVideoConfig.from_overrides(face_match_threshold=1.5)
        with self.assertRaises(ValueError):
            CrossVideoConfig.from_overrides(unknown_key=1)


class ArchiveAndCacheTests(unittest.TestCase):
    def test_sidecar_roundtrip_and_primary_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            idx = root / "faiss_indexes" / "vid1"
            idx.mkdir(parents=True)
            path = write_segment_vector_archive(
                idx,
                {
                    11: {"face": _vec(128, 4), "body": _vec(512, 9), "face_quality": 0.88, "face_width_px": 64},
                    12: {"face": _vec(128, 4), "body": _vec(512, 8), "face_quality": 0.66, "face_width_px": 50},
                },
            )
            self.assertIsNotNone(path)
            self.assertTrue(path.exists())

            np.savez(idx / "identity_embeddings.npz", vid1_id_0001__face=_vec(128, 0), vid1_id_0001__body=_vec(512, 1))
            profile = type(
                "P",
                (),
                {
                    "id": 5,
                    "video_id": "vid1",
                    "identity_key": "vid1_id_0001",
                    "person_index": 1,
                    "identity_source": "hybrid",
                    "face_embedding_ref": "faiss_indexes/vid1/identity_embeddings.npz#vid1_id_0001__face",
                    "body_embedding_ref": "faiss_indexes/vid1/identity_embeddings.npz#vid1_id_0001__body",
                    "best_face_quality_score": 0.91,
                    "updated_at": None,
                    "appearance_count": 2,
                    "first_seen_sec": 0.0,
                    "last_seen_sec": 1.0,
                },
            )()
            cache = MultiArchiveVectorCache(max_files=4, max_bytes=1024 * 1024)
            pv = load_profile_vectors(profile, storage_root=root, index_dir=idx, cache=cache)
            self.assertTrue(pv.primary_face is not None)
            self.assertTrue(pv.primary_body is not None)
            self.assertGreaterEqual(len(pv.face_vectors), 1)
            self.assertGreaterEqual(len(pv.body_vectors), 1)
            self.assertEqual(pv.segment_vector_count, 2)

            # missing sidecar falls back to primary only
            (idx / "segment_identity_vectors.npz").unlink()
            cache2 = MultiArchiveVectorCache()
            pv2 = load_profile_vectors(profile, storage_root=root, index_dir=idx, cache=cache2)
            self.assertIn("segment_vectors_missing_using_primary_only", pv2.warnings)
            self.assertEqual(len(pv2.face_vectors), 1)

    def test_cache_evicts_old_archives(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            a = root / "a.npz"
            b = root / "b.npz"
            np.savez(a, x=np.ones(32, dtype=np.float32))
            np.savez(b, y=np.ones(32, dtype=np.float32))
            cache = MultiArchiveVectorCache(max_files=1, max_bytes=1024 * 1024)
            cache.get_archive(a)
            cache.get_archive(b)
            self.assertEqual(cache.stats()["entries"], 1)
            self.assertIn(str(b.resolve()), cache._entries)  # type: ignore[attr-defined]


class MigrationTests(unittest.TestCase):
    def test_ensure_cross_video_schema_additive_and_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db_path = root / "db.sqlite"
            conn = sqlite3.connect(db_path)
            conn.execute("CREATE TABLE video_jobs (id TEXT PRIMARY KEY)")
            conn.execute("CREATE TABLE global_people (id INTEGER PRIMARY KEY, video_id TEXT)")
            conn.execute("INSERT INTO global_people (id, video_id) VALUES (1, 'vid1')")
            conn.commit()
            with patch.object(migrate_db, "DB_PATH", db_path), patch.object(migrate_db, "STORAGE_DIR", root):
                created = migrate_db.ensure_cross_video_schema(conn)
                self.assertTrue(created)
                tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                self.assertIn("cross_video_searches", tables)
                self.assertIn("cross_video_candidates", tables)
                # existing data untouched
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM global_people").fetchone()[0], 1)
                created2 = migrate_db.ensure_cross_video_schema(conn)
                self.assertFalse(created2)
            conn.close()


class IndexTests(unittest.TestCase):
    def _make_db(self, root: Path):
        db_path = root / "test.sqlite"
        engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False}, future=True)
        Base.metadata.create_all(bind=engine)
        Session = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False, future=True)
        return engine, Session

    def test_index_sync_dirty_only_and_search(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            engine, Session = self._make_db(root)
            storage = root / "storage"
            indexes = storage / "faiss_indexes"
            cv_dir = storage / "cross_video_index"
            for vid in ("v1", "v2"):
                (indexes / vid).mkdir(parents=True, exist_ok=True)
            with Session() as db:
                db.add_all([
                    VideoJob(id="v1", filename="a.mp4", original_name="a.mp4", status="completed"),
                    VideoJob(id="v2", filename="b.mp4", original_name="b.mp4", status="completed"),
                ])
                db.commit()
                # profiles with primary vectors
                p1 = IdentityProfile(video_id="v1", identity_key="v1_id_0001", person_index=1, identity_source="face",
                                     face_embedding_ref="faiss_indexes/v1/identity_embeddings.npz#v1_id_0001__face",
                                     body_embedding_ref="faiss_indexes/v1/identity_embeddings.npz#v1_id_0001__body",
                                     best_face_quality_score=0.9)
                p2 = IdentityProfile(video_id="v2", identity_key="v2_id_0001", person_index=1, identity_source="face",
                                     face_embedding_ref="faiss_indexes/v2/identity_embeddings.npz#v2_id_0001__face",
                                     body_embedding_ref="faiss_indexes/v2/identity_embeddings.npz#v2_id_0001__body",
                                     best_face_quality_score=0.9)
                db.add_all([p1, p2])
                db.commit()
                db.refresh(p1)
                db.refresh(p2)
                np.savez(indexes / "v1" / "identity_embeddings.npz", v1_id_0001__face=_vec(128, 0), v1_id_0001__body=_vec(512, 0))
                np.savez(indexes / "v2" / "identity_embeddings.npz", v2_id_0001__face=_vec(128, 0) * 0.98 + _vec(128, 1) * 0.02, v2_id_0001__body=_vec(512, 0))

                idx = CrossVideoSearchIndex(cv_dir, storage, indexes)
                s1 = idx.sync(db)
                self.assertEqual(s1["face_vectors"], 2)
                self.assertEqual(s1["body_vectors"], 2)
                self.assertTrue(s1["persisted"])

                s2 = idx.sync(db)
                self.assertFalse(s2["persisted"])
                self.assertEqual(s2["unchanged_videos"], ["v1", "v2"])

                # filtered retrieval excludes source video
                res = idx.retrieve(_vec(128, 0), _vec(512, 0), top_k=10, allowed_video_ids=["v2"])
                self.assertEqual(len(res), 1)
                self.assertEqual(res[0]["profile_id"], p2.id)
                self.assertIn("face", res[0]["retrieval_sources"])

                # dirty detection when profile changes
                p2.best_face_quality_score = 0.7
                db.commit()
                status = idx.status(db)
                self.assertIn("v2", status["dirty_video_ids"])
            engine.dispose()



class ApiAndWorkerTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.storage = self.root / "storage"
        self.indexes = self.storage / "faiss_indexes"
        self.uploads = self.storage / "uploads"
        self.crops = self.storage / "crops"
        self.cv_index_dir = self.storage / "cross_video_index"
        for d in (self.indexes, self.uploads, self.crops, self.cv_index_dir):
            d.mkdir(parents=True, exist_ok=True)
        db_path = self.root / "test.sqlite"
        self.engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False}, future=True)
        self.addCleanup(self.engine.dispose)
        Base.metadata.create_all(bind=self.engine)
        self.Session = sessionmaker(bind=self.engine, autoflush=False, expire_on_commit=False, future=True)

    def _seed(self):
        import main
        with self.Session() as db:
            db.add_all([
                VideoJob(id="v1", filename="v1.mp4", original_name="one.mp4", status="completed"),
                VideoJob(id="v2", filename="v2.mp4", original_name="two.mp4", status="completed"),
            ])
            db.commit()
            p1 = IdentityProfile(video_id="v1", identity_key="v1_id_0001", person_index=1, identity_source="face",
                                 face_embedding_ref="faiss_indexes/v1/identity_embeddings.npz#v1_id_0001__face",
                                 body_embedding_ref="faiss_indexes/v1/identity_embeddings.npz#v1_id_0001__body",
                                 best_face_quality_score=0.95, best_face_crop_path="crops/v1/face1.jpg",
                                 best_body_crop_path="crops/v1/body1.jpg", appearance_count=1,
                                 first_seen_sec=1.0, last_seen_sec=2.0, total_dwell_sec=1.0)
            p2 = IdentityProfile(video_id="v2", identity_key="v2_id_0001", person_index=1, identity_source="face",
                                 face_embedding_ref="faiss_indexes/v2/identity_embeddings.npz#v2_id_0001__face",
                                 body_embedding_ref="faiss_indexes/v2/identity_embeddings.npz#v2_id_0001__body",
                                 best_face_quality_score=0.92, best_face_crop_path="crops/v2/face1.jpg",
                                 best_body_crop_path="crops/v2/body1.jpg", appearance_count=1,
                                 first_seen_sec=3.0, last_seen_sec=4.0, total_dwell_sec=1.0)
            db.add_all([p1, p2])
            db.commit()
            db.refresh(p1); db.refresh(p2)
            for vid, pid_key in [("v1", "v1_id_0001"), ("v2", "v2_id_0001")]:
                d = self.indexes / vid
                d.mkdir(parents=True, exist_ok=True)
                np.savez(d / "identity_embeddings.npz", **{f"{pid_key}__face": _vec(128, 0), f"{pid_key}__body": _vec(512, 0)})
            # appearances
            a1 = IdentityTrackLink(video_id="v1", identity_profile_id=p1.id, visit_segment_id=None, raw_track_id=1,
                                   entry_sec=1.0, exit_sec=2.0, duration_sec=1.0, best_crop_path="crops/v1/body1.jpg",
                                   face_crop_path="crops/v1/face1.jpg", match_method="new_profile", match_confidence=1.0)
            a2 = IdentityTrackLink(video_id="v2", identity_profile_id=p2.id, visit_segment_id=None, raw_track_id=2,
                                   entry_sec=3.0, exit_sec=4.0, duration_sec=1.0, best_crop_path="crops/v2/body1.jpg",
                                   face_crop_path="crops/v2/face1.jpg", match_method="new_profile", match_confidence=1.0)
            db.add_all([a1, a2]); db.commit(); db.refresh(a1); db.refresh(a2)
            cross_video.write_segment_vector_archive(self.indexes / "v1", {a1.id: {"face": _vec(128,0), "body": _vec(512,0), "face_quality":0.95, "face_width_px":80}})
            cross_video.write_segment_vector_archive(self.indexes / "v2", {a2.id: {"face": _vec(128,0), "body": _vec(512,0), "face_quality":0.92, "face_width_px":80}})
            return p1.id, p2.id

    def _patch_main(self):
        import main
        from cross_video_index import CrossVideoSearchIndex
        idx = CrossVideoSearchIndex(self.cv_index_dir, self.storage, self.indexes)
        return (
            patch.object(main, "SessionLocal", self.Session),
            patch.object(main, "INDEXES_DIR", self.indexes),
            patch.object(main, "STORAGE_DIR", self.storage),
            patch.object(main, "CROPS_DIR", self.crops),
            patch.object(main, "CROSS_VIDEO_INDEX", idx),
        )

    def test_create_search_no_recompute_and_review_non_interference(self):
        import main
        p1_id, p2_id = self._seed()
        patches = self._patch_main()
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            # no-recompute guarantee: embedding/model calls would explode
            with patch.object(cross_video, "load_profile_vectors", wraps=cross_video.load_profile_vectors) as lpv, \
                 patch("identity.FaceEmbedder.embed_face", side_effect=AssertionError("face embed should not run")), \
                 patch("pipeline.EmbeddingExtractor", side_effect=AssertionError("extractor should not run")):
                req = main.CrossVideoSearchRequest(source_identity_id=p1_id, top_k=10, exclude_source_video=True)
                bg = __import__("fastapi").BackgroundTasks()
                out = main.create_cross_video_search(req, bg)
                self.assertEqual(out.status, "queued")
                # run worker directly
                self.assertEqual(len(bg.tasks), 1)
                task = bg.tasks[0]
                task.func(*task.args, **task.kwargs)

            # search completed with candidate
            with self.Session() as db:
                search = db.get(CrossVideoSearch, out.search_id)
                self.assertEqual(search.status, "completed")
                self.assertGreaterEqual(search.candidate_count, 1)
                cand = db.execute(select(CrossVideoCandidate).where(CrossVideoCandidate.search_id == search.id)).scalars().first()
                self.assertIsNotNone(cand)
                self.assertEqual(cand.identity_profile_id, p2_id)
                self.assertIsNotNone(cand.face_similarity)
                # snapshot profile bytes before review
                p2_before = db.get(IdentityProfile, p2_id)
                face_ref_before = p2_before.face_embedding_ref
            sidecar_before = (self.indexes / "v2" / "segment_identity_vectors.npz").read_bytes()
            npz_before = (self.indexes / "v2" / "identity_embeddings.npz").read_bytes()

            # review should not touch source identity/profile rows or vectors
            reviewed = main.review_cross_video_candidate(cand.id, main.CrossVideoReviewRequest(review_status="confirmed", review_note="ok"))
            self.assertEqual(reviewed.review_status, "confirmed")
            self.assertEqual(reviewed.review_note, "ok")

            with self.Session() as db:
                p2_after = db.get(IdentityProfile, p2_id)
                self.assertEqual(p2_after.face_embedding_ref, face_ref_before)
                # no identity merge side effects
                self.assertEqual(db.execute(select(IdentityProfile)).scalars().all().__len__(), 2)
                self.assertEqual(db.execute(select(IdentityTrackLink)).scalars().all().__len__(), 2)
            self.assertEqual(sidecar_before, (self.indexes / "v2" / "segment_identity_vectors.npz").read_bytes())
            self.assertEqual(npz_before, (self.indexes / "v2" / "identity_embeddings.npz").read_bytes())

            # results hide rejected by default
            main.review_cross_video_candidate(cand.id, main.CrossVideoReviewRequest(review_status="rejected", review_note="no"))
            res_default = main.get_cross_video_search_results(out.search_id, limit=50, offset=0, include_rejected=False)
            self.assertEqual(res_default.total, 0)
            res_all = main.get_cross_video_search_results(out.search_id, limit=50, offset=0, include_rejected=True)
            self.assertEqual(res_all.total, 1)

    def test_search_validation_and_cancel_and_unique(self):
        import main
        p1_id, p2_id = self._seed()
        patches = self._patch_main()
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            # missing source
            with self.assertRaises(main.HTTPException) as ctx:
                main.create_cross_video_search(main.CrossVideoSearchRequest(source_identity_id=999999), __import__("fastapi").BackgroundTasks())
            self.assertEqual(ctx.exception.status_code, 404)

            # no embeddings
            with self.Session() as db:
                p = db.get(IdentityProfile, p1_id)
                p.face_embedding_ref = ""
                p.body_embedding_ref = ""
                db.commit()
            with self.assertRaises(main.HTTPException) as ctx:
                main.create_cross_video_search(main.CrossVideoSearchRequest(source_identity_id=p1_id), __import__("fastapi").BackgroundTasks())
            self.assertEqual(ctx.exception.status_code, 422)

            # restore embeddings
            with self.Session() as db:
                p = db.get(IdentityProfile, p1_id)
                p.face_embedding_ref = "faiss_indexes/v1/identity_embeddings.npz#v1_id_0001__face"
                p.body_embedding_ref = "faiss_indexes/v1/identity_embeddings.npz#v1_id_0001__body"
                db.commit()

            # cancel queued search
            req = main.CrossVideoSearchRequest(source_identity_id=p1_id, top_k=10)
            out = main.create_cross_video_search(req, __import__("fastapi").BackgroundTasks())
            cancelled = main.cancel_cross_video_search(out.search_id)
            self.assertTrue(cancelled.cancel_requested)

            # unique constraint
            with self.Session() as db:
                s = CrossVideoSearch(source_video_id="v1", source_identity_profile_id=p1_id, status="completed")
                db.add(s); db.commit(); db.refresh(s)
                db.add(CrossVideoCandidate(search_id=s.id, video_id="v2", identity_profile_id=p2_id, rank=1))
                db.commit()
                db.add(CrossVideoCandidate(search_id=s.id, video_id="v2", identity_profile_id=p2_id, rank=2))
                with self.assertRaises(Exception):
                    db.commit()
                db.rollback()
if __name__ == "__main__":
    unittest.main()
