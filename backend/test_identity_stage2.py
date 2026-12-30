from __future__ import annotations

import glob
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

import migrate_db
import pipeline
from config import CROPS_DIR, FACE_EMBEDDING_MODEL_PATH, FACE_MODEL_PATH
from database import Base, GlobalPerson, IdentityProfile, IdentityTrackLink, VideoJob, VisitSegment
from identity import (
    FaceEmbedder,
    HybridConfig,
    IdentityProfileManager,
    cosine_similarity,
    decide_hybrid_match,
    load_embedding_ref,
    save_embedding_archive,
)
from pipeline import FaceCaptureRuntime, VisitSegment as PipelineVisitSegment, cluster_segments
from tracking import ReIDGallery


def _unit_vec(index: int, dim: int = 64) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    vec[index] = 1.0
    return vec


def _make_segment(
    seg_id: int,
    track_id: int,
    entry: float,
    exit: float,
    body_idx: int = 0,
    face_idx: int | None = None,
    face_q: float = 0.9,
    body_noise: float = 0.0,
) -> dict:
    body = np.zeros(64, dtype=np.float32)
    body[body_idx] = 1.0
    if body_noise:
        body[body_idx + 1] = body_noise
        body = body / np.linalg.norm(body)
    face = _unit_vec(face_idx) if face_idx is not None else None
    return {
        "segment_id": seg_id,
        "raw_track_id": track_id,
        "entry_sec": entry,
        "exit_sec": exit,
        "duration_sec": exit - entry,
        "best_crop_path": f"crops/test/segment_{seg_id}.jpg",
        "face_crop_path": f"crops/test/segment_{seg_id}_face.jpg" if face is not None else "",
        "body_embedding": body,
        "face_embedding": face,
        "face_quality": face_q if face is not None else 0.0,
    }


def _assoc(mgr: IdentityProfileManager, d: dict):
    return mgr.associate_segment(
        segment_id=d["segment_id"],
        raw_track_id=d["raw_track_id"],
        entry_sec=d["entry_sec"],
        exit_sec=d["exit_sec"],
        duration_sec=d["duration_sec"],
        body_embedding=d["body_embedding"],
        face_embedding=d["face_embedding"],
        face_quality=d["face_quality"],
        best_crop_path=d["best_crop_path"],
        face_crop_path=d["face_crop_path"],
    )


class Stage2TestBase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp_dir = Path(self._tmp.name)

    def make_db_session(self):
        db_path = self.tmp_dir / "test.sqlite"
        engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
        self.addCleanup(engine.dispose)
        Base.metadata.create_all(bind=engine)
        factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False, future=True)
        return engine, factory

    def _seed_video(self, db, video_id: str, filename: str = "clip.mp4") -> VideoJob:
        job = VideoJob(
            id=video_id,
            filename=filename,
            original_name=filename,
            status="completed",
            detected_count=1,
        )
        db.add(job)
        db.commit()
        return job


class YuNetAndEmbeddingTests(Stage2TestBase):
    def _find_real_face_sample(self):
        for path in sorted(glob.glob(str(CROPS_DIR / "*" / "person_*.jpg")))[:300]:
            img = cv2.imread(path)
            if img is None:
                continue
            rt = FaceCaptureRuntime()
            for cand in rt.detect(img):
                if cand.confidence >= 0.6:
                    return path, img, cand
        return None

    def test_01_yunet_model_loading_and_missing_model_handling(self) -> None:
        self.assertTrue(Path(FACE_MODEL_PATH).exists(), "YuNet model must exist for real-model check")
        rt = FaceCaptureRuntime()
        detector = rt._ensure_detector()
        self.assertIsNotNone(detector)

        sample = self._find_real_face_sample()
        if sample is not None:
            _, img, cand = sample
            self.assertGreaterEqual(cand.confidence, 0.6)

        missing_rt = FaceCaptureRuntime()
        missing_rt.model_path = Path(self.tmp_dir) / "missing_yunet.onnx"
        self.assertIsNone(missing_rt._ensure_detector())
        self.assertEqual(missing_rt.detect(np.zeros((240, 320, 3), dtype=np.uint8)), [])

    def test_02_face_embedding_generation_real_model(self) -> None:
        self.assertTrue(Path(FACE_EMBEDDING_MODEL_PATH).exists())
        sample = self._find_real_face_sample()
        self.assertIsNotNone(sample, "Expected at least one real face in storage crops")
        _, img, cand = sample
        embedder = FaceEmbedder()
        vec = embedder.embed_face(frame_bgr=img, bbox=cand.bbox, landmarks=cand.landmarks, confidence=cand.confidence)
        self.assertIsNotNone(vec)
        self.assertEqual(vec.shape[0], 128)

    def test_03_face_embedding_normalization(self) -> None:
        embedder = FaceEmbedder(enabled=True)
        fake_rec = _FakeRecognizer(np.array([[3.0, 4.0, 0.0]], dtype=np.float32))
        embedder._recognizer = fake_rec
        embedder._load_attempted = True
        vec = embedder.embed_face(face_crop_bgr=np.full((80, 80, 3), 120, dtype=np.uint8))
        self.assertIsNotNone(vec)
        self.assertAlmostEqual(float(np.linalg.norm(vec)), 1.0, places=5)

    def test_04_face_similarity_comparison(self) -> None:
        a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        c = np.array([2.0, 0.0, 0.0], dtype=np.float32)
        self.assertAlmostEqual(cosine_similarity(a, c), 1.0, places=5)
        self.assertAlmostEqual(cosine_similarity(a, b), 0.0, places=5)
        self.assertIsNone(cosine_similarity(None, a))


class _FakeRecognizer:
    def __init__(self, out: np.ndarray) -> None:
        self.out = out

    def feature(self, _img):
        return self.out


class HybridMatchingTests(Stage2TestBase):
    def setUp(self) -> None:
        super().setUp()
        self.cfg = HybridConfig()

    def test_05_body_embedding_fallback(self) -> None:
        dec = decide_hybrid_match(None, self.cfg.body_match_threshold + 0.03, face_quality=0.0, cfg=self.cfg)
        self.assertTrue(dec.matched)
        self.assertEqual(dec.method, "body")
        low = decide_hybrid_match(None, self.cfg.body_ambiguous_low - 0.10, face_quality=0.0, cfg=self.cfg)
        self.assertFalse(low.matched)

    def test_06_face_first_matching(self) -> None:
        dec = decide_hybrid_match(0.88, body_similarity=0.55, face_quality=0.9, cfg=self.cfg)
        self.assertTrue(dec.matched)
        self.assertIn(dec.method, ("face", "hybrid"))

    def test_07_hybrid_matching(self) -> None:
        mid_fs = 0.5 * (self.cfg.face_conflict_threshold + self.cfg.face_match_threshold)
        dec = decide_hybrid_match(mid_fs, body_similarity=self.cfg.body_support_threshold + 0.05, face_quality=0.9, cfg=self.cfg)
        self.assertTrue(dec.matched)
        self.assertEqual(dec.method, "hybrid")

    def test_08_low_confidence_face_rejected_and_body_used(self) -> None:
        mgr = IdentityProfileManager("vid_q")
        s1 = _make_segment(1, 11, 0.0, 3.0, body_idx=2, face_idx=5, face_q=0.9)
        _assoc(mgr, s1)
        # Face points to a different person but quality is low -> face ignored, body fallback used.
        s2 = _make_segment(2, 12, 10.0, 13.0, body_idx=2, face_idx=9, face_q=0.1)
        prof2, dec2 = _assoc(mgr, s2)
        self.assertEqual(prof2.identity_key, mgr.profiles[0].identity_key)
        self.assertEqual(dec2.method, "body")
        self.assertEqual(prof2.identity_source, "face" if prof2.face_embedding is not None else "body")

    def test_09_ambiguous_identity_rejection(self) -> None:
        # Ambiguous face without body support -> separate profiles.
        mgr = IdentityProfileManager("vid_amb")
        _assoc(mgr, _make_segment(1, 1, 0.0, 2.0, body_idx=0, face_idx=10))
        s2 = _make_segment(2, 2, 5.0, 7.0, body_idx=40, face_idx=10)
        # Create a face vector in the grey-zone band (between conflict and match) of unit face_idx 10.
        amb_face = np.zeros(64, dtype=np.float32)
        amb_face[10] = 0.5 * (self.cfg.face_conflict_threshold + self.cfg.face_match_threshold)
        amb_face[20] = np.sqrt(1 - 0.09)
        s2["face_embedding"] = amb_face
        prof2, dec2 = _assoc(mgr, s2)
        self.assertFalse(dec2.matched)
        self.assertEqual(len(mgr.profiles), 2)
        self.assertNotEqual(prof2.identity_key, mgr.profiles[0].identity_key)

    def test_10_fragmented_track_association(self) -> None:
        mgr = IdentityProfileManager("vid_frag")
        p1, _ = _assoc(mgr, _make_segment(1, 12, 1.0, 5.0, body_idx=0, face_idx=7))
        p2, dec2 = _assoc(mgr, _make_segment(2, 37, 20.0, 25.0, body_idx=0, face_idx=7))
        self.assertEqual(p1.identity_key, p2.identity_key)
        self.assertIn(12, p2.track_ids)
        self.assertIn(37, p2.track_ids)
        self.assertEqual(p2.appearance_count, 2)
        self.assertAlmostEqual(p2.total_dwell_sec, 9.0, places=3)
        self.assertEqual(p2.first_seen_sec, 1.0)
        self.assertEqual(p2.last_seen_sec, 25.0)
        self.assertTrue(dec2.matched)

    def test_11_duplicate_identity_prevention(self) -> None:
        mgr = IdentityProfileManager("vid_dup")
        for i in range(5):
            _assoc(mgr, _make_segment(i + 1, 100 + i, i * 10.0, i * 10.0 + 4.0, body_idx=3, face_idx=4))
        self.assertEqual(len(mgr.profiles), 1)
        self.assertEqual(mgr.profiles[0].appearance_count, 5)

    def test_12_different_person_separation_and_temporal_overlap_guard(self) -> None:
        mgr = IdentityProfileManager("vid_sep")
        _assoc(mgr, _make_segment(1, 1, 0.0, 10.0, body_idx=0, face_idx=1))
        # Overlapping in time + different face -> separate.
        _, _ = _assoc(mgr, _make_segment(2, 2, 1.0, 9.0, body_idx=1, face_idx=2))
        # Different face but similar body later -> face conflict prevents merge.
        diff_face_same_body = _make_segment(3, 3, 20.0, 24.0, body_idx=0, face_idx=30)
        p3, dec3 = _assoc(mgr, diff_face_same_body)
        self.assertFalse(dec3.matched)
        self.assertEqual(len(mgr.profiles), 3)

    def test_22_calibrated_face_veto_and_body_non_veto_rules(self) -> None:
        # Credible face match is not vetoed by weak body similarity.
        fs_ok = self.cfg.face_match_threshold + 0.02
        dec_ok = decide_hybrid_match(fs_ok, body_similarity=0.2, face_quality=0.9, cfg=self.cfg)
        self.assertTrue(dec_ok.matched)
        self.assertIn(dec_ok.method, ("face", "hybrid"))
        # Explicit face conflict vetoes body even at high body similarity.
        dec_conflict = decide_hybrid_match(
            self.cfg.face_conflict_threshold - 0.03, body_similarity=0.95, face_quality=0.9, cfg=self.cfg
        )
        self.assertFalse(dec_conflict.matched)
        self.assertEqual(dec_conflict.reason, "face_conflict")
        # Strong face merges on face evidence alone; body-only requires calibrated high cosine.
        dec_strong = decide_hybrid_match(self.cfg.face_strong_threshold + 0.02, None, face_quality=0.9, cfg=self.cfg)
        self.assertTrue(dec_strong.matched)
        self.assertEqual(dec_strong.method, "face")


class PersistenceAndMigrationTests(Stage2TestBase):
    def test_13_database_persistence_and_retrieval(self) -> None:
        _, factory = self.make_db_session()
        mgr = IdentityProfileManager("vid_db")
        _assoc(mgr, _make_segment(1, 12, 0.0, 4.0, body_idx=0, face_idx=1))
        _assoc(mgr, _make_segment(2, 37, 10.0, 14.0, body_idx=0, face_idx=1))
        entries = mgr.to_summary_list()

        import main

        with factory() as db:
            self._seed_video(db, "vid_db")
            main.persist_identity_profiles_for_video(db, "vid_db", entries)
            db.commit()
            profiles = db.execute(select(IdentityProfile).where(IdentityProfile.video_id == "vid_db")).scalars().all()
            self.assertEqual(len(profiles), 1)
            self.assertEqual(profiles[0].appearance_count, 2)
            links = db.execute(select(IdentityTrackLink)).scalars().all()
            self.assertEqual(len(links), 2)
            self.assertEqual({l.raw_track_id for l in links}, {12, 37})

    def test_14_migration_against_existing_database_preserves_data(self) -> None:
        db_path = self.tmp_dir / "legacy.sqlite"
        conn = sqlite3.connect(str(db_path))
        try:
            conn.execute(
                "CREATE TABLE video_jobs (id VARCHAR(64) PRIMARY KEY, filename VARCHAR(255), original_name VARCHAR(255))"
            )
            conn.execute(
                "CREATE TABLE global_people (id INTEGER PRIMARY KEY AUTOINCREMENT, video_id VARCHAR(64), person_index INTEGER, best_crop_path VARCHAR(255), description TEXT)"
            )
            conn.execute("INSERT INTO video_jobs (id, filename, original_name) VALUES ('vid1', 'a.mp4', 'a.mp4')")
            conn.execute("INSERT INTO global_people (video_id, person_index, best_crop_path) VALUES ('vid1', 1, 'crops/vid1/person_1.jpg')")
            conn.commit()

            with patch.object(migrate_db, "STORAGE_DIR", self.tmp_dir):
                migrate_db.ensure_identity_schema(conn)
                migrate_db.ensure_identity_schema(conn)  # idempotent

            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            self.assertIn("identity_profiles", tables)
            self.assertIn("identity_track_links", tables)
            gp_count = conn.execute("SELECT COUNT(*) FROM global_people").fetchone()[0]
            self.assertEqual(gp_count, 1)
            self.assertEqual(gp_count and conn.execute("SELECT best_crop_path FROM global_people").fetchone()[0], "crops/vid1/person_1.jpg")
            backups = list((self.tmp_dir / "backups").glob("db_*.sqlite"))
            self.assertGreaterEqual(len(backups), 1)
        finally:
            conn.close()

    def test_15_processing_restart_and_recovery_idempotent_persistence_and_embeddings(self) -> None:
        _, factory = self.make_db_session()
        import main

        mgr = IdentityProfileManager("vid_restart")
        _assoc(mgr, _make_segment(1, 12, 0.0, 4.0, body_idx=0, face_idx=1))
        _assoc(mgr, _make_segment(2, 37, 10.0, 14.0, body_idx=0, face_idx=1))
        entries = mgr.to_summary_list()

        archive_dir = self.tmp_dir / "index"
        save_embedding_archive(archive_dir, mgr)
        archive_rel = "identity_embeddings.npz"
        with factory() as db:
            self._seed_video(db, "vid_restart")
            main.persist_identity_profiles_for_video(db, "vid_restart", entries)
            db.commit()
            # Simulate job rerun/restart persistence with updated (completed) list.
            main.persist_identity_profiles_for_video(db, "vid_restart", entries)
            db.commit()
            count_p = len(db.execute(select(IdentityProfile)).scalars().all())
            count_l = len(db.execute(select(IdentityTrackLink)).scalars().all())
            self.assertEqual(count_p, 1)
            self.assertEqual(count_l, 2)

            row = db.execute(select(IdentityProfile)).scalars().first()
            vec = load_embedding_ref(archive_dir, archive_rel, f"{row.identity_key}__face")
            self.assertIsNotNone(vec)
            self.assertAlmostEqual(float(np.linalg.norm(vec)), 1.0, places=4)


class PipelineAndRegressionTests(Stage2TestBase):
    def test_16_existing_body_reid_and_clustering_regression(self) -> None:
        gallery = ReIDGallery(threshold=0.6)
        v = _unit_vec(3, 16)
        pid = gallery.next_id()
        gallery.register(pid, v, now_sec=0.0, track_id=1)
        self.assertEqual(gallery.match(v, now_sec=5.0, exclude_track_id=2), pid)

        # cluster_segments in isolated temp storage; body only, no faces -> unchanged body grouping.
        with patch.object(pipeline, "CROPS_DIR", self.tmp_dir / "crops"), patch.object(pipeline, "STORAGE_DIR", self.tmp_dir):
            cdir = self.tmp_dir / "crops" / "v_body"
            cdir.mkdir(parents=True)
            segs = []
            for i, (tr, en) in enumerate([(0.0, 3.0), (10.0, 14.0), (30.0, 35.0)], start=1):
                seg = PipelineVisitSegment(segment_id=i, raw_track_id=10 + i, entry_sec=tr, exit_sec=en, duration_sec=en - tr)
                rel = f"crops/v_body/segment_{i}.jpg"
                cv2.imwrite(str(self.tmp_dir / rel), np.full((64, 32, 3), 80 + i, dtype=np.uint8))
                seg.best_crop_path = rel
                seg.best_crop_score = 0.5
                seg.reid_embedding = _unit_vec(0, 512)
                seg.clip_embedding = _unit_vec(1, 512)
                segs.append(seg)
            people, seg_lookup, _ = cluster_segments(segs, "v_body", reid_threshold=0.75)
            self.assertEqual(len(people), 1)
            self.assertEqual(people[0].total_dwell_sec, 12.0)
            self.assertTrue(all(s.identity_source == "body_fallback" for s in segs))
            # Identity profiles built alongside body clustering.
            mgr = pipeline.build_identity_profiles(segs, "v_body")
            self.assertGreaterEqual(len(mgr.profiles), 1)

    def test_17_existing_vector_index_and_face_failure_isolation(self) -> None:
        idx_dir = self.tmp_dir / "idx"
        with patch.object(pipeline, "INDEXES_DIR", idx_dir):
            person = pipeline.GlobalPerson(
                person_index=1,
                best_crop_path="",
                reid_embedding=_unit_vec(0, 512),
                clip_embedding=_unit_vec(1, 512),
                description="test",
                total_visits=1,
                total_dwell_sec=5.0,
                first_seen_sec=0.0,
                last_seen_sec=5.0,
                longest_stay_sec=5.0,
                morning=True,
            )
            pipeline.save_vector_index("vid_idx", [person])
            out = idx_dir / "vid_idx"
            self.assertTrue((out / "reid.npy").exists())
            self.assertTrue((out / "clip.npy").exists())
            self.assertTrue((out / "index_meta.json").exists())

        # Corrupt/failed face embedding generation does not break body segment state.
        seg = PipelineVisitSegment(segment_id=5, raw_track_id=9, entry_sec=0, exit_sec=3, duration_sec=3)
        seg.best_crop_path = "crops/x/body.jpg"
        seg.reid_embedding = _unit_vec(2, 512)
        embedder = FaceEmbedder(model_path=self.tmp_dir / "missing_sface.onnx")
        self.assertIsNone(embedder.embed_face(face_crop_bgr=np.zeros((40, 40, 3), dtype=np.uint8)))
        self.assertIsNotNone(seg.reid_embedding)
        self.assertEqual(seg.best_crop_path, "crops/x/body.jpg")


class ApiIdentityTests(Stage2TestBase):
    def test_18_single_video_identity_retrieval_through_api_and_isolation(self) -> None:
        _, factory = self.make_db_session()
        import main

        mgr = IdentityProfileManager("vid_api")
        _assoc(mgr, _make_segment(1, 12, 0.0, 4.0, body_idx=0, face_idx=1))
        _assoc(mgr, _make_segment(2, 37, 10.0, 14.0, body_idx=0, face_idx=1))
        entries = mgr.to_summary_list()
        mgr_other = IdentityProfileManager("vid_api_other")
        _assoc(mgr_other, _make_segment(1, 5, 1.0, 3.0, body_idx=9, face_idx=9))
        other_entries = mgr_other.to_summary_list()

        with factory() as db:
            self._seed_video(db, "vid_api")
            self._seed_video(db, "vid_api_other", "other.mp4")
            rows = main.persist_identity_profiles_for_video(db, "vid_api", entries)
            main.persist_identity_profiles_for_video(db, "vid_api_other", other_entries)
            db.add(GlobalPerson(video_id="vid_api", person_index=1, best_crop_path="crops/vid_api/person_1.jpg", total_visits=1))
            db.commit()
            api_id = rows[entries[0]["identity_key"]].id

        with patch.object(main, "SessionLocal", factory):
            listed = main.list_video_identities("vid_api")
            self.assertEqual(len(listed), 1)
            self.assertEqual(set(listed[0].track_ids), {12, 37})
            self.assertIn(listed[0].identity_source, ("face", "hybrid"))

            detail = main.get_video_identity("vid_api", api_id)
            self.assertEqual(detail.appearance_count, 2)
            self.assertEqual(len(detail.appearances), 2)
            self.assertGreater(detail.total_dwell_sec, 0)

            tracks = main.get_video_identity_tracks("vid_api", api_id)
            self.assertEqual(set(tracks), {12, 37})
            appearances = main.get_video_identity_appearances("vid_api", api_id)
            self.assertEqual(len(appearances), 2)
            self.assertTrue(all(a.match_method for a in appearances))

            # Cross-video access must return 404 (strict video scoping).
            with self.assertRaises(main.HTTPException) as ctx:
                main.get_video_identity("vid_api_other", api_id)
            self.assertEqual(ctx.exception.status_code, 404)
            with self.assertRaises(main.HTTPException) as ctx2:
                main.list_video_identities("does_not_exist")
            self.assertEqual(ctx2.exception.status_code, 404)

        routes = {getattr(r, "path", "") for r in main.app.routes}
        self.assertIn("/api/videos/{video_id}/identities", routes)
        self.assertIn("/api/videos/{video_id}/identities/{identity_id}", routes)


class PipelineTransactionIntegrationTests(Stage2TestBase):
    def test_19_reprocess_transaction_replaces_body_and_identity_rows(self) -> None:
        from types import SimpleNamespace

        import main

        _, factory = self.make_db_session()
        with factory() as db:
            self._seed_video(db, "vid_tx")
            db.add(GlobalPerson(video_id="vid_tx", person_index=1, best_crop_path="crops/vid_tx/person_1.jpg"))
            db.add(VisitSegment(video_id="vid_tx", raw_track_id=1, entry_sec=0, exit_sec=1, duration_sec=1))
            db.commit()

        def fake_result(track_offset: int):
            from pipeline import GlobalPerson as PGlobalPerson

            seg = PipelineVisitSegment(segment_id=10, raw_track_id=track_offset, entry_sec=0.0, exit_sec=5.0, duration_sec=5.0)
            seg.global_person_id = 1
            seg.best_crop_path = "crops/vid_tx/segment_10.jpg"
            person = PGlobalPerson(
                person_index=1,
                best_crop_path="crops/vid_tx/person_1.jpg",
                reid_embedding=_unit_vec(0, 512),
                clip_embedding=_unit_vec(1, 512),
                description="p1",
                total_visits=1,
                total_dwell_sec=5.0,
                first_seen_sec=0.0,
                last_seen_sec=5.0,
                longest_stay_sec=5.0,
                morning=True,
            )
            identity_entry = {
                "identity_key": "vid_tx_id_0001",
                "person_index": 1,
                "identity_source": "face",
                "best_face_crop_path": "crops/vid_tx/faces/segment_10_face.jpg",
                "best_face_quality_score": 0.8,
                "best_body_crop_path": "crops/vid_tx/segment_10.jpg",
                "face_embedding_ref": "faiss_indexes/vid_tx/identity_embeddings.npz#vid_tx_id_0001__face",
                "body_embedding_ref": "",
                "embedding_model": "opencv-sface-2021dec",
                "identity_confidence": 0.8,
                "first_seen_sec": 0.0,
                "last_seen_sec": 5.0,
                "total_dwell_sec": 5.0,
                "appearance_count": 1,
                "track_ids": [track_offset],
                "appearances": [
                    {
                        "segment_id": 10,
                        "raw_track_id": track_offset,
                        "entry_sec": 0.0,
                        "exit_sec": 5.0,
                        "duration_sec": 5.0,
                        "best_crop_path": "crops/vid_tx/segment_10.jpg",
                        "face_crop_path": "crops/vid_tx/faces/segment_10_face.jpg",
                        "match_method": "new_profile",
                        "match_confidence": 0.8,
                        "face_similarity": None,
                        "body_similarity": None,
                    }
                ],
            }
            return {
                "people": [person],
                "segments": [seg],
                "identity_profiles": [identity_entry],
                "fps": 25.0,
                "frame_count": 125,
                "width": 640,
                "height": 360,
                "duration_sec": 5.0,
                "device": "cpu",
                "reid_backend": "test",
            }

        calls = {"n": 0}

        def fake_run_pipeline(**kwargs):
            calls["n"] += 1
            return fake_result(50 + calls["n"])

        with (
            patch.object(main, "SessionLocal", factory),
            patch.object(main, "run_pipeline", side_effect=fake_run_pipeline),
            patch.object(main, "rewrite_staged_index_paths", return_value=None),
            patch.object(main, "remap_index_people", return_value=None),
            patch.object(main, "promote_staged_artifacts", return_value=([], [])),
            patch.object(main, "remove_staged_artifacts", return_value=None),
            patch.object(main, "write_progress", return_value=None),
        ):
            main.process_video_job("vid_tx")
            main.process_video_job("vid_tx")

        with factory() as db:
            job = db.get(VideoJob, "vid_tx")
            self.assertEqual(job.status, "completed")
            self.assertEqual(db.execute(select(GlobalPerson)).scalars().all().__len__(), 1)
            self.assertEqual(len(db.execute(select(VisitSegment)).scalars().all()), 1)
            profs = db.execute(select(IdentityProfile)).scalars().all()
            self.assertEqual(len(profs), 1)
            links = db.execute(select(IdentityTrackLink)).scalars().all()
            self.assertEqual(len(links), 1)
            self.assertEqual(links[0].raw_track_id, 52)
            self.assertIsNotNone(links[0].visit_segment_id)


class BuildFromIndexedVisitsTests(Stage2TestBase):
    def test_20_build_identities_from_existing_visits_without_retracking(self) -> None:
        import main

        _, factory = self.make_db_session()
        idx_dir = self.tmp_dir / "faiss_indexes"
        crops_dir = self.tmp_dir / "crops"
        storage_dir = self.tmp_dir

        # Two segments from one identity (same face vector + body vector) and one different face/body.
        mgr_fixture = IdentityProfileManager("vid_build")
        s_a1 = _make_segment(1, 11, 0.0, 4.0, body_idx=0, face_idx=1)
        s_a2 = _make_segment(2, 42, 12.0, 16.0, body_idx=0, face_idx=1)
        s_b = _make_segment(3, 99, 30.0, 35.0, body_idx=5, face_idx=2)
        for s in (s_a1, s_a2, s_b):
            body_path = storage_dir / s["best_crop_path"]
            body_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(body_path), np.full((256, 128, 3), 90, dtype=np.uint8))
            _assoc(mgr_fixture, s)

        with (
            patch.object(main, "SessionLocal", factory),
            patch.object(pipeline, "INDEXES_DIR", idx_dir),
            patch.object(main, "INDEXES_DIR", idx_dir),
            patch.object(main, "CROPS_DIR", crops_dir),
            patch.object(main, "STORAGE_DIR", storage_dir),
            patch.object(pipeline, "STORAGE_DIR", storage_dir),
        ):
            # Save body vectors into VectorIndex format.
            import json as _json

            (idx_dir / "vid_build").mkdir(parents=True, exist_ok=True)
            np.save(idx_dir / "vid_build" / "reid.npy", np.stack([
                np.zeros(512, dtype=np.float32),
                np.zeros(512, dtype=np.float32),
            ]))
            np.save(idx_dir / "vid_build" / "clip.npy", np.eye(2, 512, dtype=np.float32))
            v0 = np.zeros(512, dtype=np.float32)
            v0[0] = 1.0
            v1 = np.zeros(512, dtype=np.float32)
            v1[5] = 1.0
            np.save(idx_dir / "vid_build" / "reid.npy", np.stack([v0, v1]).astype(np.float32))
            (idx_dir / "vid_build" / "index_meta.json").write_text(_json.dumps({"person_ids": [1, 2]}), encoding="utf-8")

            with factory() as db:
                self._seed_video(db, "vid_build")
                p1 = GlobalPerson(video_id="vid_build", person_index=1, best_crop_path="crops/vid_build/segment_1.jpg")
                p2 = GlobalPerson(video_id="vid_build", person_index=2, best_crop_path="crops/vid_build/segment_3.jpg")
                db.add_all([p1, p2])
                db.flush()
                for seg_dict, gp in ((s_a1, p1), (s_a2, p1), (s_b, p2)):
                    db.add(VisitSegment(
                        video_id="vid_build",
                        global_person_id=gp.id,
                        raw_track_id=seg_dict["raw_track_id"],
                        entry_sec=seg_dict["entry_sec"],
                        exit_sec=seg_dict["exit_sec"],
                        duration_sec=seg_dict["duration_sec"],
                        best_crop_path=seg_dict["best_crop_path"],
                    ))
                db.commit()

            # Mock FaceCaptureRuntime.consider to simulate Stage 1 face capture on sampled source frames.
            with (
                patch("main.FaceCaptureRuntime") as rt_cls,
                patch.object(main, "UPLOADS_DIR", storage_dir / "uploads"),
            ):
                rt = rt_cls.return_value
                face_files: dict[int, str] = {}

                def fake_consider(*, segment, track_id, frame_bgr, frame_idx, frame_sec, person_bbox, face_dir):
                    face_vec = _unit_vec(1 if segment.raw_track_id in (11, 42) else 2, 128)
                    rel = f"crops/vid_build/faces/segment_{segment.segment_id}_face.jpg"
                    face_files[segment.segment_id] = rel
                    segment.face_embedding = face_vec
                    segment.best_face_quality_score = 0.85
                    segment.best_face_crop_path = rel
                    segment.face_available = True

                rt.consider.side_effect = fake_consider
                # Schedule two frames (non-overlapping in time with timeline bbox points) -> timeline from rows exists or empty.
                # Force timeline samples via row.bbox_timeline JSON so video path gate is tested with a real dummy file.
                import json as _json

                with factory() as db:
                    for idx, seg_dict in enumerate((s_a1, s_a2, s_b), start=1):
                        rows_v = db.execute(select(VisitSegment).where(VisitSegment.raw_track_id == seg_dict["raw_track_id"])).scalars().all()
                        for r in rows_v:
                            r.bbox_timeline = _json.dumps([
                                {"frame_idx": idx * 10, "frame_sec": float(idx * 10), "bbox": [10, 10, 90, 200], "conf": 0.9}
                            ])
                    db.commit()
                (storage_dir / "uploads").mkdir(parents=True, exist_ok=True)
                (storage_dir / "uploads" / "clip.mp4").write_bytes(b"dummy")
                with (
                    patch.object(main.cv2, "VideoCapture") as cap_cls,
                    patch.object(main, "EmbeddingExtractor") as ex_cls,
                ):
                    cap_inst = cap_cls.return_value
                    cap_inst.get.return_value = 25.0
                    cap_inst.set.return_value = True
                    cap_inst.grab.return_value = True
                    cap_inst.read.return_value = (True, np.full((480, 640, 3), 120, dtype=np.uint8))
                    ex_cls.return_value.encode_reid.return_value = np.array([1.0] + [0.0] * 511, dtype=np.float32)
                    out = main.build_video_identities("vid_build")
                self.assertEqual(len(out), 2)
                first = [o for o in out if 11 in o.track_ids][0]
                self.assertIn(42, first.track_ids)
                self.assertEqual(first.appearance_count, 2)
                self.assertTrue(first.best_face_crop_url.startswith("/media/"))
                self.assertTrue(first.has_face_embedding)

            # Build endpoint works on an isolated video via direct handler; concurrent processing returns 409.
            with factory() as db:
                job = db.get(VideoJob, "vid_build")
                job.status = "processing"
                db.commit()
            with self.assertRaises(main.HTTPException) as ctx:
                main.build_video_identities("vid_build")
            self.assertEqual(ctx.exception.status_code, 409)

    def test_21_load_embedding_ref_combined_ref_string_support(self) -> None:
        # load_embedding_ref splits combined "rel#key" refs cleanly.
        idx_dir = self.tmp_dir / "faiss_indexes" / "vid_ref"
        mgr = IdentityProfileManager("vid_ref")
        _assoc(mgr, _make_segment(1, 7, 0.0, 4.0, body_idx=0, face_idx=2))
        save_embedding_archive(idx_dir, mgr)
        rel = "faiss_indexes/vid_ref/identity_embeddings.npz"
        from identity import load_profile_embedding

        vec = load_profile_embedding(idx_dir.parent.parent, f"{rel}#{mgr.profiles[0].identity_key}__face")
        self.assertIsNotNone(vec)
        self.assertAlmostEqual(float(np.linalg.norm(vec)), 1.0, places=5)
        self.assertIsNone(load_profile_embedding(idx_dir.parent.parent, ""))


from types import SimpleNamespace  # noqa: E402

if __name__ == "__main__":
    unittest.main()
