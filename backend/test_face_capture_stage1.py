from __future__ import annotations

import os
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

from pipeline import FaceCaptureRuntime, VisitSegment
from tracking import BestFaceSelector, BestShotSelector, FaceCandidate, FaceQualityAssessor

def _solid_face_image(sharp: bool = True, size: int = 120) -> np.ndarray:
    img = np.full((size, size, 3), 180, dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (100, 100), (90, 90, 90), 2)
    cv2.circle(img, (40, 45), 5, (20, 20, 20), -1)
    cv2.circle(img, (80, 45), 5, (20, 20, 20), -1)
    cv2.ellipse(img, (60, 75), (18, 10), 0, 0, 180, (30, 30, 30), 2)
    if not sharp:
        img = cv2.GaussianBlur(img, (31, 31), 0)
    return img


def _assessor() -> FaceQualityAssessor:
    return FaceQualityAssessor(
        min_confidence=0.6,
        min_width_px=40,
        min_height_px=40,
        min_sharpness=45.0,
        min_quality_score=0.45,
    )


class FaceCaptureStage1Tests(unittest.TestCase):
    def test_no_face_detected_leaves_body_fallback(self) -> None:
        with self.subTest():
            import tempfile
            with tempfile.TemporaryDirectory() as td:
                tmp_path = Path(td)
                selector = BestFaceSelector(interval_frames=1, min_quality_delta=0.01)
                saved, record, assessment = selector.consider(
                    key=1, frame=_solid_face_image(), frame_idx=0, frame_sec=0.0,
                    person_bbox=[0, 0, 120, 120], candidates=[], assessor=_assessor(), path=tmp_path / "face.jpg",
                )
                self.assertFalse(saved)
                self.assertIsNone(record)
                self.assertIsNone(assessment)
                seg = VisitSegment(segment_id=1)
                self.assertEqual(seg.identity_source, "body_fallback")
                self.assertFalse(seg.face_available)

    def test_clear_face_detected_is_accepted_and_saved(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            selector = BestFaceSelector(interval_frames=1, min_quality_delta=0.01)
            face = FaceCandidate(bbox=[20, 20, 100, 100], confidence=0.95, landmarks=None)
            saved, record, assessment = selector.consider(
                key=7, frame=_solid_face_image(sharp=True), frame_idx=10, frame_sec=0.4,
                person_bbox=[0, 0, 120, 120], candidates=[face], assessor=_assessor(), path=tmp_path / "face.jpg",
            )
            self.assertTrue(saved)
            self.assertIsNotNone(assessment)
            self.assertTrue(assessment.accepted)
            self.assertIsNotNone(record)
            self.assertEqual(record["identity_source"], "face")
            self.assertTrue(record["face_available"])
            self.assertGreaterEqual(record["best_face_quality_score"], 0.0)
            self.assertLessEqual(record["best_face_quality_score"], 1.0)
            self.assertTrue((tmp_path / "face.jpg").exists())

    def test_low_confidence_face_rejected(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            selector = BestFaceSelector(interval_frames=1)
            face = FaceCandidate(bbox=[20, 20, 100, 100], confidence=0.2)
            saved, record, assessment = selector.consider(
                key=1, frame=_solid_face_image(), frame_idx=0, frame_sec=0.0,
                person_bbox=[0, 0, 120, 120], candidates=[face], assessor=_assessor(), path=tmp_path / "face.jpg",
            )
            self.assertFalse(saved)
            self.assertIsNone(record)
            self.assertIsNotNone(assessment)
            self.assertFalse(assessment.accepted)
            self.assertIn("low_confidence", assessment.reasons)

    def test_face_below_min_resolution_rejected(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            selector = BestFaceSelector(interval_frames=1)
            face = FaceCandidate(bbox=[50, 50, 70, 70], confidence=0.95)
            saved, _record, assessment = selector.consider(
                key=1, frame=_solid_face_image(), frame_idx=0, frame_sec=0.0,
                person_bbox=[0, 0, 120, 120], candidates=[face], assessor=_assessor(), path=tmp_path / "face.jpg",
            )
            self.assertFalse(saved)
            self.assertIsNotNone(assessment)
            self.assertTrue(assessment.width_px < 40 or assessment.height_px < 40)
            self.assertTrue("too_small" in assessment.reasons or "blurry" in assessment.reasons)

    def test_blurred_face_rejected(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            selector = BestFaceSelector(interval_frames=1)
            face = FaceCandidate(bbox=[10, 10, 110, 110], confidence=0.95)
            saved, _record, assessment = selector.consider(
                key=1, frame=_solid_face_image(sharp=False), frame_idx=0, frame_sec=0.0,
                person_bbox=[0, 0, 120, 120], candidates=[face], assessor=_assessor(), path=tmp_path / "face.jpg",
            )
            self.assertFalse(saved)
            self.assertIsNotNone(assessment)
            self.assertIn("blurry", assessment.reasons)

    def test_unsupported_pose_evaluation_handled_safely(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            selector = BestFaceSelector(interval_frames=1)
            face = FaceCandidate(bbox=[20, 20, 100, 100], confidence=0.95, landmarks=None)
            saved, record, assessment = selector.consider(
                key=1, frame=_solid_face_image(sharp=True), frame_idx=0, frame_sec=0.0,
                person_bbox=[0, 0, 120, 120], candidates=[face], assessor=_assessor(), path=tmp_path / "face.jpg",
            )
            self.assertIsNotNone(assessment)
            self.assertIsNone(assessment.frontal_proxy)
            self.assertTrue(saved)
            self.assertIsNotNone(record)

    def test_better_face_replaces_existing_face(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            selector = BestFaceSelector(interval_frames=1, min_quality_delta=0.01)
            frame = _solid_face_image(sharp=True)
            weaker = FaceCandidate(bbox=[20, 20, 100, 100], confidence=0.70)
            better = FaceCandidate(bbox=[15, 15, 105, 105], confidence=0.99)
            path = tmp_path / "face.jpg"
            saved1, rec1, _ = selector.consider(1, frame, 0, 0.0, [0, 0, 120, 120], [weaker], _assessor(), path)
            self.assertTrue(saved1)
            self.assertIsNotNone(rec1)
            first_score = rec1["best_face_quality_score"]
            saved2, rec2, _ = selector.consider(1, frame, 1, 0.04, [0, 0, 120, 120], [better], _assessor(), path)
            self.assertTrue(saved2)
            self.assertIsNotNone(rec2)
            self.assertGreater(rec2["best_face_quality_score"], first_score)

    def test_lower_quality_face_does_not_replace_existing_face(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            selector = BestFaceSelector(interval_frames=1, min_quality_delta=0.01)
            frame = _solid_face_image(sharp=True)
            better = FaceCandidate(bbox=[15, 15, 105, 105], confidence=0.99)
            weaker = FaceCandidate(bbox=[20, 20, 100, 100], confidence=0.70)
            path = tmp_path / "face.jpg"
            saved1, rec1, _ = selector.consider(1, frame, 0, 0.0, [0, 0, 120, 120], [better], _assessor(), path)
            mtime1 = os.path.getmtime(path)
            time.sleep(0.01)
            saved2, rec2, _ = selector.consider(1, frame, 1, 0.04, [0, 0, 120, 120], [weaker], _assessor(), path)
            self.assertTrue(saved1)
            self.assertFalse(saved2)
            self.assertIsNotNone(rec1)
            self.assertIsNotNone(rec2)
            self.assertEqual(rec2["best_face_quality_score"], rec1["best_face_quality_score"])
            self.assertEqual(os.path.getmtime(path), mtime1)

    def test_duplicate_crop_suppression_when_quality_not_better(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            selector = BestFaceSelector(interval_frames=1, min_quality_delta=0.01)
            frame = _solid_face_image(sharp=True)
            cand = FaceCandidate(bbox=[20, 20, 100, 100], confidence=0.90)
            path = tmp_path / "face.jpg"
            saved1, _, _ = selector.consider(1, frame, 0, 0.0, [0, 0, 120, 120], [cand], _assessor(), path)
            mtime1 = os.path.getmtime(path)
            time.sleep(0.01)
            saved2, _, _ = selector.consider(1, frame, 1, 0.04, [0, 0, 120, 120], [cand], _assessor(), path)
            self.assertTrue(saved1)
            self.assertFalse(saved2)
            self.assertEqual(os.path.getmtime(path), mtime1)

    def test_face_processing_failure_does_not_interrupt_tracking(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            runtime = FaceCaptureRuntime()
            runtime.enabled = True

            def boom(*args, **kwargs):
                raise RuntimeError("detector exploded")

            runtime.detect = boom  # type: ignore[assignment]
            seg = VisitSegment(segment_id=99)
            runtime.consider(
                segment=seg, track_id=5, frame_bgr=_solid_face_image(), frame_idx=10,
                frame_sec=0.4, person_bbox=[0, 0, 120, 120], face_dir=tmp_path,
            )
            self.assertEqual(seg.identity_source, "body_fallback")
            self.assertFalse(seg.face_available)
            self.assertEqual(seg.best_crop_path, "")

    def test_body_crop_and_embeddings_remain_unchanged(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            selector = BestShotSelector(interval_frames=1)
            frame = np.zeros((200, 100, 3), dtype=np.uint8)
            frame[:] = (10, 20, 30)
            path = tmp_path / "segment_1.jpg"
            saved, score, conf = selector.consider(
                key=1, frame=frame, bbox=[10, 10, 60, 180], conf=0.9, frame_idx=0, path=path,
            )
            self.assertTrue(saved)
            self.assertGreater(score, 0)
            self.assertEqual(conf, 0.9)
            self.assertTrue(path.exists())
            img = cv2.imread(str(path))
            self.assertIsNotNone(img)
            self.assertEqual(img.shape[1], 128)
            self.assertEqual(img.shape[0], 256)

    def test_existing_tracking_components_still_operational(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            seg = VisitSegment(segment_id=1, raw_track_id=2, entry_sec=1.0, exit_sec=2.0, duration_sec=1.0)
            seg.best_crop_path = "crops/v1/segment_1.jpg"
            seg.best_crop_conf = 0.8
            seg.best_crop_score = 0.5
            seg.reid_embedding = np.ones(4, dtype=np.float32)
            seg.clip_embedding = np.ones(4, dtype=np.float32)
            self.assertEqual(seg.best_crop_path, "crops/v1/segment_1.jpg")
            self.assertEqual(seg.reid_embedding.shape, (4,))
            self.assertEqual(seg.identity_source, "body_fallback")

            selector = BestShotSelector(interval_frames=1)
            frame = np.full((120, 80, 3), 120, dtype=np.uint8)
            saved, score, _ = selector.consider(99, frame, [5, 5, 70, 110], 0.8, 0, tmp_path / "body.jpg")
            self.assertTrue(saved)
            self.assertGreater(score, 0)


if __name__ == "__main__":
    unittest.main()
