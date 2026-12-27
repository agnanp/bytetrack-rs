"""Unit tests for bytetrack_rs Python bindings."""

import unittest

import numpy as np
from bytetrack_rs import BYTETracker


class TestByteTrackPythonBindings(unittest.TestCase):
    def test_contiguous_float32_and_float64(self) -> None:
        for dtype in (np.float32, np.float64):
            tracker = BYTETracker()
            dets1 = np.array([[100.0, 120.0, 180.0, 260.0, 0.91]], dtype=dtype)
            tracks1 = tracker.update(dets1)
            self.assertEqual(len(tracks1), 1)
            self.assertEqual(tracks1[0].track_id, 1)
            self.assertTrue(tracks1[0].is_activated)
            self.assertEqual(tracks1[0].frame_id, 1)

            dets2 = np.array([[105.0, 120.0, 185.0, 260.0, 0.88]], dtype=dtype)
            tracks2 = tracker.update(dets2)
            self.assertEqual(len(tracks2), 1)
            self.assertEqual(tracks2[0].track_id, 1)
            self.assertEqual(tracks2[0].frame_id, 2)

    def test_strided_non_contiguous_slice(self) -> None:
        raw = np.array(
            [
                [10.0, 20.0, 50.0, 80.0, 0.9],
                [999.0, 999.0, 1010.0, 1010.0, 0.95],
                [200.0, 100.0, 260.0, 180.0, 0.85],
                [888.0, 888.0, 900.0, 900.0, 0.92],
            ],
            dtype=np.float32,
        )
        strided = raw[::2]
        self.assertFalse(strided.flags["C_CONTIGUOUS"])

        tracker = BYTETracker()
        tracks = tracker.update(strided)
        self.assertEqual(len(tracks), 2)
        self.assertEqual([t.track_id for t in tracks], [1, 2])

    def test_empty_detections(self) -> None:
        tracker = BYTETracker()
        empty = np.empty((0, 5), dtype=np.float32)
        self.assertEqual(tracker.update(empty), [])

    def test_invalid_shape_and_dtype_raise_value_error(self) -> None:
        tracker = BYTETracker()
        with self.assertRaises(ValueError):
            tracker.update(np.zeros((2, 4), dtype=np.float32))
        with self.assertRaises(ValueError):
            tracker.update(np.zeros((5,), dtype=np.float64))
        with self.assertRaises(ValueError):
            tracker.update(np.zeros((2, 5), dtype=np.int32))

    def test_img_info_and_img_size_rescaling(self) -> None:
        tracker = BYTETracker()
        # img_info=(1000, 2000), img_size=(500, 1000) -> scale = 0.5 -> boxes doubled
        dets = np.array([[50.0, 60.0, 100.0, 160.0, 0.9]], dtype=np.float64)
        tracks = tracker.update(dets, img_info=(1000.0, 2000.0), img_size=(500.0, 1000.0))
        self.assertEqual(len(tracks), 1)
        x1, y1, x2, y2 = tracks[0].tlbr
        self.assertAlmostEqual(x1, 100.0, places=5)
        self.assertAlmostEqual(y1, 120.0, places=5)
        self.assertAlmostEqual(x2, 200.0, places=5)
        self.assertAlmostEqual(y2, 320.0, places=5)

    def test_invalid_constructor_thresholds_raise_value_error(self) -> None:
        for bad in (float("nan"), float("inf"), -0.1, 1.5):
            with self.assertRaises(ValueError):
                BYTETracker(track_thresh=bad)
            with self.assertRaises(ValueError):
                BYTETracker(match_thresh=bad)


if __name__ == "__main__":
    unittest.main()
