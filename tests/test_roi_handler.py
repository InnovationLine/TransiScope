# tests/test_roi_handler.py
"""Unit tests for TransiScope.roi_handler (vectorized traces, tracking, Shapes sync, CSV)."""

import os
import tempfile
import unittest

import numpy as np

from TransiScope import roi_handler, tracking


class TestROIHandler(unittest.TestCase):
    def _make_stack(self, t: int = 60, h: int = 64, w: int = 64) -> np.ndarray:
        rng = np.random.default_rng(7)
        stack = rng.normal(50.0, 1.0, size=(t, h, w)).astype(np.float32)
        # Add a bright circular spot at (30, 30) that flashes at t=20 and t=40
        yy, xx = np.mgrid[0:h, 0:w]
        spot_mask = ((yy - 30) ** 2 + (xx - 30) ** 2) <= 9
        stack[:, spot_mask] += 30.0
        stack[19:23, spot_mask] += 40.0
        stack[39:43, spot_mask] += 40.0
        return stack

    def test_vectorized_static_and_local_bg_trace_extraction(self):
        stack = self._make_stack()
        mgr = roi_handler.ROIManager(stack.shape)
        poly = tracking.make_circle_polygon(30.0, 30.0, radius_px=3.0, image_shape_hw=(64, 64))
        roi = mgr.add_roi(poly)
        self.assertIsNotNone(roi)
        self.assertGreater(roi.area_pixels, 15.0)

        bundle = roi.extract_traces(stack, fps=10.0, use_local_background=True, baseline_window_s=2.0)
        self.assertIsNotNone(bundle)
        for key in ("time_s", "raw", "bg", "corrected", "F0", "dF", "dFF0"):
            self.assertIn(key, bundle)
            self.assertEqual(len(bundle[key]), 60)

        # Background annulus should be near 50, raw basal near 80, flash peak dFF0 > 0.5
        self.assertAlmostEqual(float(np.median(bundle["bg"])), 50.0, delta=2.0)
        self.assertAlmostEqual(float(np.median(bundle["raw"])), 80.0, delta=3.0)
        self.assertGreater(float(np.max(bundle["dFF0"])), 0.5)

    def test_tracked_roi_follows_moving_spot(self):
        t, h, w = 40, 64, 64
        stack = np.full((t, h, w), 20.0, dtype=np.float32)
        yy, xx = np.mgrid[0:h, 0:w]
        traj = np.column_stack([20.0 + 0.5 * np.arange(t), 20.0 + 0.5 * np.arange(t)])
        for i in range(t):
            cy, cx = traj[i]
            stack[i, ((yy - cy) ** 2 + (xx - cx) ** 2) <= 9] = 100.0

        mgr = roi_handler.ROIManager(stack.shape)
        poly = tracking.make_circle_polygon(20.0, 20.0, radius_px=3.0, image_shape_hw=(h, w))
        roi = mgr.add_roi(poly)

        static_trace = roi.get_mean_intensity_trace(stack)
        self.assertLess(float(static_trace[-1]), 30.0)  # spot drifted out of static ROI

        roi.set_trajectory(traj)
        self.assertTrue(roi.is_tracked)
        tracked_trace = roi.get_mean_intensity_trace(stack)
        self.assertGreater(float(tracked_trace[-1]), 90.0)  # tracked ROI stays locked on spot

    def test_bidirectional_shapes_sync_add_edit_delete(self):
        mgr = roi_handler.ROIManager((20, 64, 64))
        p1 = tracking.make_circle_polygon(15.0, 15.0, radius_px=3.0, image_shape_hw=(64, 64))
        p2 = tracking.make_circle_polygon(45.0, 45.0, radius_px=3.0, image_shape_hw=(64, 64))
        p3 = tracking.make_circle_polygon(30.0, 45.0, radius_px=3.0, image_shape_hw=(64, 64))

        # Initial draw of 2 shapes
        added1, deleted1, mod1 = mgr.sync_with_shapes_data([p1, p2], existing_roi_ids=[None, None])
        self.assertEqual(len(added1), 2)
        self.assertEqual(deleted1, [])
        self.assertEqual([r.id for r in mgr.get_all_rois()], [1, 2])

        # Edit ROI 1 vertices & add ROI 3
        p1_moved = p1 + np.array([2.0, 2.0])
        added2, deleted2, mod2 = mgr.sync_with_shapes_data([p1_moved, p2, p3], existing_roi_ids=[1, 2, None])
        self.assertEqual([r.id for r in mod2], [1])
        self.assertEqual([r.id for r in added2], [3])
        self.assertEqual([r.id for r in mgr.get_all_rois()], [1, 2, 3])

        # Delete ROI 2 — ROI 1 and ROI 3 keep their original IDs!
        added3, deleted3, mod3 = mgr.sync_with_shapes_data([p1_moved, p3], existing_roi_ids=[1, 3])
        self.assertEqual(deleted3, [2])
        self.assertEqual([r.id for r in mgr.get_all_rois()], [1, 3])

    def test_roi_csv_round_trip(self):
        mgr = roi_handler.ROIManager((10, 64, 64))
        p1 = tracking.make_circle_polygon(20.0, 25.0, radius_px=4.0, image_shape_hw=(64, 64))
        p2 = tracking.make_circle_polygon(40.0, 45.0, radius_px=4.0, image_shape_hw=(64, 64))
        mgr.add_roi(p1, roi_id=1, is_background=False)
        mgr.add_roi(p2, roi_id=2, is_background=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "rois.csv")
            self.assertTrue(mgr.export_rois_to_csv(csv_path))

            mgr2 = roi_handler.ROIManager((10, 64, 64))
            loaded = mgr2.import_rois_from_csv(csv_path)
            self.assertEqual(len(loaded), 2)
            self.assertEqual([r.id for r in mgr2.get_all_rois()], [1, 2])
            self.assertTrue(mgr2.get_roi(2).is_background)


if __name__ == "__main__":
    unittest.main()
