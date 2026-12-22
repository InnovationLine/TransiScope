# tests/test_io_operations.py
"""Unit tests for TransiScope.io_operations and TransiScope.utilities."""

import csv
import json
import os
import tempfile
import unittest

import cv2
import numpy as np

from TransiScope import analysis_processor, io_operations, utilities


class TestIOOperationsAndUtilities(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.out_dir = self.tmpdir.name

    def tearDown(self):
        self.tmpdir.cleanup()

    def _write_test_avi(self, filename: str, n_frames: int = 12, h: int = 32, w: int = 32, fps: float = 10.0) -> str:
        path = os.path.join(self.out_dir, filename)
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
        self.assertTrue(writer.isOpened(), "OpenCV VideoWriter failed to open.")
        for t in range(n_frames):
            frame = np.full((h, w, 3), int(30 + t * 10), dtype=np.uint8)
            writer.write(frame)
        writer.release()
        return path

    def test_load_video_single_pass_greyscale_and_bgr(self):
        avi_path = self._write_test_avi("tiny.avi", n_frames=10, h=24, w=28, fps=12.0)

        stack, meta = io_operations.load_video(avi_path, as_greyscale=True)
        self.assertIsNotNone(stack)
        self.assertEqual(stack.shape, (10, 24, 28))
        self.assertEqual(stack.dtype, np.uint8)
        self.assertAlmostEqual(meta["fps"], 12.0, places=1)
        self.assertEqual(meta["frame_count"], 10)

        # Backward-compatible load_avi
        frames, meta_legacy = io_operations.load_avi(avi_path)
        self.assertIsInstance(frames, list)
        self.assertEqual(len(frames), 10)
        self.assertEqual(meta_legacy["frame_count"], 10)

    def test_convert_to_greyscale_stack(self):
        f1 = np.random.randint(0, 255, (10, 12, 3), dtype=np.uint8)
        f2 = np.random.randint(0, 255, (10, 12, 3), dtype=np.uint8)
        grey = io_operations.convert_to_greyscale_stack([f1, f2])
        self.assertEqual(grey.shape, (2, 10, 12))
        self.assertEqual(grey.dtype, np.uint8)

        single_grey = np.random.randint(0, 255, (10, 12), dtype=np.uint8)
        self.assertEqual(io_operations.convert_to_greyscale_stack([single_grey]).shape, (1, 10, 12))
        self.assertIsNone(io_operations.convert_to_greyscale_stack([]))

    def test_save_and_load_multitiff_lazy(self):
        stack = np.random.randint(0, 255, (8, 20, 24), dtype=np.uint8)
        tif_path = os.path.join(self.out_dir, "stack.tif")
        ok = io_operations.save_to_multitiff(stack, tif_path, {"fps": 15.0})
        self.assertTrue(ok)
        self.assertTrue(os.path.exists(tif_path))

        loaded, meta = io_operations.load_multitiff_stack(tif_path, lazy=True)
        self.assertEqual(loaded.shape, (8, 20, 24))
        self.assertAlmostEqual(meta["fps"], 15.0, places=2)
        np.testing.assert_array_equal(np.asarray(loaded), stack)

        # Unified load_greyscale_stack entry point
        loaded2, meta2 = io_operations.load_greyscale_stack(tif_path, lazy=False)
        self.assertEqual(loaded2.shape, (8, 20, 24))
        self.assertAlmostEqual(meta2["fps"], 15.0, places=2)

        self.assertFalse(io_operations.save_to_multitiff(None, tif_path))

    def test_export_events_roi_summary_traces_and_metadata(self):
        ev_csv = os.path.join(self.out_dir, "events.csv")
        headers = ["ROI_ID", "Event_Type", "Start_Frame", "End_Frame", "Duration_s"]
        table = [["1", "DoG", "10", "15", "0.500"]]
        self.assertTrue(
            io_operations.export_results_to_csv(ev_csv, headers, table, "2026-12-19 12:00:00")
        )
        with open(ev_csv, "r", encoding="utf-8-sig") as fh:
            lines = [row for row in csv.reader(fh)]
        self.assertEqual(lines[1], headers)
        self.assertEqual(lines[2][0], "1")

        # ROI summary guarantees 0-event negative-control ROI rows are preserved
        summary_rows = [
            {"roi_id": 1, "filtered_event_count": 1, "norm_rate_events_per_s_um2": 0.125},
            {"roi_id": 2, "filtered_event_count": 0, "norm_rate_events_per_s_um2": 0.0},
        ]
        sum_csv = os.path.join(self.out_dir, "roi_summary.csv")
        self.assertTrue(
            io_operations.export_roi_summary_to_csv(sum_csv, summary_rows, "2026-12-19 12:00:00")
        )
        with open(sum_csv, "r", encoding="utf-8-sig") as fh:
            s_lines = list(csv.reader(fh))
        self.assertEqual(len(s_lines), 4)  # timestamp + header + 2 ROIs
        self.assertEqual(s_lines[3][0], "2")

        # Traces export
        traces_csv = os.path.join(self.out_dir, "traces.csv")
        time_s = np.array([0.0, 0.1, 0.2])
        traces_dict = {
            1: {
                "raw": np.array([100.0, 110.0, 102.0]),
                "bg": np.array([20.0, 20.0, 20.0]),
                "F0": np.array([80.0, 80.0, 80.0]),
                "dFF0": np.array([0.0, 0.125, 0.025]),
            }
        }
        self.assertTrue(io_operations.export_traces_to_csv(traces_csv, time_s, traces_dict))
        self.assertTrue(os.path.exists(traces_csv))

        # Run metadata JSON export
        meta_json = os.path.join(self.out_dir, "run_meta.json")
        self.assertTrue(
            io_operations.export_run_metadata_json(meta_json, {"version": "2.0.0", "fps": 10.0})
        )
        with open(meta_json, "r", encoding="utf-8") as fh:
            loaded_meta = json.load(fh)
        self.assertEqual(loaded_meta["version"], "2.0.0")

    def test_poisson_uncertainty_and_group_summary_and_logging(self):
        # N = 0 exact Garwood upper bound > 0, lower bound == 0
        z_stats = utilities.poisson_rate_uncertainty(0, observation_duration_seconds=1.0, roi_area_sq_um=1.0)
        self.assertEqual(z_stats["rate"], 0.0)
        self.assertEqual(z_stats["ci_lower"], 0.0)
        self.assertGreater(z_stats["ci_upper"], 3.5)

        # N = 10 check SE = sqrt(10) / (1.0 * 1.0)
        p_stats = utilities.poisson_rate_uncertainty(10, observation_duration_seconds=1.0, roi_area_sq_um=1.0)
        self.assertAlmostEqual(p_stats["rate"], 10.0, places=5)
        self.assertAlmostEqual(p_stats["poisson_se"], np.sqrt(10.0), places=5)
        self.assertLess(p_stats["ci_lower"], p_stats["rate"])
        self.assertGreater(p_stats["ci_upper"], p_stats["rate"])

        grp = utilities.summarize_group_rates([4.0, 6.0, 8.0, 10.0])
        self.assertAlmostEqual(grp["mean"], 7.0, places=5)
        self.assertEqual(grp["n"], 4)
        self.assertGreater(grp["sd"], 0.0)
        self.assertAlmostEqual(grp["sem"], grp["sd"] / 2.0, places=5)

        # Idempotent logging should not add duplicate handlers
        l1 = utilities.setup_logging()
        n_handlers_1 = len(l1.handlers)
        l2 = utilities.setup_logging()
        self.assertEqual(len(l2.handlers), n_handlers_1)


if __name__ == "__main__":
    unittest.main()
