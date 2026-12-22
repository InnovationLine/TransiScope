# tests/test_gui_headless.py
"""Headless GUI and npe2 plugin manifest tests for TransiScope v2.0."""

import os
import tempfile
import unittest
import warnings

import numpy as np

from TransiScope import io_operations, simulation


class TestGUIHeadlessAndManifest(unittest.TestCase):
    def test_npe2_manifest_valid(self):
        import npe2

        manifest_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "TransiScope",
            "napari.yaml",
        )
        manifest = npe2.PluginManifest.from_file(manifest_path)
        self.assertEqual(manifest.name, "TransiScope")
        self.assertGreaterEqual(len(manifest.contributions.widgets), 1)

    def test_gui_end_to_end_synthetic_tiff_workflow(self):
        import napari
        from TransiScope.gui_manager import TransiScopeGUI

        movie = simulation.generate_synthetic_movie(
            n_frames=60,
            height=80,
            width=80,
            fps=10.0,
            n_spots=3,
            events_per_spot=3,
            event_snr=9.0,
            stage_drift_px=(2.5, -2.0),
            seed=55,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tif_path = os.path.join(tmpdir, "synth.tif")
            ok = io_operations.save_to_multitiff(
                np.clip(movie.stack, 0, 65535).astype(np.uint16), tif_path, {"fps": 10.0}
            )
            self.assertTrue(ok)

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                viewer = napari.Viewer(show=False)
                try:
                    gui = TransiScopeGUI(viewer, add_dock=True, use_threading=False)
                    gui.load_media_from_path(tif_path)
                    self.assertIsNotNone(gui.original_stack)
                    self.assertEqual(gui.original_stack.shape, (60, 80, 80))

                    # Editable FPS & frame range
                    gui.fps_input.setValue(20.0)
                    self.assertAlmostEqual(gui.fps, 20.0, places=3)
                    gui.fps_input.setValue(10.0)

                    # Drift stabilization + auto-detect ROIs
                    gui._stabilize_drift_action()
                    self.assertIsNotNone(gui.drift_shifts)
                    gui._auto_detect_rois_action()
                    n_rois = len(gui.roi_manager.get_all_rois())
                    self.assertGreaterEqual(n_rois, 2)

                    # Delete 1 shape in Napari and verify ROI manager syncs cleanly
                    gui.shapes_layer.data = gui.shapes_layer.data[:-1]
                    self.assertEqual(len(gui.roi_manager.get_all_rois()), n_rois - 1)

                    # Run analysis and open both interactive plotting dialogs
                    gui._run_full_analysis()
                    self.assertEqual(len(gui.roi_summary_rows), n_rois - 1)
                    self.assertGreater(len(gui.all_detected_events), 0)

                    gui._show_traces_action()
                    gui._show_summary_plot_action()
                    for dlg in list(gui._open_dialogs):
                        dlg.close()

                    # Revert stabilization
                    gui._revert_drift_action()
                    self.assertIsNone(gui.drift_shifts)
                finally:
                    viewer.close()

            bad_warns = [
                w
                for w in caught
                if "TransiScope" in str(w.filename)
                or "style_encoding" in str(w.filename)
                or "qt_viewer" in str(w.message)
                or "binary_dilation" in str(w.message)
            ]
            self.assertEqual(
                len(bad_warns),
                0,
                f"Unexpected TransiScope/Napari warnings: {[str(w.message) for w in bad_warns]}",
            )


if __name__ == "__main__":
    unittest.main()
