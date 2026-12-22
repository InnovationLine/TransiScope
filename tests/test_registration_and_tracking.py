# tests/test_registration_and_tracking.py
"""Unit tests for TransiScope.registration and TransiScope.tracking."""

import os
import tempfile
import unittest

import numpy as np

from TransiScope import registration, simulation, tracking


class TestRegistrationAndTracking(unittest.TestCase):
    def test_subpixel_drift_stabilization_accuracy(self):
        movie = simulation.generate_synthetic_movie(
            n_frames=40,
            height=96,
            width=96,
            n_spots=4,
            events_per_spot=2,
            stage_drift_px=(4.5, -3.5),
            independent_motion_px=0.0,
            readout_noise=2.0,
            seed=101,
        )
        stab, shifts, summary = registration.stabilize_stack(
            movie.stack, reference_mode="frame", reference_frame=0, upsample_factor=10
        )
        self.assertEqual(stab.shape, movie.stack.shape)
        self.assertEqual(shifts.shape, (40, 2))
        self.assertIn("max_shift_px", summary)

        # Estimated motion = -correction_shift
        err = np.hypot(-shifts[:, 0] - movie.true_shifts[:, 0], -shifts[:, 1] - movie.true_shifts[:, 1])
        self.assertLess(float(np.mean(err)), 0.45)

        # CSV export
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "shifts.csv")
            self.assertTrue(registration.export_shifts_to_csv(csv_path, shifts, fps=10.0, pixel_size_um=0.16))
            self.assertTrue(os.path.exists(csv_path))

    def test_dog_filter_2d_nearest_border_no_artifact(self):
        # Uniform bright image must have ~0 DoG response even at the image borders
        uniform = np.full((40, 40), 150.0, dtype=np.float32)
        dog = tracking.dog_filter_2d(uniform, sigma1=1.2, sigma2=3.0, mode="nearest")
        self.assertLess(float(np.max(np.abs(dog))), 1e-4)

    def test_detect_active_rois_and_background_placement(self):
        movie = simulation.generate_synthetic_movie(
            n_frames=80,
            height=112,
            width=112,
            n_spots=4,
            events_per_spot=4,
            event_snr=9.0,
            stage_drift_px=(0.0, 0.0),
            seed=202,
        )
        rois = tracking.detect_active_rois(
            movie.stack,
            method="activity_map",
            threshold_sigma=3.5,
            max_rois=10,
            include_background_roi=True,
        )
        active = [r for r in rois if not r.get("is_background", False)]
        bgs = [r for r in rois if r.get("is_background", False)]
        self.assertGreaterEqual(len(active), 3)
        self.assertEqual(len(bgs), 1)

        # Check at least 3 of the 4 true spots are located within 4 px
        true_pts = list(movie.spot_base_positions.values())
        matched = 0
        for ty, tx in true_pts:
            if any(np.hypot(r["center_y"] - ty, r["center_x"] - tx) <= 4.0 for r in active):
                matched += 1
        self.assertGreaterEqual(matched, 3)

    def test_hungarian_spot_tracking_and_existing_roi_tracking(self):
        movie = simulation.generate_synthetic_movie(
            n_frames=50,
            height=96,
            width=96,
            n_spots=3,
            events_per_spot=2,
            event_snr=8.0,
            stage_drift_px=(0.0, 0.0),
            independent_motion_px=5.0,
            readout_noise=2.0,
            seed=303,
        )
        # Track existing ROIs anchored at frame 0 (step per frame is ~0.1 px, so radius=3 px)
        trajs = tracking.track_existing_rois(
            movie.stack,
            roi_centers=movie.spot_base_positions,
            reference_frame=0,
            search_radius_px=3.0,
        )
        self.assertEqual(len(trajs), 3)
        for sid, traj in trajs.items():
            self.assertEqual(traj.shape, (50, 2))
            true_traj = movie.spot_trajectories[sid]
            mae = float(np.mean(np.hypot(traj[:, 0] - true_traj[:, 0], traj[:, 1] - true_traj[:, 1])))
            self.assertLess(mae, 1.5)

        # Full automatic Hungarian spot tracking + Napari Tracks array formatting
        auto_tracks = tracking.track_spots_across_frames(
            movie.stack, threshold_sigma=3.0, max_displacement_px=6.0, min_track_length=10
        )
        self.assertGreaterEqual(len(auto_tracks), 2)
        napari_arr = tracking.tracks_to_napari_array(
            {tr["track_id"]: tr["full_coords"] for tr in auto_tracks}
        )
        self.assertEqual(napari_arr.ndim, 2)
        self.assertEqual(napari_arr.shape[1], 4)


if __name__ == "__main__":
    unittest.main()
