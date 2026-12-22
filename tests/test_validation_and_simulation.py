# tests/test_validation_and_simulation.py
"""Unit and scientific regression tests for TransiScope.simulation and TransiScope.validation."""

import unittest

from TransiScope import simulation, validation


class TestValidationAndSimulation(unittest.TestCase):
    def test_hungarian_event_matching_exact_and_gated(self):
        gt = [20.0, 50.0, 80.0]
        pred = [21.0, 49.0, 120.0]  # 2 matches within tol=3, 1 FP (120), 1 FN (80)
        matched, un_gt, un_pred = validation.match_events_hungarian(gt, pred, tolerance_frames=3.0)
        self.assertEqual(len(matched), 2)
        self.assertEqual(un_gt, [2])
        self.assertEqual(un_pred, [2])

    def test_snr_sweep_high_f1_at_snr7(self):
        rows = validation.run_snr_sweep(snrs=(7.0,), n_trials=3, event_shape="biexponential", base_seed=42)
        by_method = {r["method"]: r for r in rows}
        self.assertGreaterEqual(by_method["DoG (Auto-Set)"]["f1_mean"], 0.90)
        self.assertGreaterEqual(by_method["Threshold (MAD-Z)"]["f1_mean"], 0.90)
        self.assertLess(by_method["DoG (Auto-Set)"]["temporal_mae_frames"], 2.0)

    def test_negative_control_low_fpr(self):
        rows = validation.run_negative_control_audit(n_trials=8, base_seed=900)
        by_method = {r["method"]: r for r in rows}
        self.assertGreaterEqual(by_method["Threshold (Otsu + Null Guard)"]["zero_fp_fraction"], 0.95)
        self.assertGreaterEqual(by_method["Scission (PELT)"]["zero_fp_fraction"], 0.95)

    def test_parameter_sensitivity_auto_set_matches_oracle(self):
        sens = validation.run_parameter_sensitivity_grid(snr=6.0, n_rois=5, seed=77)
        self.assertGreaterEqual(sens["global_consensus"]["f1"], 0.85)
        self.assertGreaterEqual(sens["per_roi_adaptive"]["f1"], 0.85)
        self.assertEqual(sens["global_consensus"]["n_active_used"]["n_active_rois_used"], 4)

    def test_motion_validation_tracking_beats_static_raw(self):
        motion = validation.run_motion_validation_benchmark(
            n_frames=100, stage_drift_px=(5.5, -4.5), independent_motion_px=3.5, seed=212
        )
        self.assertLess(motion["registration_mae_px"], 0.6)
        self.assertLess(motion["tracking_mae_px"], 1.2)
        self.assertGreater(motion["tracked_stabilized"]["f1"], motion["static_raw"]["f1"])
        self.assertGreaterEqual(motion["tracked_stabilized"]["f1"], 0.85)


if __name__ == "__main__":
    unittest.main()
