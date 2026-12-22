# tests/test_analysis_processor.py
"""Unit tests for TransiScope.analysis_processor (DoG, Otsu/MAD-Z, PELT Scission, NMS, IEI)."""

import unittest

import numpy as np

from TransiScope import analysis_processor, simulation


class TestAnalysisProcessor(unittest.TestCase):
    def test_dog_nearest_padding_no_edge_artifact(self):
        # Constant high baseline (1000) with zero events must yield 0 detections
        # (mode='reflect'/'constant' could trigger false edge spikes on tilted/bright edges)
        t = np.arange(150, dtype=np.float64)
        trace = 1000.0 - 0.1 * t
        dog = analysis_processor.compute_dog_signal(trace, sigma1=1.5, sigma2=4.5, mode="nearest")
        self.assertLess(float(np.max(np.abs(dog[:5]))), 0.5)
        events = analysis_processor.detect_events_dog(trace, fps=10.0, roi_id=1, sigma1=1.5, sigma2=4.5, min_prominence=1.0)
        self.assertEqual(len(events), 0)

    def test_dog_auto_set_per_roi_and_consensus(self):
        active_traces = []
        for i in range(4):
            sim = simulation.generate_synthetic_trace(
                n_frames=300, fps=10.0, n_events=6, snr=8.0, event_shape="gaussian", width_frames=4.0, seed=10 + i
            )
            active_traces.append(sim.trace - sim.baseline)

        bg_sim = simulation.generate_synthetic_trace(
            n_frames=300, fps=10.0, n_events=0, snr=0.0, seed=999
        )
        bg_trace = bg_sim.trace - bg_sim.baseline

        # Pure noise background ROI should return None (universal Donoho-Johnstone noise guard)
        self.assertIsNone(analysis_processor.estimate_dog_params_from_trace(bg_trace))

        # Active trace should return valid (sigma1, sigma2, prom)
        est = analysis_processor.estimate_dog_params_from_trace(active_traces[0])
        self.assertIsNotNone(est)
        s1, s2, prom = est
        self.assertGreater(s2, s1)
        self.assertGreater(prom, 0.0)

        # Global consensus across 4 active + 1 BG should pool ONLY the 4 active ROIs
        cons = analysis_processor.estimate_dog_params_consensus(active_traces + [bg_trace])
        self.assertIsNotNone(cons)
        c_s1, c_s2, c_prom, info = cons
        self.assertEqual(info["n_input_rois"], 5)
        self.assertEqual(info["n_active_rois_used"], 4)
        self.assertGreater(c_s2, c_s1)

    def test_threshold_otsu_null_guard_and_max_duration(self):
        # Pure noise -> Otsu null guard MUST yield 0 events
        rng = np.random.default_rng(123)
        noise = rng.normal(0.0, 1.0, size=300)
        self.assertEqual(
            len(analysis_processor.detect_events_threshold(noise, fps=10.0, roi_id=1, method="otsu", min_duration_frames=2)),
            0,
        )
        self.assertEqual(
            len(analysis_processor.detect_events_threshold(noise, fps=10.0, roi_id=1, method="mad_z", mad_z_threshold=3.5, min_duration_frames=2)),
            0,
        )

        # Sustained 100-frame block must be filtered out by max_duration_frames=30
        block = np.zeros(200, dtype=np.float64)
        block[50:150] = 20.0
        evs_unbounded = analysis_processor.detect_events_threshold(block, fps=10.0, roi_id=1, method="manual", threshold_value=5.0)
        self.assertEqual(len(evs_unbounded), 1)
        evs_bounded = analysis_processor.detect_events_threshold(
            block, fps=10.0, roi_id=1, method="manual", threshold_value=5.0, max_duration_frames=30
        )
        self.assertEqual(len(evs_bounded), 0)

    def test_scission_pelt_step_detection_and_noise_rejection(self):
        # Two clear step plateaus on noisy baseline
        rng = np.random.default_rng(42)
        trace = rng.normal(0.0, 0.5, size=200)
        trace[40:65] += 5.0
        trace[120:150] += 5.0

        evs = analysis_processor.detect_events_scission(trace, fps=10.0, roi_id=1, penalty_factor=3.0, min_size=3)
        self.assertEqual(len(evs), 2)
        self.assertAlmostEqual(evs[0].start_frame, 40, delta=3)
        self.assertAlmostEqual(evs[1].start_frame, 120, delta=3)

        # Pure noise must yield 0 PELT events
        noise = rng.normal(0.0, 1.0, size=200)
        self.assertEqual(len(analysis_processor.detect_events_scission(noise, fps=10.0, roi_id=1)), 0)

    def test_strength_preserving_nms_and_iei_stats(self):
        # Weak early event (strength 2.0) overlapping with strong DoG peak (strength 10.0)
        weak_early = analysis_processor.Event(
            start_time=1.0, end_time=2.5, start_frame=10, end_frame=25,
            event_type="Threshold", roi_id=1, properties={"peak_amplitude": 1.0, "auc": 5.0},
            peak_frame=12, peak_time=1.2, strength=2.0,
        )
        strong_dog = analysis_processor.Event(
            start_time=1.4, end_time=1.8, start_frame=14, end_frame=18,
            event_type="DoG", roi_id=1, properties={"peak_amplitude": 8.0, "auc": 12.0},
            peak_frame=16, peak_time=1.6, strength=10.0,
        )
        second_ev = analysis_processor.Event(
            start_time=5.0, end_time=5.4, start_frame=50, end_frame=54,
            event_type="DoG", roi_id=1, properties={"peak_amplitude": 7.0, "auc": 10.0},
            peak_frame=52, peak_time=5.2, strength=9.0,
        )

        # Strength-preserving NMS keeps strong_dog + second_ev
        kept = analysis_processor.filter_duplicate_events(
            [weak_early, strong_dog, second_ev], min_separation_seconds=0.5, keep_policy="strongest"
        )
        self.assertEqual(len(kept), 2)
        self.assertEqual(kept[0].event_type, "DoG")
        self.assertEqual(kept[0].peak_frame, 16)

        # IEI between peak_time 1.6s and 5.2s = 3.6s
        iei = analysis_processor.compute_iei_statistics(kept)
        self.assertAlmostEqual(iei["mean_iei_s"], 3.6, places=4)
        self.assertAlmostEqual(iei["median_iei_s"], 3.6, places=4)


if __name__ == "__main__":
    unittest.main()
