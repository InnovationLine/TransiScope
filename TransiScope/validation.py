# TransiScope/validation.py
"""
Quantitative ground-truth validation, optimal event matching, and parameter
sensitivity benchmarking for TransiScope v2.0.

Provides:
- One-to-one Hungarian event matching within temporal tolerance.
- TP, FP, FN, Precision, Recall (Sensitivity), Specificity, FPR, F1-score,
  event-count bias, and temporal localization MAE/RMSE.
- SNR & morphology sweeps, negative-control FPR audits, 2D Auto-Set vs. Oracle
  parameter sensitivity grids, and Static vs. Drift-Stabilized vs. Tracked ROI
  benchmarks on simulated moving microscopy data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import analysis_processor, registration, roi_handler, simulation, tracking


@dataclass
class EventMatchResult:
    """Comprehensive classification and temporal accuracy metrics."""

    tp: int
    fp: int
    fn: int
    tn: Optional[int]
    precision: float
    recall: float
    f1: float
    specificity: Optional[float]
    fpr: Optional[float]
    count_bias: int
    temporal_mae_frames: float
    temporal_rmse_frames: float
    temporal_mae_sec: float
    matched_pairs: List[Tuple[int, int, float]] = field(default_factory=list)


def match_events_hungarian(
    gt_frames: Sequence[float],
    pred_frames: Sequence[float],
    tolerance_frames: float = 3.0,
) -> Tuple[List[Tuple[int, int, float]], List[int], List[int]]:
    """
    Optimal one-to-one matching between ground-truth and detected event frames
    using the Hungarian algorithm gated by ``tolerance_frames``.

    Returns
    -------
    matched : list of (gt_idx, pred_idx, abs_error_frames)
    unmatched_gt : list of int
    unmatched_pred : list of int
    """
    n_gt = len(gt_frames)
    n_pred = len(pred_frames)
    if n_gt == 0 or n_pred == 0:
        return [], list(range(n_gt)), list(range(n_pred))

    gt_arr = np.asarray(gt_frames, dtype=np.float64)
    pred_arr = np.asarray(pred_frames, dtype=np.float64)
    cost = np.abs(gt_arr[:, None] - pred_arr[None, :])

    # Gate impossible pairs with a large finite penalty so Hungarian never matches outside tolerance
    big_cost = float(tolerance_frames) * 1000.0 + 1e6
    gated_cost = np.where(cost <= float(tolerance_frames), cost, big_cost)

    row_ind, col_ind = linear_sum_assignment(gated_cost)
    matched: List[Tuple[int, int, float]] = []
    matched_gt_set = set()
    matched_pred_set = set()

    for r, c in zip(row_ind, col_ind):
        err = float(cost[r, c])
        if err <= float(tolerance_frames):
            matched.append((int(r), int(c), err))
            matched_gt_set.add(int(r))
            matched_pred_set.add(int(c))

    unmatched_gt = [i for i in range(n_gt) if i not in matched_gt_set]
    unmatched_pred = [j for j in range(n_pred) if j not in matched_pred_set]
    return matched, unmatched_gt, unmatched_pred


def _extract_event_frame(ev: Any, reference: str = "peak") -> float:
    """Extract canonical temporal frame index from GroundTruthEvent or Event."""
    if reference == "onset":
        if hasattr(ev, "onset_frame"):
            return float(ev.onset_frame)
        return float(ev.start_frame)
    # Default: peak frame
    if hasattr(ev, "peak_frame"):
        return float(ev.peak_frame)
    return 0.5 * (float(ev.start_frame) + float(ev.end_frame))


def evaluate_event_detection(
    gt_events: Sequence[simulation.GroundTruthEvent],
    pred_events: Sequence[analysis_processor.Event],
    fps: float = 10.0,
    tolerance_frames: float = 3.5,
    total_frames: Optional[int] = None,
    reference: str = "peak",
) -> EventMatchResult:
    """
    Evaluate predicted events against ground truth using Hungarian matching.

    When ``total_frames`` is provided, bin-level TN, Specificity, and FPR are
    computed over non-event windows of width ``max(1, round(2 * tolerance_frames))``.
    """
    gt_frames = [_extract_event_frame(e, reference=reference) for e in gt_events]
    pred_frames = [_extract_event_frame(e, reference=reference) for e in pred_events]

    matched, unmatched_gt, unmatched_pred = match_events_hungarian(
        gt_frames, pred_frames, tolerance_frames=tolerance_frames
    )

    tp = len(matched)
    fn = len(unmatched_gt)
    fp = len(unmatched_pred)

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    errors = [err for _, _, err in matched]
    mae_f = float(np.mean(errors)) if errors else float("nan")
    rmse_f = float(np.sqrt(np.mean(np.square(errors)))) if errors else float("nan")
    mae_s = mae_f / float(fps) if np.isfinite(mae_f) and fps > 0 else float("nan")

    tn: Optional[int] = None
    specificity: Optional[float] = None
    fpr: Optional[float] = None
    if total_frames is not None and total_frames > 0:
        bin_w = max(1.0, float(tolerance_frames) * 2.0)
        n_total_bins = max(tp + fn + fp, int(np.floor(total_frames / bin_w)))
        neg_bins = max(0, n_total_bins - len(gt_events))
        tn = max(0, neg_bins - fp)
        denom = tn + fp
        if denom > 0:
            specificity = float(tn / denom)
            fpr = float(fp / denom)

    return EventMatchResult(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=precision,
        recall=recall,
        f1=f1,
        specificity=specificity,
        fpr=fpr,
        count_bias=len(pred_events) - len(gt_events),
        temporal_mae_frames=mae_f,
        temporal_rmse_frames=rmse_f,
        temporal_mae_sec=mae_s,
        matched_pairs=matched,
    )


def _detrend_1d(trace: np.ndarray, window: int = 35, percentile: float = 20.0) -> np.ndarray:
    """Compute baseline-detrended dF/F0 signal for 1D synthetic validation."""
    from scipy.ndimage import percentile_filter

    arr = np.asarray(trace, dtype=np.float64)
    w = max(5, min(int(window), len(arr)))
    f0 = percentile_filter(arr, percentile=percentile, size=w, mode="nearest")
    df = arr - f0
    floor = max(float(np.median(np.abs(f0))) * 0.05, 1e-6)
    return df / np.maximum(np.abs(f0), floor)


def run_snr_sweep(
    snrs: Sequence[float] = (2.5, 3.5, 5.0, 7.0, 10.0, 15.0),
    n_trials: int = 10,
    n_frames: int = 300,
    n_events: int = 8,
    fps: float = 10.0,
    event_shape: str = "biexponential",
    tolerance_frames: float = 3.5,
    base_seed: int = 1000,
) -> List[Dict[str, Any]]:
    """
    Sweep SNR across Monte Carlo trials comparing TransiScope v2.0 detectors:
    ``dog_auto``, ``dog_default``, ``threshold_otsu``, ``threshold_mad_z``,
    and ``combined_nms``.
    """
    rows: List[Dict[str, Any]] = []

    for snr in snrs:
        per_method: Dict[str, List[EventMatchResult]] = {
            "DoG (Auto-Set)": [],
            "DoG (Fixed Default)": [],
            "Threshold (Otsu)": [],
            "Threshold (MAD-Z)": [],
            "Combined (DoG+Otsu+NMS)": [],
        }
        if event_shape == "step":
            per_method["Scission (PELT)"] = []

        for trial in range(n_trials):
            sim = simulation.generate_synthetic_trace(
                n_frames=n_frames,
                fps=fps,
                n_events=n_events,
                snr=float(snr),
                event_shape=event_shape,
                width_frames=4.0 if event_shape != "step" else 12.0,
                min_spacing_frames=15 if event_shape != "step" else 26,
                seed=base_seed + int(snr * 100) + trial,
            )
            sig = _detrend_1d(sim.trace, window=35 if event_shape != "step" else 91)

            # 1. DoG Auto-Set
            est = analysis_processor.estimate_dog_params_from_trace(sig)
            if est is not None:
                s1, s2, prom = est
                ev_dog_auto = analysis_processor.detect_events_dog(
                    sig, fps, roi_id=1, sigma1=s1, sigma2=s2, min_prominence=prom
                )
            else:
                ev_dog_auto = []
            per_method["DoG (Auto-Set)"].append(
                evaluate_event_detection(sim.events, ev_dog_auto, fps=fps, tolerance_frames=tolerance_frames, total_frames=n_frames)
            )

            # 2. DoG Fixed Default (using fixed baseline prominence = 0.05 dF/F0)
            ev_dog_def = analysis_processor.detect_events_dog(
                sig, fps, roi_id=1, sigma1=1.5, sigma2=4.5, min_prominence=0.05
            )
            per_method["DoG (Fixed Default)"].append(
                evaluate_event_detection(sim.events, ev_dog_def, fps=fps, tolerance_frames=tolerance_frames, total_frames=n_frames)
            )

            # 3. Threshold Otsu (with universal null guard)
            ev_otsu = analysis_processor.detect_events_threshold(
                sig, fps, roi_id=1, method="otsu", min_duration_frames=2, max_duration_frames=40
            )
            per_method["Threshold (Otsu)"].append(
                evaluate_event_detection(sim.events, ev_otsu, fps=fps, tolerance_frames=tolerance_frames, total_frames=n_frames)
            )

            # 4. Threshold MAD-Z
            ev_mad = analysis_processor.detect_events_threshold(
                sig, fps, roi_id=1, method="mad_z", mad_z_threshold=3.5, min_duration_frames=2, max_duration_frames=40
            )
            per_method["Threshold (MAD-Z)"].append(
                evaluate_event_detection(sim.events, ev_mad, fps=fps, tolerance_frames=tolerance_frames, total_frames=n_frames)
            )

            # 5. Combined (DoG Auto-Set + Otsu + Strength-Preserving NMS)
            ev_comb = analysis_processor.filter_duplicate_events(
                ev_dog_auto + ev_otsu, min_separation_seconds=5.0 / fps, keep_policy="strongest"
            )
            per_method["Combined (DoG+Otsu+NMS)"].append(
                evaluate_event_detection(sim.events, ev_comb, fps=fps, tolerance_frames=tolerance_frames, total_frames=n_frames)
            )

            # 6. Scission PELT (for step / plateau traces)
            if event_shape == "step":
                ev_pelt = analysis_processor.detect_events_scission(
                    sig, fps, roi_id=1, penalty_factor=3.0, min_size=3, max_duration_frames=50
                )
                per_method["Scission (PELT)"].append(
                    evaluate_event_detection(
                        sim.events,
                        ev_pelt,
                        fps=fps,
                        tolerance_frames=max(tolerance_frames, 5.0),
                        total_frames=n_frames,
                        reference="onset",
                    )
                )

        for method_name, results in per_method.items():
            maes = [r.temporal_mae_frames for r in results if np.isfinite(r.temporal_mae_frames)]
            rows.append(
                {
                    "event_shape": event_shape,
                    "snr": float(snr),
                    "method": method_name,
                    "trials": len(results),
                    "tp_total": int(sum(r.tp for r in results)),
                    "fp_total": int(sum(r.fp for r in results)),
                    "fn_total": int(sum(r.fn for r in results)),
                    "precision_mean": float(np.mean([r.precision for r in results])),
                    "recall_mean": float(np.mean([r.recall for r in results])),
                    "f1_mean": float(np.mean([r.f1 for r in results])),
                    "f1_sd": float(np.std([r.f1 for r in results], ddof=1)) if len(results) > 1 else 0.0,
                    "temporal_mae_frames": float(np.mean(maes)) if maes else float("nan"),
                    "count_bias_mean": float(np.mean([r.count_bias for r in results])),
                }
            )
    return rows


def run_negative_control_audit(
    n_trials: int = 25,
    n_frames: int = 300,
    fps: float = 10.0,
    base_seed: int = 5000,
) -> List[Dict[str, Any]]:
    """
    Audit false-positive rate on pure-noise background control traces (0 true events).
    """
    counts: Dict[str, List[int]] = {
        "DoG (Auto-Set)": [],
        "Threshold (Otsu + Null Guard)": [],
        "Threshold (MAD-Z=3.5)": [],
        "Scission (PELT)": [],
    }
    duration_min = (n_frames / fps) / 60.0

    for i in range(n_trials):
        sim = simulation.generate_synthetic_trace(
            n_frames=n_frames,
            fps=fps,
            n_events=0,
            snr=0.0,
            bleach_tau_frames=400.0,
            drift_amplitude=2.0,
            seed=base_seed + i,
        )
        sig = _detrend_1d(sim.trace)

        est = analysis_processor.estimate_dog_params_from_trace(sig)
        if est is None:
            counts["DoG (Auto-Set)"].append(0)
        else:
            s1, s2, prom = est
            counts["DoG (Auto-Set)"].append(
                len(analysis_processor.detect_events_dog(sig, fps, 1, s1, s2, min_prominence=prom))
            )

        counts["Threshold (Otsu + Null Guard)"].append(
            len(analysis_processor.detect_events_threshold(sig, fps, 1, method="otsu", min_duration_frames=2))
        )
        counts["Threshold (MAD-Z=3.5)"].append(
            len(analysis_processor.detect_events_threshold(sig, fps, 1, method="mad_z", mad_z_threshold=3.5, min_duration_frames=2))
        )
        counts["Scission (PELT)"].append(
            len(analysis_processor.detect_events_scission(sig, fps, 1, penalty_factor=3.0, min_size=3))
        )

    rows: List[Dict[str, Any]] = []
    for method_name, fp_list in counts.items():
        fp_arr = np.asarray(fp_list, dtype=np.float64)
        rows.append(
            {
                "method": method_name,
                "n_control_traces": n_trials,
                "zero_fp_fraction": float(np.mean(fp_arr == 0)),
                "fp_per_trace_mean": float(np.mean(fp_arr)),
                "fp_per_min_mean": float(np.mean(fp_arr) / max(duration_min, 1e-6)),
                "fp_total": int(np.sum(fp_arr)),
            }
        )
    return rows


def run_parameter_sensitivity_grid(
    snr: float = 6.0,
    n_rois: int = 6,
    n_frames: int = 300,
    fps: float = 10.0,
    sigma1_grid: Sequence[float] = (0.8, 1.2, 1.6, 2.0, 2.5, 3.5),
    prom_sigma_mult_grid: Sequence[float] = (1.5, 2.5, 3.5, 4.5, 6.0),
    seed: int = 777,
) -> Dict[str, Any]:
    """
    Quantitatively benchmark TransiScope's Global Consensus Auto-Set and Per-ROI
    Adaptive Auto-Set against a 2D ``(sigma1, prominence)`` oracle grid search
    across multi-ROI synthetic data (5 active ROIs + 1 quiescent background ROI).
    """
    traces: List[np.ndarray] = []
    gt_lists: List[List[simulation.GroundTruthEvent]] = []
    for i in range(n_rois):
        is_bg = i == n_rois - 1
        sim = simulation.generate_synthetic_trace(
            n_frames=n_frames,
            fps=fps,
            n_events=0 if is_bg else 8,
            snr=0.0 if is_bg else snr,
            width_frames=4.0,
            seed=seed + i * 17,
        )
        traces.append(_detrend_1d(sim.trace))
        gt_lists.append(sim.events)

    # 1. Exhaustive 2D grid search (using median trace noise to scale prominence grid)
    active_sigmas = [analysis_processor.estimate_trace_noise_sigma(tr) for tr in traces[:-1]]
    ref_sigma = float(np.median(active_sigmas))

    grid_rows: List[Dict[str, Any]] = []
    best_oracle_f1 = -1.0
    best_oracle_params = (1.5, 4.5, 0.05)

    for s1 in sigma1_grid:
        s2 = round(float(s1) * 3.0, 3)
        for p_mult in prom_sigma_mult_grid:
            prom = float(p_mult) * ref_sigma
            tp_tot = fp_tot = fn_tot = 0
            for tr, gt in zip(traces, gt_lists):
                evs = analysis_processor.detect_events_dog(
                    tr, fps, roi_id=1, sigma1=float(s1), sigma2=s2, min_prominence=prom
                )
                m = evaluate_event_detection(gt, evs, fps=fps, tolerance_frames=3.5)
                tp_tot += m.tp
                fp_tot += m.fp
                fn_tot += m.fn
            prec = tp_tot / (tp_tot + fp_tot) if (tp_tot + fp_tot) > 0 else 0.0
            rec = tp_tot / (tp_tot + fn_tot) if (tp_tot + fn_tot) > 0 else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            grid_rows.append(
                {
                    "sigma1": float(s1),
                    "sigma2": s2,
                    "prom_mult": float(p_mult),
                    "prominence": prom,
                    "precision": prec,
                    "recall": rec,
                    "f1": f1,
                    "tp": tp_tot,
                    "fp": fp_tot,
                    "fn": fn_tot,
                }
            )
            if f1 > best_oracle_f1:
                best_oracle_f1 = f1
                best_oracle_params = (float(s1), s2, prom)

    # 2. Global Consensus Auto-Set
    consensus = analysis_processor.estimate_dog_params_consensus(traces)
    tp_c = fp_c = fn_c = 0
    if consensus is not None:
        c_s1, c_s2, c_prom, n_used = consensus
        for tr, gt in zip(traces, gt_lists):
            evs = analysis_processor.detect_events_dog(
                tr, fps, roi_id=1, sigma1=c_s1, sigma2=c_s2, min_prominence=c_prom
            )
            m = evaluate_event_detection(gt, evs, fps=fps, tolerance_frames=3.5)
            tp_c += m.tp
            fp_c += m.fp
            fn_c += m.fn
    else:
        c_s1, c_s2, c_prom, n_used = 1.5, 4.5, 0.05, 0
    prec_c = tp_c / (tp_c + fp_c) if (tp_c + fp_c) > 0 else 0.0
    rec_c = tp_c / (tp_c + fn_c) if (tp_c + fn_c) > 0 else 0.0
    f1_c = (2 * prec_c * rec_c / (prec_c + rec_c)) if (prec_c + rec_c) > 0 else 0.0

    # 3. Per-ROI Adaptive Auto-Set
    tp_a = fp_a = fn_a = 0
    for tr, gt in zip(traces, gt_lists):
        est = analysis_processor.estimate_dog_params_from_trace(tr)
        if est is not None:
            evs = analysis_processor.detect_events_dog(
                tr, fps, roi_id=1, sigma1=est[0], sigma2=est[1], min_prominence=est[2]
            )
        else:
            evs = []
        m = evaluate_event_detection(gt, evs, fps=fps, tolerance_frames=3.5)
        tp_a += m.tp
        fp_a += m.fp
        fn_a += m.fn
    prec_a = tp_a / (tp_a + fp_a) if (tp_a + fp_a) > 0 else 0.0
    rec_a = tp_a / (tp_a + fn_a) if (tp_a + fn_a) > 0 else 0.0
    f1_a = (2 * prec_a * rec_a / (prec_a + rec_a)) if (prec_a + rec_a) > 0 else 0.0

    return {
        "grid_rows": grid_rows,
        "oracle_best": {
            "sigma1": best_oracle_params[0],
            "sigma2": best_oracle_params[1],
            "prominence": best_oracle_params[2],
            "f1": best_oracle_f1,
        },
        "global_consensus": {
            "sigma1": c_s1,
            "sigma2": c_s2,
            "prominence": c_prom,
            "n_active_used": n_used,
            "precision": prec_c,
            "recall": rec_c,
            "f1": f1_c,
        },
        "per_roi_adaptive": {
            "precision": prec_a,
            "recall": rec_a,
            "f1": f1_a,
        },
    }


def run_motion_validation_benchmark(
    n_frames: int = 140,
    stage_drift_px: Tuple[float, float] = (6.0, -5.0),
    independent_motion_px: float = 4.0,
    seed: int = 314,
) -> Dict[str, Any]:
    """
    Validate motion handling end-to-end on a 2D+T simulated movie containing
    both global stage drift AND independent vesicle motion.

    Compares three conditions against the exact ground-truth event catalog:
    1. ``static_raw``: Static ROIs placed at frame-0 spot locations on the raw drifting movie (v1.0 behavior).
    2. ``static_stabilized``: Static ROIs after ``registration.stabilize_stack()`` global drift correction.
    3. ``tracked_stabilized``: Drift stabilization + ``tracking.track_existing_rois()`` frame-by-frame ROI tracking.
    """
    movie = simulation.generate_synthetic_movie(
        n_frames=n_frames,
        height=128,
        width=128,
        fps=10.0,
        n_spots=5,
        events_per_spot=4,
        event_snr=8.0,
        stage_drift_px=stage_drift_px,
        independent_motion_px=independent_motion_px,
        seed=seed,
    )

    # 1. Global drift stabilization
    stabilized_stack, shifts, _ = registration.stabilize_stack(
        movie.stack,
        reference_mode="frame",
        reference_frame=0,
        upsample_factor=10,
    )
    # Note: estimate_drift_shifts returns correction shift (-dy, -dx) to align frame to ref
    est_motion = -shifts
    reg_err = np.hypot(
        est_motion[:, 0] - movie.true_shifts[:, 0],
        est_motion[:, 1] - movie.true_shifts[:, 1],
    )
    reg_mae_px = float(np.mean(reg_err))

    def _build_initial_rois() -> roi_handler.ROIManager:
        mgr = roi_handler.ROIManager(movie.stack.shape)
        h, w = movie.stack.shape[1], movie.stack.shape[2]
        for sid, (y0, x0) in sorted(movie.spot_base_positions.items()):
            poly = tracking.make_circle_polygon(
                y0, x0, radius_px=movie.spot_radii[sid], image_shape_hw=(h, w), n_vertices=24
            )
            mgr.add_roi(poly, roi_id=sid)
        return mgr

    def _eval_condition(stack_in: np.ndarray, mgr: roi_handler.ROIManager) -> Dict[str, Any]:
        tp_t = fp_t = fn_t = 0
        maes: List[float] = []
        gt_by_roi: Dict[int, List[simulation.GroundTruthEvent]] = {}
        for ev in movie.ground_truth_events:
            gt_by_roi.setdefault(ev.roi_id, []).append(ev)

        for roi in mgr.get_all_rois():
            bundle = roi.extract_traces(
                stack_in,
                fps=movie.fps,
                use_local_background=True,
                baseline_window_s=3.5,
                baseline_percentile=20.0,
            )
            sig = bundle["dFF0"]
            est = analysis_processor.estimate_dog_params_from_trace(sig)
            if est is not None:
                pred = analysis_processor.detect_events_dog(
                    sig,
                    movie.fps,
                    roi_id=roi.id,
                    sigma1=est[0],
                    sigma2=est[1],
                    min_prominence=est[2],
                )
            else:
                pred = []
            m = evaluate_event_detection(
                gt_by_roi.get(roi.id, []),
                pred,
                fps=movie.fps,
                tolerance_frames=3.5,
                total_frames=n_frames,
            )
            tp_t += m.tp
            fp_t += m.fp
            fn_t += m.fn
            if np.isfinite(m.temporal_mae_frames):
                maes.append(m.temporal_mae_frames)

        prec = tp_t / (tp_t + fp_t) if (tp_t + fp_t) > 0 else 0.0
        rec = tp_t / (tp_t + fn_t) if (tp_t + fn_t) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return {
            "tp": tp_t,
            "fp": fp_t,
            "fn": fn_t,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "temporal_mae_frames": float(np.mean(maes)) if maes else float("nan"),
        }

    # Condition 1: Static ROIs on raw drifting stack
    mgr_static_raw = _build_initial_rois()
    res_static_raw = _eval_condition(movie.stack, mgr_static_raw)

    # Condition 2: Static ROIs on drift-stabilized stack
    mgr_static_stab = _build_initial_rois()
    res_static_stab = _eval_condition(stabilized_stack, mgr_static_stab)

    # Condition 3: Tracked ROIs on drift-stabilized stack
    mgr_tracked = _build_initial_rois()
    init_centers = {roi.id: roi.centroid for roi in mgr_tracked.get_all_rois()}
    trajs = tracking.track_existing_rois(
        stabilized_stack,
        roi_centers=init_centers,
        reference_frame=0,
        search_radius_px=6.0,
    )
    track_errs: List[float] = []
    for roi in mgr_tracked.get_all_rois():
        traj = trajs[roi.id]
        roi.set_trajectory(traj)
        # True position in stabilized frame = observed_traj - true_shifts
        true_stab_pos = movie.spot_trajectories[roi.id] - movie.true_shifts
        track_errs.append(float(np.mean(np.hypot(traj[:, 0] - true_stab_pos[:, 0], traj[:, 1] - true_stab_pos[:, 1]))))
    res_tracked = _eval_condition(stabilized_stack, mgr_tracked)

    return {
        "registration_mae_px": reg_mae_px,
        "tracking_mae_px": float(np.mean(track_errs)) if track_errs else float("nan"),
        "static_raw": res_static_raw,
        "static_stabilized": res_static_stab,
        "tracked_stabilized": res_tracked,
    }
