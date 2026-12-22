# TransiScope/analysis_processor.py
"""
Core 1D temporal fluorescence event detection, data-driven parameter estimation,
strength-preserving temporal non-maximum suppression (NMS), burst/IEI analysis,
and Poisson rate normalization.

All 1D Gaussian convolutions use `mode='nearest'` to prevent mirrored boundary
jump artifacts on asymmetric or edge-adjacent fluorescence signals.
"""

import logging
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, peak_widths
from skimage.filters import threshold_otsu

from . import utilities

logger = logging.getLogger(__name__)


class Event:
    """Represents a detected temporal fluorescence event within an ROI."""

    def __init__(
        self,
        start_time: float,
        end_time: float,
        start_frame: int,
        end_frame: int,
        event_type: str,
        roi_id: int,
        properties: Optional[Dict[str, Any]] = None,
        peak_frame: Optional[int] = None,
        peak_time: Optional[float] = None,
        strength: float = 0.0,
    ):
        self.start_time = float(start_time)
        self.end_time = float(end_time)
        self.duration = max(0.0, self.end_time - self.start_time)
        self.start_frame = int(start_frame)
        self.end_frame = int(end_frame)
        self.peak_frame = (
            int(peak_frame)
            if peak_frame is not None
            else int((self.start_frame + self.end_frame) // 2)
        )
        self.peak_time = (
            float(peak_time)
            if peak_time is not None
            else 0.5 * (self.start_time + self.end_time)
        )
        self.event_type = str(event_type)
        self.roi_id = int(roi_id)
        self.strength = float(strength)
        self.properties: Dict[str, Any] = dict(properties) if properties else {}

    def __repr__(self) -> str:
        return (
            f"Event(ROI_ID:{self.roi_id}, Type:{self.event_type}, "
            f"Frames:[{self.start_frame}-{self.end_frame}], "
            f"Peak:{self.peak_time:.2f}s, "
            f"Time:[{self.start_time:.2f}-{self.end_time:.2f}s], "
            f"Duration:{self.duration:.2f}s, Strength:{self.strength:.2f})"
        )


def estimate_trace_noise_sigma(trace: np.ndarray) -> float:
    """
    Robustly estimate high-frequency noise standard deviation via the first-difference
    Median Absolute Deviation (MAD) estimator:

        sigma_hat = 1.4826 * median(|diff(x) - median(diff(x))|) / sqrt(2)

    This estimator is invariant to slow baseline drift, photobleaching, and sparse
    large fluorescence transients.
    """
    arr = np.asarray(trace, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size < 2:
        return 0.0
    diffs = np.diff(arr)
    med_d = float(np.median(diffs))
    mad_d = float(np.median(np.abs(diffs - med_d)))
    sigma = (1.4826 * mad_d) / math.sqrt(2.0)
    if sigma <= 1e-12:
        # Fallback to level MAD if trace is piecewise quantized/flat between jumps
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))
        sigma = 1.4826 * mad
    if sigma <= 1e-12:
        sigma = float(np.std(arr))
    return float(sigma)


def compute_dog_signal(
    intensity_trace: np.ndarray,
    sigma1: float,
    sigma2: float,
    mode: str = "nearest",
) -> np.ndarray:
    """
    Compute the 1D temporal Difference of Gaussians signal:
        D(t) = G_{sigma1}(I; mode='nearest') - G_{sigma2}(I; mode='nearest')
    """
    if sigma1 <= 0 or sigma2 <= sigma1:
        raise ValueError(f"Sigma1 ({sigma1}) must be positive and smaller than Sigma2 ({sigma2}).")
    arr = np.asarray(intensity_trace, dtype=np.float64)
    g1 = gaussian_filter1d(arr, sigma=float(sigma1), mode=mode)
    g2 = gaussian_filter1d(arr, sigma=float(sigma2), mode=mode)
    return g1 - g2


def detect_events_threshold(
    intensity_trace: np.ndarray,
    fps: float,
    roi_id: int,
    threshold_value: Optional[float] = None,
    use_otsu: bool = False,
    min_duration_frames: int = 1,
    max_duration_frames: Optional[int] = None,
    method: Optional[str] = None,
    mad_z_threshold: float = 3.5,
    otsu_min_snr: float = 3.0,
) -> List[Event]:
    """
    Detects events where the 1D intensity (or detrended dF / dF/F0) trace exceeds a threshold.

    Supports three modes (`method` overrides `use_otsu` when specified):
      - `"otsu"`: Automatic Otsu thresholding with a null-signal noise guard (`otsu_min_snr`)
        so pure-noise background ROIs are not split into false positives.
      - `"mad_z"`: Adaptive baseline + `mad_z_threshold * sigma_hat` robust Z-score threshold.
      - `"manual"`: User-specified `threshold_value`.

    Args:
        min_duration_frames: Minimum contiguous frames above threshold.
        max_duration_frames: Optional maximum duration guard (prevents sustained scene
            shifts or plateaus from being misclassified as transient flashes).
    """
    if intensity_trace is None or len(intensity_trace) == 0:
        return []
    if fps <= 0:
        raise ValueError(f"FPS must be positive, got {fps}.")

    trace = np.asarray(intensity_trace, dtype=np.float64)
    n_frames = len(trace)
    baseline = float(np.median(trace))
    noise_sigma = estimate_trace_noise_sigma(trace)

    if method is None:
        if use_otsu:
            resolved_method = "otsu"
        elif threshold_value is not None:
            resolved_method = "manual"
        else:
            logger.error("Threshold detection requires 'threshold_value', 'use_otsu=True', or 'method'.")
            raise ValueError("Invalid threshold parameters")
    else:
        resolved_method = method.lower()

    if resolved_method == "otsu":
        if float(np.ptp(trace)) <= 1e-12:
            logger.warning(f"ROI {roi_id}: Constant trace; Otsu detected 0 events.")
            return []
        try:
            actual_threshold = float(threshold_otsu(trace))
        except ValueError:
            logger.warning(f"ROI {roi_id}: Otsu threshold failed (constant intensity).")
            return []

        # Guard against splitting unimodal pure Gaussian noise in background ROIs
        if otsu_min_snr > 0.0 and noise_sigma > 1e-12:
            univ_z = math.sqrt(2.0 * math.log(max(n_frames, 10)))
            eff_min_snr = max(float(otsu_min_snr), univ_z + 0.5)
            peak_snr = (float(np.max(trace)) - baseline) / noise_sigma
            upper_vals = trace[trace > actual_threshold]
            upper_sep = (float(np.mean(upper_vals)) - baseline) / noise_sigma if upper_vals.size else 0.0
            if peak_snr < eff_min_snr:
                logger.info(
                    f"ROI {roi_id}: Otsu null-signal guard triggered "
                    f"(peak_snr={peak_snr:.2f} < {eff_min_snr:.2f}); 0 events."
                )
                return []
            if upper_sep < (0.55 * eff_min_snr):
                logger.info(
                    f"ROI {roi_id}: Otsu null-signal guard triggered "
                    f"(upper_cluster_snr={upper_sep:.2f} < {0.55 * eff_min_snr:.2f}); 0 events."
                )
                return []
        logger.info(f"ROI {roi_id}: Otsu threshold calculated: {actual_threshold:.4f}")
    elif resolved_method == "mad_z":
        if noise_sigma <= 1e-12:
            logger.info(f"ROI {roi_id}: Zero noise trace in MAD-Z detector; 0 events.")
            return []
        actual_threshold = baseline + float(mad_z_threshold) * noise_sigma
        logger.info(
            f"ROI {roi_id}: MAD-Z threshold (z={mad_z_threshold:.2f}) calculated: {actual_threshold:.4f}"
        )
    elif resolved_method == "manual":
        if threshold_value is None:
            raise ValueError("Manual threshold mode requires threshold_value.")
        actual_threshold = float(threshold_value)
    else:
        raise ValueError(f"Unknown threshold method: {resolved_method}")

    above = trace > actual_threshold
    # Vectorized contiguous run extraction
    padded = np.concatenate(([False], above, [False]))
    changes = np.diff(padded.astype(np.int8))
    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0] - 1

    events: List[Event] = []
    for s_idx, e_idx in zip(starts, ends):
        dur_frames = int(e_idx - s_idx + 1)
        if dur_frames < min_duration_frames:
            continue
        if max_duration_frames is not None and max_duration_frames > 0 and dur_frames > max_duration_frames:
            logger.debug(
                f"ROI {roi_id}: Skipping threshold run [{s_idx}-{e_idx}] ({dur_frames} frames > max {max_duration_frames})."
            )
            continue

        seg = trace[s_idx : e_idx + 1]
        rel_peak = int(np.argmax(seg))
        peak_idx = int(s_idx + rel_peak)
        peak_val = float(seg[rel_peak])
        amp = peak_val - baseline
        snr = (amp / noise_sigma) if noise_sigma > 1e-12 else max(0.0, peak_val - actual_threshold)
        auc = float(np.trapezoid(np.maximum(seg - baseline, 0.0), dx=1.0 / fps))

        evt = Event(
            start_time=s_idx / fps,
            end_time=(e_idx + 1) / fps,
            start_frame=int(s_idx),
            end_frame=int(e_idx),
            peak_frame=peak_idx,
            peak_time=peak_idx / fps,
            event_type="threshold",
            roi_id=roi_id,
            strength=snr,
            properties={
                "threshold_method": resolved_method,
                "threshold_value": actual_threshold,
                "peak_amplitude": amp,
                "snr": snr,
                "auc": auc,
            },
        )
        events.append(evt)

    logger.info(f"ROI {roi_id}: Threshold ({resolved_method}) found {len(events)} events.")
    return events


def detect_events_dog(
    intensity_trace: np.ndarray,
    fps: float,
    roi_id: int,
    sigma1: float,
    sigma2: float,
    peak_threshold_factor: float = 3.0,
    min_prominence: Optional[float] = None,
    mode: str = "nearest",
    max_duration_frames: Optional[int] = None,
) -> List[Event]:
    """
    Detects transient events as peaks in the 1D Difference of Gaussians (DoG) signal
    using `mode='nearest'` padding and measures real FWHM duration bounds via
    `scipy.signal.peak_widths`.

    Args:
        intensity_trace: 1D intensity (or dF/F0) trace.
        fps: Frame rate (Hz).
        roi_id: ROI identifier.
        sigma1: Narrow Gaussian kernel SD (frames).
        sigma2: Broad Gaussian kernel SD (frames), must satisfy `sigma2 > sigma1`.
        peak_threshold_factor: Noise-calibrated SNR multiplier used when `min_prominence` is None.
        min_prominence: Explicit minimum DoG prominence. If None, uses
            `peak_threshold_factor * sigma_DoG`.
        mode: Boundary padding mode for `gaussian_filter1d` (default `'nearest'`).
        max_duration_frames: Optional maximum FWHM duration filter.
    """
    if intensity_trace is None or len(intensity_trace) < max(5, int(math.ceil(max(sigma1, sigma2) * 3))):
        logger.warning(
            f"ROI {roi_id}: Intensity trace too short for DoG with sigmas ({sigma1}, {sigma2})."
        )
        return []
    if fps <= 0:
        raise ValueError(f"FPS must be positive, got {fps}.")
    if sigma1 <= 0 or sigma1 >= sigma2:
        logger.error("Sigma1 must be positive and smaller than Sigma2 for DoG.")
        raise ValueError("Sigma1 must be positive and smaller than Sigma2.")

    trace = np.asarray(intensity_trace, dtype=np.float64)
    n_frames = len(trace)
    baseline = float(np.median(trace))

    dog_signal = compute_dog_signal(trace, sigma1=sigma1, sigma2=sigma2, mode=mode)
    dog_med = float(np.median(dog_signal))
    dog_mad_sigma = 1.4826 * float(np.median(np.abs(dog_signal - dog_med)))
    if dog_mad_sigma <= 1e-12:
        dog_mad_sigma = float(np.std(dog_signal))

    if min_prominence is None or min_prominence <= 0.0:
        if dog_mad_sigma <= 1e-12:
            logger.warning(f"ROI {roi_id}: DoG signal is constant. 0 peaks detected.")
            return []
        # Universal Donoho-Johnstone extreme-value noise guard prevents random white-noise
        # troughs + peaks in pure-noise background ROIs from exceeding 3*sigma_DoG prominence
        trace_noise = estimate_trace_noise_sigma(trace)
        univ_z = math.sqrt(2.0 * math.log(max(n_frames, 10)))
        req_trace_snr = max(float(peak_threshold_factor), univ_z + 0.5)
        if trace_noise > 1e-12:
            trace_peak_snr = (float(np.max(trace)) - baseline) / trace_noise
            if trace_peak_snr < req_trace_snr:
                logger.info(
                    f"ROI {roi_id}: DoG null-signal guard triggered "
                    f"(trace_peak_snr={trace_peak_snr:.2f} < {req_trace_snr:.2f}); 0 events."
                )
                return []
        eff_prom = max(float(peak_threshold_factor), univ_z + 0.5) * dog_mad_sigma
        min_dog_height: Optional[float] = dog_med + max(float(peak_threshold_factor), univ_z + 0.25) * dog_mad_sigma
    else:
        eff_prom = float(min_prominence)
        min_dog_height = None

    peaks, properties = find_peaks(dog_signal, height=min_dog_height, prominence=eff_prom)
    if len(peaks) == 0:
        logger.info(f"ROI {roi_id}: DoG detection found 0 events (peaks).")
        return []

    widths, _, left_ips, right_ips = peak_widths(dog_signal, peaks, rel_height=0.5)
    prominences = properties.get("prominences", np.zeros(len(peaks), dtype=np.float64))

    events: List[Event] = []
    for i, peak_idx in enumerate(peaks):
        pk = int(peak_idx)
        start_f = max(0, int(math.floor(float(left_ips[i]))))
        end_f = min(n_frames - 1, int(math.ceil(float(right_ips[i]))))
        if end_f < start_f:
            start_f = end_f = pk

        dur_frames = end_f - start_f + 1
        if max_duration_frames is not None and max_duration_frames > 0 and dur_frames > max_duration_frames:
            continue

        prom_val = float(prominences[i])
        dog_val = float(dog_signal[pk])
        snr = (prom_val / dog_mad_sigma) if dog_mad_sigma > 1e-12 else prom_val
        fwhm_s = float(widths[i]) / fps

        seg = trace[start_f : end_f + 1]
        peak_amp = float(np.max(seg) - baseline)
        auc = float(np.trapezoid(np.maximum(seg - baseline, 0.0), dx=1.0 / fps))

        evt = Event(
            start_time=start_f / fps,
            end_time=(end_f + 1) / fps,
            start_frame=start_f,
            end_frame=end_f,
            peak_frame=pk,
            peak_time=pk / fps,
            event_type="dog",
            roi_id=roi_id,
            strength=snr,
            properties={
                "dog_peak_value": dog_val,
                "dog_prominence": prom_val,
                "fwhm_s": fwhm_s,
                "peak_amplitude": peak_amp,
                "snr": snr,
                "auc": auc,
            },
        )
        events.append(evt)

    logger.info(f"ROI {roi_id}: DoG detection (mode='{mode}') found {len(events)} events (peaks).")
    return events


def estimate_dog_params_from_trace(
    intensity_trace: np.ndarray,
    mode: str = "nearest",
    min_seed_snr: float = 3.0,
    dog_snr_floor: float = 3.5,
) -> Optional[Tuple[float, float, float]]:
    """
    Per-ROI noise-calibrated estimation of DoG parameters `(sigma1, sigma2, min_prominence)`.

    Algorithm:
      1. Estimate robust noise `sigma_hat` via first-difference MAD.
      2. Find significant candidate peaks in the trace above `max(min_seed_snr * sigma_hat, 1% range)`.
         Returns `None` if no transient exceeds the noise floor (preventing false calibration on pure noise).
      3. Measure FWHM `w_half` of the top prominent peaks (up to top 5) and compute
         `sigma1 = max(0.5, median(w_half) / 2.355)` and `sigma2 = 1.6 * sigma1`.
      4. Compute the 1D DoG signal (`mode='nearest'`) and calibrate `min_prominence`
         directly in the DoG domain as `max(dog_snr_floor * sigma_DoG, 0.35 * best_dog_prom)`
         (bounded safely below `0.85 * best_dog_prom`).
    """
    if intensity_trace is None or len(intensity_trace) < 10:
        logger.warning("Intensity trace is too short for parameter estimation.")
        return None

    trace = np.asarray(intensity_trace, dtype=np.float64)
    val_range = float(np.max(trace) - np.min(trace))
    if val_range <= 1e-12:
        logger.warning("Constant intensity trace; cannot estimate DoG parameters.")
        return None

    noise_sigma = estimate_trace_noise_sigma(trace)
    baseline = float(np.median(trace))
    # Extreme-value (universal Donoho-Johnstone) height threshold guards against pure Gaussian noise
    univ_z = math.sqrt(2.0 * math.log(max(len(trace), 10)))
    min_height_above_base = max(float(min_seed_snr), univ_z + 0.5) * noise_sigma
    seed_prom = max(val_range * 0.01, float(min_seed_snr) * noise_sigma)

    try:
        peaks, properties = find_peaks(
            trace,
            height=baseline + min_height_above_base,
            prominence=(seed_prom, None),
        )
        if len(peaks) == 0:
            logger.info("No peaks exceeded noise floor; skipping DoG auto-estimation for this trace.")
            return None

        prominences = np.asarray(properties["prominences"], dtype=np.float64)
        order = np.argsort(prominences)[::-1]
        top_peaks = peaks[order[: min(5, len(order))]]

        widths, _, _, _ = peak_widths(trace, top_peaks, rel_height=0.5)
        valid_widths = widths[widths > 0]
        if valid_widths.size == 0:
            est_sigma1 = 1.0
        else:
            est_sigma1 = max(0.5, float(np.median(valid_widths)) / 2.355)
        # Ensure sigma2 does not exceed trace length / 6
        max_s1 = max(0.5, len(trace) / 10.0)
        est_sigma1 = min(est_sigma1, max_s1)
        est_sigma2 = est_sigma1 * 1.6

        # Calibrate min_prominence directly in the DoG domain
        dog_sig = compute_dog_signal(trace, sigma1=est_sigma1, sigma2=est_sigma2, mode=mode)
        dog_med = float(np.median(dog_sig))
        dog_noise = 1.4826 * float(np.median(np.abs(dog_sig - dog_med)))
        if dog_noise <= 1e-12:
            dog_noise = float(np.std(dog_sig))

        dog_peaks, dog_props = find_peaks(dog_sig, prominence=(0.0, None))
        if len(dog_peaks) > 0:
            best_dog_prom = float(np.max(dog_props["prominences"]))
            noise_floor_prom = float(dog_snr_floor) * dog_noise
            est_min_prom = max(noise_floor_prom, 0.35 * best_dog_prom)
            # Keep threshold achievable for at least the strongest real peak
            if est_min_prom > 0.85 * best_dog_prom and best_dog_prom >= 2.5 * dog_noise:
                est_min_prom = 0.70 * best_dog_prom
        else:
            est_min_prom = max(float(dog_snr_floor) * dog_noise, float(np.max(prominences)) * 0.15)

        logger.info(
            f"Estimated DoG params (mode='{mode}'): sigma1={est_sigma1:.2f}, "
            f"sigma2={est_sigma2:.2f}, prominence={est_min_prom:.4f} "
            f"(noise={noise_sigma:.4f}, dog_noise={dog_noise:.4f})"
        )
        return (float(est_sigma1), float(est_sigma2), float(est_min_prom))
    except Exception as e:
        logger.error(f"Error during DoG parameter estimation: {e}")
        return None


def estimate_dog_params_consensus(
    traces: Sequence[np.ndarray],
    mode: str = "nearest",
    min_seed_snr: float = 3.0,
    dog_snr_floor: float = 3.5,
) -> Optional[Tuple[float, float, float, Dict[str, Any]]]:
    """
    Global Consensus DoG parameter estimation across multiple selected ROIs.

    Unlike naive trace-averaging (which attenuates asynchronous spikes across K ROIs
    by 1/K), this evaluates each selected ROI independently and aggregates the
    median `(sigma1, sigma2, min_prominence)` across all active ROIs.
    """
    per_roi_estimates: List[Tuple[float, float, float]] = []
    for tr in traces:
        est = estimate_dog_params_from_trace(
            tr, mode=mode, min_seed_snr=min_seed_snr, dog_snr_floor=dog_snr_floor
        )
        if est is not None:
            per_roi_estimates.append(est)

    if not per_roi_estimates:
        return None

    arr = np.asarray(per_roi_estimates, dtype=np.float64)
    s1 = float(np.median(arr[:, 0]))
    s2 = float(s1 * 1.6)
    prom = float(np.median(arr[:, 2]))

    details = {
        "n_input_rois": len(traces),
        "n_active_rois_used": len(per_roi_estimates),
        "sigma1_iqr": float(np.percentile(arr[:, 0], 75) - np.percentile(arr[:, 0], 25))
        if len(per_roi_estimates) > 1
        else 0.0,
        "prominence_iqr": float(np.percentile(arr[:, 2], 75) - np.percentile(arr[:, 2], 25))
        if len(per_roi_estimates) > 1
        else 0.0,
    }
    logger.info(
        f"Global Consensus DoG params ({details['n_active_rois_used']}/{details['n_input_rois']} active ROIs): "
        f"sigma1={s1:.2f}, sigma2={s2:.2f}, prominence={prom:.4f}"
    )
    return s1, s2, prom, details


def detect_events_scission(
    intensity_trace: np.ndarray,
    fps: float,
    roi_id: int,
    model_type: str = "l2",
    penalty_value: Optional[float] = None,
    penalty_factor: float = 3.0,
    min_size: int = 2,
    min_step_snr: float = 2.5,
    pair_steps: bool = True,
    max_duration_frames: Optional[int] = None,
) -> List[Event]:
    """
    Scission (step / plateau) change-point event detection via Pruned Exact Linear Time
    (PELT) in `ruptures`.

    Minimizes the penalized piecewise-constant cost:
        sum_{m=1}^{K+1} C(x_{t_{m-1}:t_m}) + beta * K

    When `penalty_value` is None, sets a noise-calibrated BIC-like penalty:
      - `model_type == 'l2'`: `beta = penalty_factor * sigma_hat^2 * ln(T)`
      - `model_type == 'rbf'`: `beta = penalty_factor * ln(T)`

    Upward level shifts exceeding `min_step_snr * sigma_hat` are paired with their
    subsequent recovery drop (if `pair_steps=True`) to produce duration-resolved
    step/plateau events, or emitted as instantaneous step transitions otherwise.
    """
    if intensity_trace is None or len(intensity_trace) < max(6, min_size * 3):
        return []
    if fps <= 0:
        raise ValueError(f"FPS must be positive, got {fps}.")

    try:
        import ruptures as rpt
    except ImportError:
        logger.warning("`ruptures` library not installed. Scission change-point detection skipped.")
        return []

    trace = np.asarray(intensity_trace, dtype=np.float64)
    n_samples = len(trace)
    noise_sigma = estimate_trace_noise_sigma(trace)
    if float(np.ptp(trace)) <= 1e-12:
        logger.info(f"ROI {roi_id}: Constant trace; Scission detected 0 events.")
        return []

    if penalty_value is None or penalty_value <= 0:
        if model_type == "l2":
            eff_sigma = noise_sigma if noise_sigma > 1e-12 else float(np.std(trace))
            pen = float(penalty_factor) * (eff_sigma ** 2) * math.log(max(n_samples, 2))
        else:
            pen = float(penalty_factor) * math.log(max(n_samples, 2))
    else:
        pen = float(penalty_value)

    try:
        algo = rpt.Pelt(model=model_type, min_size=max(1, int(min_size)), jump=1).fit(
            trace.reshape(-1, 1)
        )
        bkps = algo.predict(pen=pen)
    except Exception as e:
        logger.error(f"ROI {roi_id}: Error during Scission PELT analysis: {e}")
        return []

    # bkps ends with n_samples; build segment boundaries [0, b1, b2, ..., n_samples]
    bounds = [0] + [int(b) for b in bkps if 0 < int(b) < n_samples] + [n_samples]
    if len(bounds) <= 2:
        logger.info(f"ROI {roi_id}: Scission (pen={pen:.3f}) found 0 change points.")
        return []

    seg_means = [float(np.mean(trace[bounds[i] : bounds[i + 1]])) for i in range(len(bounds) - 1)]
    events: List[Event] = []

    i = 0
    while i < len(seg_means) - 1:
        delta = seg_means[i + 1] - seg_means[i]
        step_snr = (delta / noise_sigma) if noise_sigma > 1e-12 else delta

        if step_snr >= min_step_snr:
            start_f = bounds[i + 1]
            # Look for subsequent return drop if pairing into plateau events
            end_f = start_f
            paired = False
            if pair_steps:
                for j in range(i + 1, len(seg_means) - 1):
                    # Drop back toward pre-event level
                    if seg_means[j + 1] < seg_means[i + 1] - 0.5 * delta:
                        end_f = bounds[j + 1] - 1
                        i = j  # Advance past this plateau
                        paired = True
                        break
                if not paired:
                    end_f = n_samples - 1
                    i = len(seg_means) - 2

            end_f = max(start_f, end_f)
            dur_frames = end_f - start_f + 1
            if max_duration_frames is None or max_duration_frames <= 0 or dur_frames <= max_duration_frames:
                seg = trace[start_f : end_f + 1]
                peak_f = int(start_f + int(np.argmax(seg)))
                auc = float(np.trapezoid(np.maximum(seg - seg_means[i if not paired else 0], 0.0), dx=1.0 / fps))
                evt = Event(
                    start_time=start_f / fps,
                    end_time=(end_f + 1) / fps,
                    start_frame=start_f,
                    end_frame=end_f,
                    peak_frame=peak_f,
                    peak_time=peak_f / fps,
                    event_type=f"scission_{model_type}",
                    roi_id=roi_id,
                    strength=float(step_snr),
                    properties={
                        "step_amplitude": float(delta),
                        "step_snr": float(step_snr),
                        "penalty_used": float(pen),
                        "paired_plateau": paired,
                        "auc": auc,
                    },
                )
                events.append(evt)
        i += 1

    logger.info(
        f"ROI {roi_id}: Scission PELT ({model_type}, pen={pen:.3f}) found {len(events)} events."
    )
    return events


def detect_events_scisson_like_stub(
    intensity_trace: np.ndarray,
    fps: float,
    roi_id: int,
    model_type: str = "l2",
    penalty_value: Optional[float] = None,
) -> List[Event]:
    """Backward-compatible alias forwarding to the full `detect_events_scission` PELT implementation."""
    return detect_events_scission(
        intensity_trace=intensity_trace,
        fps=fps,
        roi_id=roi_id,
        model_type=model_type,
        penalty_value=penalty_value,
    )


def filter_duplicate_events(
    events: List[Event],
    min_separation_seconds: float,
    keep_policy: str = "strongest",
) -> List[Event]:
    """
    Temporal de-duplication / refractory non-maximum suppression (NMS).

    Args:
        events: Candidate events (from one or multiple detectors).
        min_separation_seconds: Minimum gap required between the end of one event and
            the start of another distinct event.
        keep_policy:
            - `"strongest"` (default): True strength-preserving NMS — sorts candidates by
              descending `event.strength` (SNR) and retains the strongest event whenever
              two candidates overlap or fall within `min_separation_seconds`.
            - `"earliest"`: Legacy chronological greedy filtering.

    Returns:
        Chronologically sorted list of distinct events.
    """
    if not events:
        return []

    min_sep = max(0.0, float(min_separation_seconds))

    if keep_policy == "earliest":
        sorted_events = sorted(events, key=lambda e: (e.start_time, e.end_time, e.event_type))
        kept: List[Event] = [sorted_events[0]]
        for cand in sorted_events[1:]:
            if cand.start_time >= (kept[-1].end_time + min_sep):
                kept.append(cand)
        logger.info(
            f"Filtered duplicates (earliest): {len(events)} -> {len(kept)} events (min_sep: {min_sep}s)."
        )
        return kept

    # Strength-preserving NMS
    ranked = sorted(
        events,
        key=lambda e: (-float(e.strength), float(e.start_time), float(e.duration), e.event_type),
    )
    kept = []
    for cand in ranked:
        conflict = False
        for acc in kept:
            # Disjoint by at least min_sep means either cand ends >= min_sep before acc starts
            # OR acc ends >= min_sep before cand starts
            separated = (cand.end_time + min_sep <= acc.start_time + 1e-9) or (
                acc.end_time + min_sep <= cand.start_time + 1e-9
            )
            if not separated:
                conflict = True
                break
        if not conflict:
            kept.append(cand)

    kept.sort(key=lambda e: (e.start_time, e.peak_time, e.end_time))
    logger.info(
        f"Filtered duplicates (strongest NMS): {len(events)} -> {len(kept)} events (min_sep: {min_sep}s)."
    )
    return kept


def compute_iei_statistics(events: Sequence[Event]) -> Dict[str, Optional[float]]:
    """
    Compute Inter-Event Interval (IEI) statistics from event peak times to characterize
    firing regularity vs. burst trains (`cv_iei > 1` indicates bursting).
    """
    if len(events) < 2:
        return {
            "n_intervals": 0,
            "mean_iei_s": None,
            "median_iei_s": None,
            "std_iei_s": None,
            "cv_iei": None,
        }
    times = np.sort(np.array([e.peak_time for e in events], dtype=np.float64))
    ieis = np.diff(times)
    mean_iei = float(np.mean(ieis))
    median_iei = float(np.median(ieis))
    std_iei = float(np.std(ieis, ddof=1)) if len(ieis) > 1 else 0.0
    cv_iei = (std_iei / mean_iei) if mean_iei > 1e-12 else None
    return {
        "n_intervals": int(len(ieis)),
        "mean_iei_s": mean_iei,
        "median_iei_s": median_iei,
        "std_iei_s": std_iei,
        "cv_iei": cv_iei,
    }


def normalize_event_rate(
    total_events: int,
    observation_duration_seconds: float,
    roi_area_sq_um: float,
) -> float:
    """Normalize event count to `events / s / um^2`."""
    if observation_duration_seconds <= 0 or roi_area_sq_um <= 0:
        logger.warning(
            f"Cannot normalize: duration ({observation_duration_seconds}s) "
            f"or area ({roi_area_sq_um} um^2) is non-positive."
        )
        return 0.0
    return float(total_events) / (float(observation_duration_seconds) * float(roi_area_sq_um))


def compute_roi_rate_stats(
    total_events: int,
    observation_duration_seconds: float,
    roi_area_sq_um: float,
    confidence: float = 0.95,
) -> Dict[str, float]:
    """Return normalized rate, Poisson SE, and exact Garwood Poisson CI for a single ROI."""
    return utilities.poisson_rate_uncertainty(
        event_count=total_events,
        observation_duration_seconds=observation_duration_seconds,
        roi_area_sq_um=roi_area_sq_um,
        confidence=confidence,
    )
