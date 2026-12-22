# TransiScope/simulation.py
"""
Synthetic fluorescence trace and 2D+T microscopy movie generators for
ground-truth validation and quantitative benchmarking (TransiScope v2.0).

Provides:
- 1D fluorescence traces with Gaussian flashes, bi-exponential transients,
  finite-duration step/plateau events, burst trains, photobleaching,
  baseline drift, and Poisson-Gaussian shot/readout noise.
- 2D+T simulated microscopy stacks with diffraction-limited puncta,
  global subpixel stage drift, independently moving vesicles, cell-like
  background, photobleaching, and known ground-truth event catalogs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class GroundTruthEvent:
    """Ground-truth fluorescence transient event."""

    roi_id: int
    onset_frame: float
    peak_frame: float
    offset_frame: float
    duration_frames: float
    amplitude: float
    shape: str = "biexponential"
    snr: float = 0.0


@dataclass
class SyntheticTraceResult:
    """Output bundle from 1D synthetic fluorescence trace generation."""

    trace: np.ndarray
    clean_signal: np.ndarray
    baseline: np.ndarray
    noise_sigma: float
    fps: float
    events: List[GroundTruthEvent] = field(default_factory=list)


@dataclass
class SyntheticMovieResult:
    """Output bundle from 2D+T simulated microscopy movie generation."""

    stack: np.ndarray
    true_shifts: np.ndarray  # (T, 2) applied (dy, dx) stage drift
    spot_trajectories: Dict[int, np.ndarray]  # spot_id -> (T, 2) (y, x) in observed movie coords
    spot_base_positions: Dict[int, Tuple[float, float]]  # spot_id -> (y0, x0) at frame 0
    spot_radii: Dict[int, float]
    bg_center: Tuple[float, float]
    ground_truth_events: List[GroundTruthEvent]
    fps: float
    pixel_size_um: float


def _make_event_waveform(
    t: np.ndarray,
    center: float,
    amplitude: float,
    shape: str,
    width_frames: float,
    decay_frames: Optional[float] = None,
) -> Tuple[np.ndarray, float, float, float]:
    """
    Build a single unit-checked event waveform on discrete frame grid ``t``.

    Returns ``(waveform, onset_frame, peak_frame, offset_frame)``.
    """
    w = np.zeros_like(t, dtype=np.float64)
    shape_l = shape.lower()

    if shape_l == "gaussian":
        sigma = max(0.5, float(width_frames) / 2.35482)
        w = amplitude * np.exp(-0.5 * ((t - center) / sigma) ** 2)
        onset = center - 0.5 * width_frames
        peak = center
        offset = center + 0.5 * width_frames
        return w, float(onset), float(peak), float(offset)

    if shape_l == "biexponential":
        tau_rise = max(0.35, float(width_frames) * 0.25)
        tau_decay = max(1.0, float(decay_frames if decay_frames is not None else width_frames * 1.15))
        dt = t - center
        mask = dt > 0.0
        raw = np.zeros_like(t, dtype=np.float64)
        raw[mask] = np.exp(-dt[mask] / tau_decay) - np.exp(-dt[mask] / tau_rise)
        # Exact analytical time-to-peak
        if abs(tau_decay - tau_rise) > 1e-6:
            t_peak_rel = (tau_rise * tau_decay / (tau_decay - tau_rise)) * np.log(tau_decay / tau_rise)
        else:
            t_peak_rel = tau_rise
        peak_val = max(
            1e-9,
            float(np.exp(-t_peak_rel / tau_decay) - np.exp(-t_peak_rel / tau_rise)),
        )
        w = amplitude * (raw / peak_val)
        onset = center
        peak = center + t_peak_rel
        offset = center + t_peak_rel + tau_decay * np.log(2.0)
        return w, float(onset), float(peak), float(offset)

    if shape_l == "step":
        dur = max(3.0, float(width_frames))
        edge = 0.6
        onset = center
        offset = center + dur
        rise = 0.5 * (1.0 + np.tanh((t - onset) / edge))
        fall = 0.5 * (1.0 - np.tanh((t - offset) / edge))
        w = amplitude * rise * fall
        peak = center + 0.5 * dur
        return w, float(onset), float(peak), float(offset)

    raise ValueError(f"Unsupported event shape '{shape}'. Use 'gaussian', 'biexponential', or 'step'.")


def generate_synthetic_trace(
    n_frames: int = 300,
    fps: float = 10.0,
    n_events: int = 8,
    snr: float = 6.0,
    noise_sigma: float = 2.0,
    baseline_level: float = 100.0,
    bleach_tau_frames: Optional[float] = 600.0,
    drift_amplitude: float = 0.0,
    event_shape: str = "biexponential",
    width_frames: float = 4.0,
    min_spacing_frames: int = 15,
    burst_pairs: int = 0,
    burst_spacing_frames: int = 6,
    poisson_shot_noise: bool = True,
    roi_id: int = 1,
    seed: Optional[int] = 42,
) -> SyntheticTraceResult:
    """
    Generate a 1D synthetic fluorescence trace with exact ground-truth events.

    Parameters
    ----------
    n_frames : int
        Number of frames ``T``.
    fps : float
        Sampling rate in frames per second.
    n_events : int
        Number of discrete transient events (0 creates a pure-noise control).
    snr : float
        Target signal-to-noise ratio ``amplitude / effective_noise_sigma``.
    noise_sigma : float
        Base Gaussian readout noise standard deviation.
    baseline_level : float
        Initial baseline fluorescence ``F0(0)``.
    bleach_tau_frames : float or None
        Exponential photobleaching time constant in frames (``None`` disables).
    drift_amplitude : float
        Peak-to-peak amplitude of low-frequency sinusoidal baseline drift.
    event_shape : {'gaussian', 'biexponential', 'step', 'mixed'}
        Morphology of simulated fluorescence events.
    width_frames : float
        Characteristic FWHM (Gaussian), rise/decay scale (biexponential), or
        plateau duration (step) in frames.
    min_spacing_frames : int
        Minimum center-to-center spacing between isolated events.
    burst_pairs : int
        Optional number of closely spaced doublet bursts (``burst_spacing_frames`` apart).
    burst_spacing_frames : int
        Frame separation inside burst doublets.
    poisson_shot_noise : bool
        If True, add heteroscedastic shot-noise scaling proportional to ``sqrt(signal)``
        calibrated so baseline total noise equals ``noise_sigma``.
    roi_id : int
        ROI identifier attached to ``GroundTruthEvent`` records.
    seed : int or None
        Random seed for deterministic reproducibility.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_frames, dtype=np.float64)

    # 1. Baseline with optional exponential photobleaching and slow drift
    if bleach_tau_frames is not None and bleach_tau_frames > 0:
        baseline = baseline_level * (0.35 + 0.65 * np.exp(-t / float(bleach_tau_frames)))
    else:
        baseline = np.full(n_frames, float(baseline_level), dtype=np.float64)

    if drift_amplitude > 0.0:
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        baseline = baseline + 0.5 * float(drift_amplitude) * np.sin(2.0 * np.pi * t / max(60.0, n_frames * 0.85) + phase)

    # 2. Sample well-separated event centers within interior margin
    margin_left = max(10, int(np.ceil(width_frames * 1.5)))
    margin_right = max(12, int(np.ceil(width_frames * 2.5)))
    if margin_left + margin_right >= n_frames:
        margin_left, margin_right = 4, 4

    centers: List[float] = []
    if n_events > 0:
        attempts = 0
        target_isolated = max(0, int(n_events) - int(burst_pairs))
        while len(centers) < target_isolated and attempts < 5000:
            attempts += 1
            cand = float(rng.integers(margin_left, max(margin_left + 1, n_frames - margin_right)))
            if all(abs(cand - c) >= min_spacing_frames for c in centers):
                centers.append(cand)
        # Add optional burst doublets paired after existing centers
        burst_added = 0
        for base_c in list(centers):
            if burst_added >= int(burst_pairs):
                break
            cand = base_c + float(burst_spacing_frames)
            if cand < n_frames - margin_right and all(abs(cand - c) >= max(1.0, float(burst_spacing_frames) - 0.5) for c in centers):
                centers.append(cand)
                burst_added += 1
        centers.sort()

    # 3. Synthesize event waveforms
    clean_events = np.zeros(n_frames, dtype=np.float64)
    gt_events: List[GroundTruthEvent] = []
    amplitude_base = float(snr) * float(noise_sigma)

    shapes_pool = ("gaussian", "biexponential", "step")
    for idx, c in enumerate(centers):
        shape_i = shapes_pool[idx % len(shapes_pool)] if event_shape.lower() == "mixed" else event_shape.lower()
        amp_i = amplitude_base * float(rng.uniform(0.9, 1.1))
        w_i = width_frames if shape_i != "step" else max(8.0, float(width_frames))
        wave, onset, peak, offset = _make_event_waveform(t, c, amp_i, shape_i, w_i)
        clean_events += wave
        gt_events.append(
            GroundTruthEvent(
                roi_id=int(roi_id),
                onset_frame=onset,
                peak_frame=peak,
                offset_frame=offset,
                duration_frames=max(1.0, offset - onset),
                amplitude=amp_i,
                shape=shape_i,
                snr=float(amp_i / max(noise_sigma, 1e-9)),
            )
        )

    clean_signal = baseline + clean_events

    # 4. Realistic Poisson-Gaussian noise calibrated so baseline std ≈ noise_sigma
    if poisson_shot_noise:
        readout_sigma = float(noise_sigma) * 0.5
        shot_var_base = max(0.0, float(noise_sigma) ** 2 - readout_sigma ** 2)
        gain = shot_var_base / max(float(baseline_level), 1.0)
        per_frame_sigma = np.sqrt(readout_sigma ** 2 + gain * np.maximum(clean_signal, 1.0))
        noise = rng.normal(0.0, per_frame_sigma)
    else:
        noise = rng.normal(0.0, float(noise_sigma), size=n_frames)

    trace = clean_signal + noise

    return SyntheticTraceResult(
        trace=trace,
        clean_signal=clean_signal,
        baseline=baseline,
        noise_sigma=float(noise_sigma),
        fps=float(fps),
        events=gt_events,
    )


def generate_synthetic_movie(
    n_frames: int = 160,
    height: int = 128,
    width: int = 128,
    fps: float = 10.0,
    pixel_size_um: float = 0.16,
    n_spots: int = 5,
    events_per_spot: int = 4,
    event_snr: float = 7.0,
    spot_sigma_px: float = 2.0,
    stage_drift_px: Tuple[float, float] = (5.0, -4.0),
    independent_motion_px: float = 0.0,
    bleach_tau_frames: Optional[float] = 500.0,
    readout_noise: float = 3.0,
    seed: Optional[int] = 123,
) -> SyntheticMovieResult:
    """
    Generate a 2D+T simulated fluorescence microscopy stack with known ground
    truth for validating registration, tracking, auto-ROI detection, and
    downstream event detection.

    Parameters
    ----------
    n_frames, height, width : int
        Movie dimensions ``(T, H, W)``.
    fps : float
        Frame rate in Hz.
    pixel_size_um : float
        Spatial calibration in micrometers per pixel.
    n_spots : int
        Number of active flashing puncta.
    events_per_spot : int
        Number of ground-truth transients per active spot.
    event_snr : float
        Peak SNR of each spot flash averaged over the circular ROI aperture.
    spot_sigma_px : float
        Gaussian PSF standard deviation of each punctum in pixels.
    stage_drift_px : tuple of (float, float)
        Total linear + sinusoidal global lateral drift ``(total_dy, total_dx)``
        across the movie. Set ``(0.0, 0.0)`` for a stationary field of view.
    independent_motion_px : float
        Additional per-spot independent drift amplitude (pixels) simulating
        moving vesicles or migrating cells.
    bleach_tau_frames : float or None
        Exponential photobleaching time constant in frames.
    readout_noise : float
        Per-pixel camera noise standard deviation.
    seed : int or None
        Deterministic RNG seed.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    t = np.arange(n_frames, dtype=np.float64)
    frac = t / max(1.0, n_frames - 1.0)

    # 1. Global stage drift trajectory (dy, dx) with smooth linear + slight wobble
    dy_total, dx_total = float(stage_drift_px[0]), float(stage_drift_px[1])
    true_shifts = np.zeros((n_frames, 2), dtype=np.float64)
    if abs(dy_total) > 0 or abs(dx_total) > 0:
        true_shifts[:, 0] = dy_total * frac + 0.35 * np.sin(2.0 * np.pi * frac)
        true_shifts[:, 1] = dx_total * frac + 0.35 * np.cos(2.0 * np.pi * frac) - 0.35

    # 2. Place well-separated active spots inside safe interior margin
    margin = int(max(18, np.ceil(abs(dy_total) + abs(dx_total) + abs(independent_motion_px) + 12)))
    margin = min(margin, min(height, width) // 4)
    spot_base: Dict[int, Tuple[float, float]] = {}
    spot_radii: Dict[int, float] = {}
    spot_trajs: Dict[int, np.ndarray] = {}
    spot_clean_traces: Dict[int, np.ndarray] = {}
    all_gt_events: List[GroundTruthEvent] = []

    roi_radius = max(3.5, float(spot_sigma_px) * 2.0)
    # Approximate number of pixels in ROI aperture so ROI-averaged noise ≈ readout_noise / sqrt(N_px)
    n_px_roi = max(1.0, np.pi * (roi_radius ** 2))
    roi_noise_sigma = float(readout_noise) / np.sqrt(n_px_roi)
    # Mean value of a 2D Gaussian with sigma inside r = 2*sigma is ~0.43 of peak
    psf_aperture_factor = 0.43
    peak_amp_pixel = (float(event_snr) * roi_noise_sigma) / psf_aperture_factor
    # Ensure flashes also stand out visibly at single-pixel scale
    peak_amp_pixel = max(peak_amp_pixel, float(event_snr) * float(readout_noise) * 0.85)

    placed: List[Tuple[float, float]] = []
    min_dist = max(16.0, roi_radius * 4.5)
    attempts = 0
    while len(placed) < int(n_spots) and attempts < 5000:
        attempts += 1
        cy = float(rng.uniform(margin, height - margin))
        cx = float(rng.uniform(margin, width - margin))
        if all(np.hypot(cy - py, cx - px) >= min_dist for py, px in placed):
            placed.append((cy, cx))

    # Choose a guaranteed quiescent background location far from all spots
    bg_center = (float(margin), float(margin))
    best_bg_dist = -1.0
    for gy in np.linspace(margin, height - margin, 10):
        for gx in np.linspace(margin, width - margin, 10):
            dmin = min((np.hypot(gy - py, gx - px) for py, px in placed), default=999.0)
            if dmin > best_bg_dist:
                best_bg_dist = dmin
                bg_center = (float(gy), float(gx))

    # Build per-spot trajectories and temporal event waveforms
    for s_idx, (y0, x0) in enumerate(placed, start=1):
        spot_base[s_idx] = (y0, x0)
        spot_radii[s_idx] = roi_radius

        # Independent spot motion (in cell/specimen coordinates)
        ind_dy = np.zeros(n_frames, dtype=np.float64)
        ind_dx = np.zeros(n_frames, dtype=np.float64)
        if independent_motion_px > 0.0:
            angle = float(rng.uniform(0.0, 2.0 * np.pi))
            ind_dy = float(independent_motion_px) * np.sin(angle) * frac + rng.normal(0.0, 0.08, n_frames).cumsum() * 0.15
            ind_dx = float(independent_motion_px) * np.cos(angle) * frac + rng.normal(0.0, 0.08, n_frames).cumsum() * 0.15

        traj = np.column_stack(
            [
                y0 + true_shifts[:, 0] + ind_dy,
                x0 + true_shifts[:, 1] + ind_dx,
            ]
        )
        spot_trajs[s_idx] = traj

        # Generate ground-truth event times for this spot
        tr_res = generate_synthetic_trace(
            n_frames=n_frames,
            fps=fps,
            n_events=events_per_spot,
            snr=1.0,
            noise_sigma=peak_amp_pixel,
            baseline_level=0.0,
            bleach_tau_frames=None,
            event_shape="biexponential",
            width_frames=4.0,
            min_spacing_frames=max(14, n_frames // max(events_per_spot + 2, 4)),
            poisson_shot_noise=False,
            roi_id=s_idx,
            seed=int(rng.integers(0, 1_000_000)),
        )
        spot_clean_traces[s_idx] = tr_res.clean_signal
        for ev in tr_res.events:
            ev.snr = float(event_snr)
            all_gt_events.append(ev)

    # 3. Render 2D+T frames with textured cell-like background (gives rich spatial
    #    frequency content for subpixel phase cross-correlation registration!)
    stack = np.zeros((n_frames, height, width), dtype=np.float32)
    cell_cy, cell_cx = height * 0.5, width * 0.5
    # Static fiducial cellular landmarks (e.g., cell membrane / organelles) that
    # move strictly with the global stage drift
    n_landmarks = 12
    lm_y = rng.uniform(margin * 0.7, height - margin * 0.7, size=n_landmarks)
    lm_x = rng.uniform(margin * 0.7, width - margin * 0.7, size=n_landmarks)
    lm_sig = rng.uniform(3.0, 6.5, size=n_landmarks)
    lm_amp = rng.uniform(14.0, 26.0, size=n_landmarks)

    for frame_idx in range(n_frames):
        dy_f, dx_f = true_shifts[frame_idx]
        bleach = (
            0.45 + 0.55 * np.exp(-frame_idx / float(bleach_tau_frames))
            if (bleach_tau_frames is not None and bleach_tau_frames > 0)
            else 1.0
        )

        # Broad cell silhouette shifting with stage
        cy_s = cell_cy + dy_f
        cx_s = cell_cx + dx_f
        frame = 20.0 + 35.0 * bleach * np.exp(
            -(((yy - cy_s) / (height * 0.34)) ** 2 + ((xx - cx_s) / (width * 0.34)) ** 2)
        )

        # Textured intracellular landmarks shifting with stage
        for ly, lx, ls, la in zip(lm_y, lm_x, lm_sig, lm_amp):
            frame += (la * bleach) * np.exp(
                -0.5 * (((yy - (ly + dy_f)) ** 2 + (xx - (lx + dx_f)) ** 2) / (ls ** 2))
            )

        # Active flashing puncta (basal dim punctum + bright transient flashes)
        for s_idx, traj in spot_trajs.items():
            sy, sx = traj[frame_idx]
            basal_amp = 18.0 * bleach
            flash_amp = float(spot_clean_traces[s_idx][frame_idx]) * bleach
            frame += (basal_amp + flash_amp) * np.exp(
                -0.5 * (((yy - sy) ** 2 + (xx - sx) ** 2) / (spot_sigma_px ** 2))
            )

        # Camera shot + readout noise
        shot_std = np.sqrt(np.maximum(frame, 1.0) * 0.12 + float(readout_noise) ** 2)
        noisy = frame + rng.normal(0.0, shot_std)
        stack[frame_idx] = np.clip(noisy, 0.0, 65535.0).astype(np.float32)

    return SyntheticMovieResult(
        stack=stack,
        true_shifts=true_shifts,
        spot_trajectories=spot_trajs,
        spot_base_positions=spot_base,
        spot_radii=spot_radii,
        bg_center=bg_center,
        ground_truth_events=all_gt_events,
        fps=float(fps),
        pixel_size_um=float(pixel_size_um),
    )
