# TransiScope/registration.py
"""
Whole-video subpixel lateral drift stabilization for time-lapse fluorescence microscopy.

Addresses lateral stage drift and slow sample movement prior to ROI intensity
extraction using subpixel phase cross-correlation (skimage.registration) and
nearest-border interpolation (mode='nearest') to prevent edge-reflection artifacts.
"""

import csv
import logging
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
from scipy.ndimage import shift as ndi_shift
from skimage.registration import phase_cross_correlation

logger = logging.getLogger(__name__)


def estimate_drift_shifts(
    image_stack: np.ndarray,
    reference_mode: str = "median_initial",
    reference_frame: int = 0,
    initial_frames: int = 10,
    upsample_factor: int = 10,
    max_shift_px: Optional[float] = None,
    normalization: Optional[str] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> np.ndarray:
    """
    Estimate per-frame subpixel translational shifts `(dy, dx)` needed to align
    each frame `t` to a common coordinate reference.

    Args:
        image_stack: 3D greyscale image stack `(T, H, W)`.
        reference_mode:
            - `"median_initial"`: median of the first `initial_frames` frames (robust to shot noise).
            - `"frame"`: single reference frame at `reference_frame`.
            - `"sequential"`: incremental frame-to-frame registration chained across `t`
              (handles large cumulative drift or slowly changing fluorescence morphology).
        reference_frame: Anchor frame index (used when `reference_mode == "frame"`).
        initial_frames: Number of initial frames to median-combine for `"median_initial"`.
        upsample_factor: Subpixel precision factor (10 => 0.1 px resolution).
        max_shift_px: Optional clamp on shift magnitude per step (pixels).
        normalization: `phase_cross_correlation` normalization (`None` is recommended for
            noisy fluorescence microscopy; `'phase'` can amplify high-frequency shot noise).
        progress_callback: Optional callback `(current, total)`.

    Returns:
        `shifts`: Float64 array of shape `(T, 2)` with `(dy, dx)` shifts such that
        `scipy.ndimage.shift(image_stack[t], shifts[t])` aligns frame `t` to the reference.
    """
    if image_stack is None or image_stack.ndim != 3:
        raise ValueError("image_stack must be a 3D array (T, H, W).")

    n_frames = image_stack.shape[0]
    shifts = np.zeros((n_frames, 2), dtype=np.float64)
    if n_frames <= 1:
        return shifts

    if reference_mode == "frame":
        ref_idx = max(0, min(int(reference_frame), n_frames - 1))
        ref_img = np.asarray(image_stack[ref_idx], dtype=np.float32)
    elif reference_mode == "median_initial":
        k = max(1, min(int(initial_frames), n_frames))
        ref_img = np.median(np.asarray(image_stack[:k], dtype=np.float32), axis=0)
    elif reference_mode == "sequential":
        ref_img = np.asarray(image_stack[0], dtype=np.float32)
    else:
        raise ValueError(f"Unknown reference_mode: {reference_mode}")

    cumulative = np.zeros(2, dtype=np.float64)

    for t in range(n_frames):
        if reference_mode == "sequential":
            if t == 0:
                shifts[0] = (0.0, 0.0)
            else:
                prev_img = np.asarray(image_stack[t - 1], dtype=np.float32)
                curr_img = np.asarray(image_stack[t], dtype=np.float32)
                step_shift, _, _ = phase_cross_correlation(
                    prev_img,
                    curr_img,
                    upsample_factor=upsample_factor,
                    normalization=normalization,
                )
                step_shift = np.asarray(step_shift, dtype=np.float64)
                if max_shift_px is not None and max_shift_px > 0:
                    mag = float(np.hypot(step_shift[0], step_shift[1]))
                    if mag > max_shift_px:
                        step_shift = step_shift * (max_shift_px / mag)
                cumulative = cumulative + step_shift
                shifts[t] = cumulative
        else:
            curr_img = np.asarray(image_stack[t], dtype=np.float32)
            frame_shift, _, _ = phase_cross_correlation(
                ref_img,
                curr_img,
                upsample_factor=upsample_factor,
                normalization=normalization,
            )
            frame_shift = np.asarray(frame_shift, dtype=np.float64)
            if max_shift_px is not None and max_shift_px > 0:
                mag = float(np.hypot(frame_shift[0], frame_shift[1]))
                if mag > max_shift_px:
                    frame_shift = frame_shift * (max_shift_px / mag)
            shifts[t] = frame_shift

        if progress_callback and (t % 20 == 0 or t == n_frames - 1):
            progress_callback(t + 1, n_frames)

    return shifts


def apply_drift_correction(
    image_stack: np.ndarray,
    shifts: np.ndarray,
    order: int = 1,
    mode: str = "nearest",
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> np.ndarray:
    """
    Warp every frame in `image_stack` by `(dy, dx) = shifts[t]` using nearest-border
    extrapolation (`mode='nearest'`) and preserve the original dtype without overflow.
    """
    if image_stack is None or image_stack.ndim != 3:
        raise ValueError("image_stack must be a 3D array (T, H, W).")
    if shifts.shape != (image_stack.shape[0], 2):
        raise ValueError(f"shifts shape {shifts.shape} does not match ({image_stack.shape[0]}, 2).")

    n_frames = image_stack.shape[0]
    orig_dtype = image_stack.dtype
    is_int = np.issubdtype(orig_dtype, np.integer)
    if is_int:
        dinfo = np.iinfo(orig_dtype)
        min_val, max_val = float(dinfo.min), float(dinfo.max)
    else:
        min_val, max_val = None, None

    stabilized = np.empty(image_stack.shape, dtype=orig_dtype)

    for t in range(n_frames):
        dy, dx = float(shifts[t, 0]), float(shifts[t, 1])
        if abs(dy) < 1e-6 and abs(dx) < 1e-6:
            stabilized[t] = image_stack[t]
        else:
            warped = ndi_shift(
                np.asarray(image_stack[t], dtype=np.float32),
                shift=(dy, dx),
                order=order,
                mode=mode,
            )
            if is_int:
                warped = np.clip(np.rint(warped), min_val, max_val)
            stabilized[t] = warped.astype(orig_dtype)

        if progress_callback and (t % 20 == 0 or t == n_frames - 1):
            progress_callback(t + 1, n_frames)

    return stabilized


def stabilize_stack(
    image_stack: np.ndarray,
    reference_mode: str = "median_initial",
    reference_frame: int = 0,
    initial_frames: int = 10,
    upsample_factor: int = 10,
    max_shift_px: Optional[float] = None,
    normalization: Optional[str] = None,
    order: int = 1,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Estimate and apply subpixel drift stabilization in one call.

    Returns:
        `(stabilized_stack, shifts, summary_metrics)`
    """
    n_frames = image_stack.shape[0]

    def _p1(done: int, total: int):
        if progress_callback:
            progress_callback(done, total * 2)

    def _p2(done: int, total: int):
        if progress_callback:
            progress_callback(n_frames + done, total * 2)

    shifts = estimate_drift_shifts(
        image_stack,
        reference_mode=reference_mode,
        reference_frame=reference_frame,
        initial_frames=initial_frames,
        upsample_factor=upsample_factor,
        max_shift_px=max_shift_px,
        normalization=normalization,
        progress_callback=_p1 if progress_callback else None,
    )
    stabilized = apply_drift_correction(
        image_stack,
        shifts,
        order=order,
        mode="nearest",
        progress_callback=_p2 if progress_callback else None,
    )

    mags = np.hypot(shifts[:, 0], shifts[:, 1])
    step_diffs = np.diff(shifts, axis=0) if n_frames > 1 else np.zeros((1, 2))
    step_mags = np.hypot(step_diffs[:, 0], step_diffs[:, 1])

    summary = {
        "max_shift_px": float(np.max(mags)) if mags.size else 0.0,
        "rms_shift_px": float(np.sqrt(np.mean(mags ** 2))) if mags.size else 0.0,
        "net_drift_px": float(mags[-1]) if mags.size else 0.0,
        "total_path_px": float(np.sum(step_mags)) if n_frames > 1 else 0.0,
    }
    logger.info(
        f"Drift stabilization ({reference_mode}) complete: "
        f"max={summary['max_shift_px']:.2f} px, rms={summary['rms_shift_px']:.2f} px, "
        f"net={summary['net_drift_px']:.2f} px."
    )
    return stabilized, shifts, summary


def export_shifts_to_csv(
    file_path: str,
    shifts: np.ndarray,
    fps: float,
    pixel_size_um: float,
) -> bool:
    """Export estimated drift shifts `(frame, time_s, dy_px, dx_px, dy_um, dx_um, mag_um)` to CSV."""
    try:
        with open(file_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["frame", "time_s", "dy_px", "dx_px", "dy_um", "dx_um", "magnitude_um"])
            for t in range(len(shifts)):
                dy, dx = float(shifts[t, 0]), float(shifts[t, 1])
                dy_um, dx_um = dy * pixel_size_um, dx * pixel_size_um
                mag_um = float(np.hypot(dy_um, dx_um))
                time_s = t / fps if fps > 0 else float(t)
                writer.writerow([
                    t,
                    f"{time_s:.6f}",
                    f"{dy:.4f}",
                    f"{dx:.4f}",
                    f"{dy_um:.6f}",
                    f"{dx_um:.6f}",
                    f"{mag_um:.6f}",
                ])
        logger.info(f"Exported drift shift table to {file_path}")
        return True
    except Exception as e:
        logger.error(f"Failed to export drift shifts CSV {file_path}: {e}")
        return False
