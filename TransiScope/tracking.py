# TransiScope/tracking.py
"""
Automated 2D spot/active-ROI detection and frame-by-frame Hungarian spot/ROI tracking.

Explicitly implements the 2D spatial stage of TransiScope v2.0:
- 2D Difference of Gaussians (DoG) using `mode='nearest'` (avoiding mirrored edge artifacts)
- Automated ROI proposal from temporal activity projections or a user-selected slice
- Optional automatic placement of a quiescent negative-control background ROI
- Frame-by-frame multi-object tracking via Hungarian assignment (`linear_sum_assignment`)
  with distance gating and gap closing
- Local centroid tracking of existing manually drawn ROIs across moving/drifting frames
"""

import logging
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.optimize import linear_sum_assignment
from skimage.feature import peak_local_max

logger = logging.getLogger(__name__)


def _robust_mad_sigma(arr: np.ndarray) -> float:
    """Estimate noise standard deviation robustly via Median Absolute Deviation."""
    flat = np.asarray(arr, dtype=np.float64).ravel()
    if flat.size == 0:
        return 0.0
    med = float(np.median(flat))
    mad = float(np.median(np.abs(flat - med)))
    sigma = 1.4826 * mad
    if sigma <= 1e-12:
        sigma = float(np.std(flat))
    return sigma


def dog_filter_2d(
    image: np.ndarray,
    sigma1: float = 1.2,
    sigma2: float = 2.5,
    mode: str = "nearest",
) -> np.ndarray:
    """
    2D Difference of Gaussians filter using `mode='nearest'` by default so bright
    structures on an image boundary do not induce mirrored reflection artifacts.
    """
    if sigma1 <= 0 or sigma2 <= sigma1:
        raise ValueError(f"Expected 0 < sigma1 < sigma2, got sigma1={sigma1}, sigma2={sigma2}.")
    img_f = np.asarray(image, dtype=np.float64)
    g1 = gaussian_filter(img_f, sigma=sigma1, mode=mode)
    g2 = gaussian_filter(img_f, sigma=sigma2, mode=mode)
    return g1 - g2


def detect_spots_2d(
    image: np.ndarray,
    sigma1: float = 1.2,
    sigma2: float = 2.5,
    threshold_sigma: float = 4.0,
    min_distance: int = 5,
    max_spots: int = 50,
    exclude_border: int = 2,
    mode: str = "nearest",
) -> List[Dict[str, float]]:
    """
    Detect bright blob-like spots in a single 2D frame or projection image using
    2D DoG (`mode='nearest'`) and MAD-calibrated local maxima detection.
    """
    dog = dog_filter_2d(image, sigma1=sigma1, sigma2=sigma2, mode=mode)
    med = float(np.median(dog))
    sigma_noise = _robust_mad_sigma(dog)
    if sigma_noise <= 1e-12:
        return []

    abs_thresh = med + float(threshold_sigma) * sigma_noise
    coords = peak_local_max(
        dog,
        min_distance=max(1, int(min_distance)),
        threshold_abs=abs_thresh,
        exclude_border=max(0, int(exclude_border)),
        num_peaks=int(max_spots) if max_spots and max_spots > 0 else np.inf,
    )

    spots: List[Dict[str, float]] = []
    h, w = image.shape[:2]
    for r, c in coords:
        # Subpixel quadratic / intensity-weighted refinement in 3x3 neighborhood
        r0, r1 = max(0, r - 1), min(h, r + 2)
        c0, c1 = max(0, c - 1), min(w, c + 2)
        patch = np.maximum(dog[r0:r1, c0:c1] - med, 0.0)
        total = float(np.sum(patch))
        if total > 0:
            rr, cc = np.mgrid[r0:r1, c0:c1]
            y_ref = float(np.sum(rr * patch) / total)
            x_ref = float(np.sum(cc * patch) / total)
        else:
            y_ref, x_ref = float(r), float(c)

        resp = float(dog[r, c])
        spots.append(
            {
                "y": y_ref,
                "x": x_ref,
                "response": resp,
                "snr": (resp - med) / sigma_noise,
                "radius_px": float(max(2.0, sigma2 * 1.5)),
            }
        )

    spots.sort(key=lambda s: s["snr"], reverse=True)
    return spots


def make_circle_polygon(
    center_y: float,
    center_x: float,
    radius_px: float,
    image_shape_hw: Tuple[int, int],
    n_vertices: int = 16,
) -> np.ndarray:
    """Create a closed-style `(n_vertices, 2)` polygon in `(row, col)` Napari coordinates."""
    h, w = image_shape_hw
    angles = np.linspace(0.0, 2.0 * np.pi, n_vertices, endpoint=False)
    ys = np.clip(center_y + radius_px * np.sin(angles), 0.0, float(h - 1))
    xs = np.clip(center_x + radius_px * np.cos(angles), 0.0, float(w - 1))
    return np.column_stack([ys, xs])


def detect_active_rois(
    image_stack: np.ndarray,
    method: str = "activity_map",
    sigma1: float = 1.2,
    sigma2: float = 2.5,
    threshold_sigma: float = 4.0,
    min_distance: int = 7,
    roi_radius_px: float = 4.5,
    max_rois: int = 20,
    reference_frame: int = 0,
    include_background_roi: bool = False,
) -> List[Dict[str, Any]]:
    """
    Automatically propose ROIs over active or bright spots in a 3D `(T, H, W)` stack.

    Args:
        method:
            - `"activity_map"`: temporal contrast map `P99(t) - median(t)` highlighting
              sites with genuine transient intensity increases.
            - `"max_projection"`: `max(t) - median(t)`.
            - `"reference_slice"`: 2D DoG spot detection on `image_stack[reference_frame]`.
        include_background_roi: If True, also appends a quiescent negative-control ROI
            placed at the lowest-activity patch away from detected spots.

    Returns:
        List of ROI specification dicts with `vertices`, `center_y`, `center_x`,
        `radius_px`, `snr`, `is_background`.
    """
    if image_stack is None or image_stack.ndim != 3:
        raise ValueError("image_stack must be 3D (T, H, W).")

    t_len, h, w = image_stack.shape
    # Subsample evenly if very long to keep projection responsive
    if t_len > 400 and method in ("activity_map", "max_projection"):
        idx = np.linspace(0, t_len - 1, 400, dtype=int)
        sub = np.asarray(image_stack[idx], dtype=np.float32)
    else:
        sub = np.asarray(image_stack, dtype=np.float32)

    if method == "activity_map":
        proj = np.percentile(sub, 99.0, axis=0) - np.median(sub, axis=0)
    elif method == "max_projection":
        proj = np.max(sub, axis=0) - np.median(sub, axis=0)
    elif method == "reference_slice":
        ref_idx = max(0, min(int(reference_frame), t_len - 1))
        proj = np.asarray(image_stack[ref_idx], dtype=np.float32)
    else:
        raise ValueError(f"Unknown auto-ROI method: {method}")

    exclude_border = max(2, int(np.ceil(roi_radius_px)))
    spots = detect_spots_2d(
        proj,
        sigma1=sigma1,
        sigma2=sigma2,
        threshold_sigma=threshold_sigma,
        min_distance=max(min_distance, int(np.ceil(roi_radius_px * 1.5))),
        max_spots=max_rois,
        exclude_border=exclude_border,
        mode="nearest",
    )

    proposals: List[Dict[str, Any]] = []
    for sp in spots:
        verts = make_circle_polygon(sp["y"], sp["x"], roi_radius_px, (h, w))
        proposals.append(
            {
                "vertices": verts,
                "center_y": sp["y"],
                "center_x": sp["x"],
                "radius_px": float(roi_radius_px),
                "snr": sp["snr"],
                "is_background": False,
            }
        )

    if include_background_roi and h > 2 * exclude_border + 2 and w > 2 * exclude_border + 2:
        # Smooth projection to find the most quiescent interior location far from detected spots
        smooth_act = gaussian_filter(np.abs(proj), sigma=max(2.0, roi_radius_px), mode="nearest")
        candidate_mask = np.ones((h, w), dtype=bool)
        candidate_mask[:exclude_border, :] = False
        candidate_mask[-exclude_border:, :] = False
        candidate_mask[:, :exclude_border] = False
        candidate_mask[:, -exclude_border:] = False

        yy, xx = np.ogrid[:h, :w]
        excl_r2 = (max(roi_radius_px * 3.0, float(min_distance))) ** 2
        for sp in spots:
            dist2 = (yy - sp["y"]) ** 2 + (xx - sp["x"]) ** 2
            candidate_mask &= dist2 >= excl_r2

        if np.any(candidate_mask):
            masked_act = np.where(candidate_mask, smooth_act, np.inf)
            bg_y, bg_x = np.unravel_index(int(np.argmin(masked_act)), (h, w))
            proposals.append(
                {
                    "vertices": make_circle_polygon(float(bg_y), float(bg_x), roi_radius_px, (h, w)),
                    "center_y": float(bg_y),
                    "center_x": float(bg_x),
                    "radius_px": float(roi_radius_px),
                    "snr": 0.0,
                    "is_background": True,
                }
            )

    logger.info(
        f"Auto-ROI detection ({method}) proposed {len(proposals)} ROIs "
        f"(background included={include_background_roi})."
    )
    return proposals


def track_spots_across_frames(
    image_stack: np.ndarray,
    sigma1: float = 1.2,
    sigma2: float = 2.5,
    threshold_sigma: float = 4.0,
    min_distance: int = 5,
    max_displacement_px: float = 8.0,
    max_gap_frames: int = 3,
    min_track_length: int = 5,
    max_spots_per_frame: int = 60,
    roi_radius_px: float = 4.5,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> List[Dict[str, Any]]:
    """
    Detect spots in every frame and link them into trajectories across the movie
    via Hungarian minimum-cost assignment (`scipy.optimize.linear_sum_assignment`)
    with distance gating and gap closing.

    Each returned track contains:
        - `track_id`: int (1-indexed)
        - `frames`: 1D int array of observed frame indices
        - `coords`: `(K, 2)` float array of observed `(y, x)` positions
        - `full_coords`: `(T, 2)` float array interpolated across gaps and held at endpoints
          so a full-length intensity trace can be extracted across all `T` frames
        - `anchor_frame`: int (first observed frame)
        - `radius_px`: float
        - `mean_snr`: float
    """
    if image_stack is None or image_stack.ndim != 3:
        raise ValueError("image_stack must be 3D (T, H, W).")

    t_len, h, w = image_stack.shape
    active_tracks: List[Dict[str, Any]] = []
    finished_tracks: List[Dict[str, Any]] = []
    next_tid = 1

    for t in range(t_len):
        spots = detect_spots_2d(
            image_stack[t],
            sigma1=sigma1,
            sigma2=sigma2,
            threshold_sigma=threshold_sigma,
            min_distance=min_distance,
            max_spots=max_spots_per_frame,
            exclude_border=2,
            mode="nearest",
        )

        # Retire tracks whose gap exceeded max_gap_frames
        still_active: List[Dict[str, Any]] = []
        for tr in active_tracks:
            if (t - tr["last_frame"]) > max_gap_frames + 1:
                finished_tracks.append(tr)
            else:
                still_active.append(tr)
        active_tracks = still_active

        matched_spot_indices = set()
        if active_tracks and spots:
            n_tr = len(active_tracks)
            n_sp = len(spots)
            # Large sentinel cost for disallowed pairings
            big_cost = max_displacement_px * 1e4 + 1e3
            cost = np.full((n_tr, n_sp), big_cost, dtype=np.float64)

            for i, tr in enumerate(active_tracks):
                last_y, last_x = tr["coords"][-1]
                dt = max(1, t - tr["last_frame"])
                # Allow modest scaling of search gate across brief gaps
                gate = max_displacement_px * np.sqrt(float(dt))
                for j, sp in enumerate(spots):
                    dist = float(np.hypot(sp["y"] - last_y, sp["x"] - last_x))
                    if dist <= gate:
                        cost[i, j] = dist

            row_ind, col_ind = linear_sum_assignment(cost)
            for r_i, c_j in zip(row_ind, col_ind):
                if cost[r_i, c_j] < big_cost * 0.5:
                    tr = active_tracks[r_i]
                    sp = spots[c_j]
                    tr["frames"].append(t)
                    tr["coords"].append((sp["y"], sp["x"]))
                    tr["snrs"].append(sp["snr"])
                    tr["last_frame"] = t
                    matched_spot_indices.add(c_j)

        # Start new tracks for unmatched detections
        for j, sp in enumerate(spots):
            if j not in matched_spot_indices:
                active_tracks.append(
                    {
                        "track_id": next_tid,
                        "frames": [t],
                        "coords": [(sp["y"], sp["x"])],
                        "snrs": [sp["snr"]],
                        "last_frame": t,
                    }
                )
                next_tid += 1

        if progress_callback and (t % 20 == 0 or t == t_len - 1):
            progress_callback(t + 1, t_len)

    all_raw_tracks = finished_tracks + active_tracks
    valid_tracks: List[Dict[str, Any]] = []
    reassigned_id = 1
    all_t = np.arange(t_len, dtype=np.float64)

    for tr in all_raw_tracks:
        if len(tr["frames"]) < min_track_length:
            continue
        frames_arr = np.asarray(tr["frames"], dtype=int)
        coords_arr = np.asarray(tr["coords"], dtype=np.float64)
        # Interpolate smoothly across internal gaps; hold endpoints outside [t_first, t_last]
        full_y = np.interp(all_t, frames_arr.astype(np.float64), coords_arr[:, 0])
        full_x = np.interp(all_t, frames_arr.astype(np.float64), coords_arr[:, 1])
        full_coords = np.column_stack(
            [np.clip(full_y, 0.0, h - 1.0), np.clip(full_x, 0.0, w - 1.0)]
        )
        valid_tracks.append(
            {
                "track_id": reassigned_id,
                "frames": frames_arr,
                "coords": coords_arr,
                "full_coords": full_coords,
                "anchor_frame": int(frames_arr[0]),
                "radius_px": float(roi_radius_px),
                "mean_snr": float(np.mean(tr["snrs"])),
                "n_detections": int(len(frames_arr)),
            }
        )
        reassigned_id += 1

    valid_tracks.sort(key=lambda tr: (tr["n_detections"], tr["mean_snr"]), reverse=True)
    for idx, tr in enumerate(valid_tracks, start=1):
        tr["track_id"] = idx

    logger.info(
        f"Spot tracking completed across {t_len} frames: {len(valid_tracks)} tracks "
        f"(min_length={min_track_length}, max_disp={max_displacement_px} px)."
    )
    return valid_tracks


def track_existing_rois(
    image_stack: np.ndarray,
    roi_centers: Dict[int, Tuple[float, float]],
    reference_frame: int = 0,
    search_radius_px: float = 8.0,
    sigma1: float = 1.0,
    sigma2: float = 2.5,
    min_snr: float = 2.5,
    smooth_sigma: float = 0.0,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Dict[int, np.ndarray]:
    """
    Track user-defined (or auto-detected) ROIs forward and backward from `reference_frame`
    by locating the brightest local 2D-DoG structure within `search_radius_px` of the
    previous frame's centroid.

    When a flashing spot temporarily fades below `min_snr`, the ROI holds its last
    confident position so it does not wander onto random background noise.

    Args:
        image_stack: 3D `(T, H, W)` image stack.
        roi_centers: Mapping `{roi_id: (center_y, center_x)}` at `reference_frame`.
        reference_frame: Starting frame where the ROI was drawn/anchored.
        search_radius_px: Maximum step displacement per frame (pixels).
        sigma1, sigma2: 2D DoG kernel parameters (`mode='nearest'`).
        min_snr: Minimum local DoG SNR required to update the ROI position.
        smooth_sigma: Optional 1D Gaussian temporal smoothing (`mode='nearest'`) on `(y(t), x(t))`.

    Returns:
        Mapping `{roi_id: trajectory}` where `trajectory` has shape `(T, 2)` `(y(t), x(t))`.
    """
    if image_stack is None or image_stack.ndim != 3:
        raise ValueError("image_stack must be 3D (T, H, W).")

    t_len, h, w = image_stack.shape
    ref_t = max(0, min(int(reference_frame), t_len - 1))
    roi_ids = list(roi_centers.keys())
    trajectories: Dict[int, np.ndarray] = {
        rid: np.zeros((t_len, 2), dtype=np.float64) for rid in roi_ids
    }
    if not roi_ids:
        return trajectories

    for rid in roi_ids:
        trajectories[rid][ref_t] = roi_centers[rid]

    rad = max(2, int(np.ceil(search_radius_px)))

    def _update_step(frame_idx: int, prev_idx: int):
        dog = dog_filter_2d(image_stack[frame_idx], sigma1=sigma1, sigma2=sigma2, mode="nearest")
        med = float(np.median(dog))
        noise = _robust_mad_sigma(dog)

        for rid in roi_ids:
            py, px = trajectories[rid][prev_idx]
            if noise <= 1e-12:
                trajectories[rid][frame_idx] = (py, px)
                continue

            r0 = max(0, int(np.floor(py)) - rad)
            r1 = min(h, int(np.ceil(py)) + rad + 1)
            c0 = max(0, int(np.floor(px)) - rad)
            c1 = min(w, int(np.ceil(px)) + rad + 1)
            patch = dog[r0:r1, c0:c1]
            if patch.size == 0:
                trajectories[rid][frame_idx] = (py, px)
                continue

            # Circular distance mask within search_radius_px
            yy, xx = np.mgrid[r0:r1, c0:c1]
            in_circle = ((yy - py) ** 2 + (xx - px) ** 2) <= (search_radius_px ** 2)
            if not np.any(in_circle):
                trajectories[rid][frame_idx] = (py, px)
                continue

            masked_patch = np.where(in_circle, patch, -np.inf)
            local_flat_idx = int(np.argmax(masked_patch))
            pk_r_rel, pk_c_rel = np.unravel_index(local_flat_idx, patch.shape)
            pk_r, pk_c = r0 + pk_r_rel, c0 + pk_c_rel
            peak_val = float(dog[pk_r, pk_c])
            peak_snr = (peak_val - med) / noise

            if peak_snr >= min_snr:
                # 3x3 intensity-weighted subpixel centroid around local maximum
                sr0, sr1 = max(0, pk_r - 1), min(h, pk_r + 2)
                sc0, sc1 = max(0, pk_c - 1), min(w, pk_c + 2)
                sub = np.maximum(dog[sr0:sr1, sc0:sc1] - med, 0.0)
                wsum = float(np.sum(sub))
                if wsum > 0:
                    syy, sxx = np.mgrid[sr0:sr1, sc0:sc1]
                    ny = float(np.sum(syy * sub) / wsum)
                    nx = float(np.sum(sxx * sub) / wsum)
                else:
                    ny, nx = float(pk_r), float(pk_c)
                trajectories[rid][frame_idx] = (
                    float(np.clip(ny, 0.0, h - 1.0)),
                    float(np.clip(nx, 0.0, w - 1.0)),
                )
            else:
                trajectories[rid][frame_idx] = (py, px)

    steps_done = 1
    # Forward pass
    for t in range(ref_t + 1, t_len):
        _update_step(t, t - 1)
        steps_done += 1
        if progress_callback and (steps_done % 20 == 0 or steps_done == t_len):
            progress_callback(steps_done, t_len)

    # Backward pass
    for t in range(ref_t - 1, -1, -1):
        _update_step(t, t + 1)
        steps_done += 1
        if progress_callback and (steps_done % 20 == 0 or steps_done == t_len):
            progress_callback(steps_done, t_len)

    if smooth_sigma and smooth_sigma > 0.0 and t_len >= 5:
        for rid in roi_ids:
            trajectories[rid][:, 0] = np.clip(
                gaussian_filter1d(trajectories[rid][:, 0], sigma=smooth_sigma, mode="nearest"),
                0.0,
                h - 1.0,
            )
            trajectories[rid][:, 1] = np.clip(
                gaussian_filter1d(trajectories[rid][:, 1], sigma=smooth_sigma, mode="nearest"),
                0.0,
                w - 1.0,
            )

    logger.info(
        f"Tracked {len(roi_ids)} existing ROIs from anchor frame {ref_t} across {t_len} frames."
    )
    return trajectories


def tracks_to_napari_array(
    trajectories_by_id: Dict[int, np.ndarray],
    start_frame_offset: int = 0,
) -> np.ndarray:
    """
    Convert `{roi_id: (T, 2) array of (y, x)}` into Napari's `Tracks` layer format
    `(N_total, 4)` with columns `[track_id, t, y, x]`.
    """
    blocks: List[np.ndarray] = []
    for tid in sorted(trajectories_by_id.keys()):
        traj = np.asarray(trajectories_by_id[tid], dtype=np.float64)
        if traj.ndim != 2 or traj.shape[1] != 2 or len(traj) == 0:
            continue
        t_col = np.arange(len(traj), dtype=np.float64) + float(start_frame_offset)
        id_col = np.full(len(traj), float(tid), dtype=np.float64)
        blocks.append(np.column_stack([id_col, t_col, traj[:, 0], traj[:, 1]]))
    if not blocks:
        return np.empty((0, 4), dtype=np.float64)
    return np.vstack(blocks)
