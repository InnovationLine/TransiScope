# TransiScope/roi_handler.py
"""
Region of Interest (ROI) representation, dynamic frame-by-frame tracking support,
vectorized intensity extraction, local annulus background subtraction, rolling
baseline F0 / dF/F0 computation, and CSV import/export.
"""

import csv
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import percentile_filter
from shapely.geometry import Polygon
from skimage.draw import polygon as draw_polygon
from skimage.morphology import dilation, disk

logger = logging.getLogger(__name__)


class ROI:
    """Represents a static or frame-by-frame tracked 2D Region of Interest."""

    def __init__(
        self,
        id: int,
        vertices: np.ndarray,
        image_shape: Tuple[int, int, int],
        shape_index: int,
        is_background: bool = False,
    ):
        """
        Args:
            id: Unique integer identifier for the ROI.
            vertices: `(N, 2)` array of `(row/y, col/x)` vertices.
            image_shape: `(T, H, W)` shape of the image stack.
            shape_index: Current index of the shape in Napari's Shapes layer.
            is_background: Optional tag denoting a negative-control background ROI.
        """
        self.id = int(id)
        self.creation_time = datetime.now()
        self.vertices = np.asarray(vertices, dtype=np.float64)
        self.shape_index = int(shape_index)
        self.is_background = bool(is_background)
        self.image_height = int(image_shape[1])
        self.image_width = int(image_shape[2])
        self.mask: Optional[np.ndarray] = None
        self._bbox: Optional[Tuple[int, int, int, int]] = None
        self._sub_mask: Optional[np.ndarray] = None
        self._rel_rows: Optional[np.ndarray] = None
        self._rel_cols: Optional[np.ndarray] = None
        self._centroid: Tuple[float, float] = (0.0, 0.0)
        self._area_pixels: float = 0.0
        self._area_sq_um: Optional[float] = None
        self._pixel_size_um: Optional[float] = None
        self.properties: Dict[str, Any] = {"name": f"ROI_{id}"}

        # Optional per-frame center trajectory `(T, 2)` of `(y(t), x(t))`
        self.trajectory: Optional[np.ndarray] = None
        self.anchor_frame: int = 0

        if self.vertices.ndim != 2 or self.vertices.shape[1] != 2:
            raise ValueError(
                f"Vertices must be an N_points x 2 array. Got shape {self.vertices.shape}"
            )
        self._create_mask()
        self._calculate_area_pixels()

    @property
    def is_tracked(self) -> bool:
        return self.trajectory is not None and len(self.trajectory) > 0

    @property
    def centroid(self) -> Tuple[float, float]:
        return self._centroid

    def _create_mask(self):
        """Rasterize ROI polygon vertices into a boolean mask, tight bbox, and relative pixel offsets."""
        rows = np.clip(self.vertices[:, 0], 0, self.image_height - 1)
        cols = np.clip(self.vertices[:, 1], 0, self.image_width - 1)

        rr, cc = draw_polygon(rows, cols, shape=(self.image_height, self.image_width))
        self.mask = np.zeros((self.image_height, self.image_width), dtype=bool)
        if len(rr) > 0:
            self.mask[rr, cc] = True
            r0, r1 = int(rr.min()), int(rr.max()) + 1
            c0, c1 = int(cc.min()), int(cc.max()) + 1
            self._bbox = (r0, r1, c0, c1)
            self._sub_mask = self.mask[r0:r1, c0:c1]
            cy, cx = float(np.mean(rr)), float(np.mean(cc))
            self._centroid = (cy, cx)
            self._rel_rows = rr - int(round(cy))
            self._rel_cols = cc - int(round(cx))
        else:
            # Handle sub-pixel tiny shapes by snapping centroid to a single pixel
            cy = float(np.mean(rows)) if len(rows) > 0 else 0.0
            cx = float(np.mean(cols)) if len(cols) > 0 else 0.0
            ri = int(np.clip(round(cy), 0, self.image_height - 1))
            ci = int(np.clip(round(cx), 0, self.image_width - 1))
            if self.vertices.shape[0] >= 3:
                self.mask[ri, ci] = True
                self._bbox = (ri, ri + 1, ci, ci + 1)
                self._sub_mask = self.mask[ri : ri + 1, ci : ci + 1]
                self._rel_rows = np.array([0], dtype=int)
                self._rel_cols = np.array([0], dtype=int)
            else:
                self._bbox = None
                self._sub_mask = None
                self._rel_rows = np.array([], dtype=int)
                self._rel_cols = np.array([], dtype=int)
            self._centroid = (cy, cx)

    def _calculate_area_pixels(self):
        """Calculate ROI area in pixels from rasterized mask (or Shapely fallback)."""
        if self.vertices.shape[0] < 3:
            self._area_pixels = 0.0
            logger.warning(f"ROI {self.id} has fewer than 3 vertices. Area set to 0.")
            return

        if self.mask is not None:
            self._area_pixels = float(np.sum(self.mask))
        else:
            try:
                poly = Polygon(self.vertices[:, ::-1])
                self._area_pixels = float(poly.area)
            except Exception as e:
                logger.error(f"Error calculating area for ROI {self.id}: {e}")
                self._area_pixels = 0.0

    def update_vertices(self, new_vertices: np.ndarray):
        """Update ROI polygon geometry (e.g. after moving/resizing in Napari) and recompute mask/area."""
        arr = np.asarray(new_vertices, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"Vertices must be N x 2, got {arr.shape}")
        self.vertices = arr
        self._create_mask()
        self._calculate_area_pixels()
        if self._pixel_size_um is not None and self._pixel_size_um > 0:
            self.set_area_physical(self._pixel_size_um)

    def set_trajectory(self, trajectory: Optional[np.ndarray], anchor_frame: int = 0):
        """Attach (or clear with `None`) a `(T, 2)` frame-by-frame `(y(t), x(t))` trajectory."""
        if trajectory is None:
            self.trajectory = None
            self.anchor_frame = 0
            return
        arr = np.asarray(trajectory, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"Trajectory must be (T, 2), got {arr.shape}")
        self.trajectory = arr
        self.anchor_frame = int(anchor_frame)

    @property
    def area_pixels(self) -> float:
        return self._area_pixels

    def set_area_physical(self, pixel_size_um: float):
        """Calculate and set physical ROI area in um^2 (assuming square pixels)."""
        self._pixel_size_um = float(pixel_size_um)
        if self._area_pixels is not None and pixel_size_um > 0:
            self._area_sq_um = float(self._area_pixels) * (float(pixel_size_um) ** 2)
        else:
            self._area_sq_um = 0.0
            if pixel_size_um <= 0:
                logger.warning(
                    f"Pixel size ({pixel_size_um} um) must be positive to calculate physical area."
                )

    @property
    def area_sq_um(self) -> Optional[float]:
        return self._area_sq_um

    def _build_local_annulus_offsets(
        self, bg_gap_px: int = 1, bg_ring_width_px: int = 3
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Precompute relative `(dr, dc)` offsets of the concentric background annulus."""
        if self.mask is None or not np.any(self.mask):
            return np.array([], dtype=int), np.array([], dtype=int)

        r0, r1, c0, c1 = self._bbox
        pad = int(bg_gap_px + bg_ring_width_px + 2)
        sub_h = (r1 - r0) + 2 * pad
        sub_w = (c1 - c0) + 2 * pad
        local_mask = np.zeros((sub_h, sub_w), dtype=bool)
        local_mask[pad : pad + (r1 - r0), pad : pad + (c1 - c0)] = self._sub_mask

        inner = dilation(local_mask, disk(bg_gap_px)) if bg_gap_px > 0 else local_mask
        outer = dilation(local_mask, disk(bg_gap_px + bg_ring_width_px))
        ring = outer & (~inner)
        ring_r, ring_c = np.nonzero(ring)
        cy_local = int(round(self._centroid[0])) - r0 + pad
        cx_local = int(round(self._centroid[1])) - c0 + pad
        return ring_r - cy_local, ring_c - cx_local

    def get_mean_intensity_trace(
        self,
        image_stack: np.ndarray,
        frame_slice: Optional[Tuple[int, int]] = None,
    ) -> Optional[np.ndarray]:
        """
        Compute mean fluorescence intensity within the ROI for each frame.
        Uses tight bounding-box vectorized slicing for static ROIs and translated
        masks when a per-frame `trajectory` is attached.
        """
        if self.mask is None or image_stack is None:
            logger.warning(f"Cannot get intensity trace for ROI {self.id}: Mask or stack is None.")
            return None
        if image_stack.ndim != 3:
            logger.error(f"Image stack must be 3D (T, H, W). Got {image_stack.ndim}D.")
            return None
        if image_stack.shape[1:] != self.mask.shape:
            logger.error(
                f"Image stack dimensions {image_stack.shape[1:]} mismatch ROI mask {self.mask.shape}."
            )
            return None

        t_total = image_stack.shape[0]
        t_start, t_end = (0, t_total) if frame_slice is None else frame_slice
        t_start = max(0, min(int(t_start), t_total - 1))
        t_end = max(t_start + 1, min(int(t_end), t_total))
        n_frames = t_end - t_start

        if self._area_pixels <= 0 or self._bbox is None or self._sub_mask is None:
            logger.warning(f"ROI {self.id} has zero area in mask. Returning zeros.")
            return np.zeros(n_frames, dtype=np.float64)

        try:
            # Tracked ROI path: translate relative pixel offsets per frame
            if self.is_tracked and len(self.trajectory) >= t_end:
                h, w = self.image_height, self.image_width
                trace = np.zeros(n_frames, dtype=np.float64)
                dr = self._rel_rows
                dc = self._rel_cols
                for idx, t in enumerate(range(t_start, t_end)):
                    cy = int(round(self.trajectory[t, 0]))
                    cx = int(round(self.trajectory[t, 1]))
                    rr = dr + cy
                    cc = dc + cx
                    valid = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
                    if np.any(valid):
                        trace[idx] = float(np.mean(image_stack[t][rr[valid], cc[valid]]))
                return trace

            # Fast vectorized path for static ROI using tight bounding box
            r0, r1, c0, c1 = self._bbox
            sub_stack = np.asarray(image_stack[t_start:t_end, r0:r1, c0:c1], dtype=np.float64)
            return np.mean(sub_stack[:, self._sub_mask], axis=1)
        except Exception as e:
            logger.error(f"Error calculating mean intensity trace for ROI {self.id}: {e}")
            return None

    def extract_traces(
        self,
        image_stack: np.ndarray,
        fps: float = 10.0,
        use_local_background: bool = True,
        bg_gap_px: int = 1,
        bg_ring_width_px: int = 3,
        exclude_mask: Optional[np.ndarray] = None,
        baseline_window_s: float = 15.0,
        baseline_percentile: float = 20.0,
        frame_slice: Optional[Tuple[int, int]] = None,
    ) -> Optional[Dict[str, np.ndarray]]:
        """
        Extract complete raw, local-background-subtracted, rolling-baseline `F0`,
        `dF`, and `dF/F0` intensity traces for this ROI.

        Returns:
            Dict with keys: `'time_s'`, `'raw'`, `'bg'`, `'corrected'`, `'F0'`, `'dF'`, `'dFF0'`.
        """
        raw = self.get_mean_intensity_trace(image_stack, frame_slice=frame_slice)
        if raw is None:
            return None

        t_total, h, w = image_stack.shape
        t_start, t_end = (0, t_total) if frame_slice is None else frame_slice
        t_start = max(0, min(int(t_start), t_total - 1))
        t_end = max(t_start + 1, min(int(t_end), t_total))
        n_frames = len(raw)
        time_s = np.arange(n_frames, dtype=np.float64) / float(fps) if fps > 0 else np.arange(n_frames, dtype=np.float64)

        bg = np.zeros(n_frames, dtype=np.float64)
        if use_local_background and self.mask is not None and np.any(self.mask):
            if self.is_tracked and len(self.trajectory) >= t_end:
                ring_dr, ring_dc = self._build_local_annulus_offsets(bg_gap_px, bg_ring_width_px)
                if len(ring_dr) > 0:
                    for idx, t in enumerate(range(t_start, t_end)):
                        cy = int(round(self.trajectory[t, 0]))
                        cx = int(round(self.trajectory[t, 1]))
                        rr = ring_dr + cy
                        cc = ring_dc + cx
                        valid = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
                        if exclude_mask is not None:
                            valid_idx = np.where(valid)[0]
                            keep = ~exclude_mask[rr[valid_idx], cc[valid_idx]]
                            rr_v, cc_v = rr[valid_idx[keep]], cc[valid_idx[keep]]
                        else:
                            rr_v, cc_v = rr[valid], cc[valid]
                        if len(rr_v) > 0:
                            bg[idx] = float(np.median(image_stack[t][rr_v, cc_v]))
            else:
                inner = dilation(self.mask, disk(bg_gap_px)) if bg_gap_px > 0 else self.mask
                outer = dilation(self.mask, disk(bg_gap_px + bg_ring_width_px))
                ring_mask = outer & (~inner)
                if exclude_mask is not None:
                    ring_mask = ring_mask & (~exclude_mask)
                if np.any(ring_mask):
                    rr, cc = np.nonzero(ring_mask)
                    r0, r1 = int(rr.min()), int(rr.max()) + 1
                    c0, c1 = int(cc.min()), int(cc.max()) + 1
                    sub_ring = ring_mask[r0:r1, c0:c1]
                    sub_stack = np.asarray(image_stack[t_start:t_end, r0:r1, c0:c1], dtype=np.float64)
                    bg = np.median(sub_stack[:, sub_ring], axis=1)

        corrected = raw - bg if use_local_background else raw.copy()

        # Rolling percentile baseline F0(t) removes photobleaching and slow drift
        if n_frames >= 5:
            win_frames = int(round(float(baseline_window_s) * float(fps))) if fps > 0 else 15
            win_frames = max(5, min(win_frames, n_frames))
            if win_frames % 2 == 0 and win_frames < n_frames:
                win_frames += 1
            f0 = percentile_filter(
                corrected,
                percentile=float(baseline_percentile),
                size=win_frames,
                mode="nearest",
            )
            # Raw rolling baseline for safe dF/F0 normalization denominator
            f0_raw = percentile_filter(
                raw,
                percentile=float(baseline_percentile),
                size=win_frames,
                mode="nearest",
            )
        else:
            f0 = np.full(n_frames, float(np.median(corrected)), dtype=np.float64)
            f0_raw = np.full(n_frames, float(np.median(raw)), dtype=np.float64)

        df = corrected - f0
        # Prevent division blow-up in dark background ROIs where F0 ≈ 0:
        # use the larger of |F0_corrected|, |F0_raw|, or a small floor (1.0 intensity unit).
        denom = np.maximum(np.maximum(np.abs(f0), np.abs(f0_raw)), 1.0)
        dff0 = df / denom

        return {
            "time_s": time_s,
            "raw": raw,
            "bg": bg,
            "corrected": corrected,
            "F0": f0,
            "dF": df,
            "dFF0": dff0,
        }


class ROIManager:
    """Manages a collection of static and tracked ROIs with Napari synchronization & CSV I/O."""

    def __init__(self, image_shape_thw: Tuple[int, int, int]):
        self.rois: Dict[int, ROI] = {}
        self.next_roi_id = 1
        self.image_shape_thw = tuple(int(x) for x in image_shape_thw)

    def add_roi(
        self,
        vertices: np.ndarray,
        shape_index: int = -1,
        roi_id: Optional[int] = None,
        is_background: bool = False,
    ) -> Optional[ROI]:
        try:
            assigned_id = int(roi_id) if roi_id is not None else self.next_roi_id
            if shape_index < 0:
                shape_index = len(self.rois)
            roi = ROI(
                assigned_id,
                vertices,
                self.image_shape_thw,
                shape_index,
                is_background=is_background,
            )
            self.rois[assigned_id] = roi
            if assigned_id >= self.next_roi_id:
                self.next_roi_id = assigned_id + 1
            logger.info(
                f"Added ROI {roi.id} (Shape index: {shape_index}) with {len(vertices)} vertices."
            )
            return roi
        except ValueError as ve:
            logger.error(f"Failed to add ROI: {ve}")
            return None
        except Exception as e:
            logger.error(f"Unexpected error adding ROI: {e}")
            return None

    def get_roi_by_shape_index(self, shape_index: int) -> Optional[ROI]:
        for roi in self.rois.values():
            if roi.shape_index == shape_index:
                return roi
        return None

    def get_roi(self, roi_id: int) -> Optional[ROI]:
        return self.rois.get(int(roi_id))

    def remove_roi(self, roi_id: int) -> bool:
        rid = int(roi_id)
        if rid in self.rois:
            removed_idx = self.rois[rid].shape_index
            del self.rois[rid]
            # Shift shape_index down for ROIs after the deleted shape to match Napari's contiguous list
            for r in self.rois.values():
                if r.shape_index > removed_idx:
                    r.shape_index -= 1
            logger.info(f"Removed ROI {rid} (former shape index {removed_idx}).")
            return True
        logger.warning(f"ROI {rid} not found for removal.")
        return False

    def clear(self):
        self.rois.clear()
        self.next_roi_id = 1

    def get_all_rois(self) -> List[ROI]:
        return [self.rois[k] for k in sorted(self.rois.keys())]

    def get_combined_mask(self, exclude_roi_id: Optional[int] = None) -> np.ndarray:
        """Union boolean mask of all ROIs (optionally excluding one ROI ID)."""
        combined = np.zeros((self.image_shape_thw[1], self.image_shape_thw[2]), dtype=bool)
        for rid, roi in self.rois.items():
            if exclude_roi_id is not None and rid == exclude_roi_id:
                continue
            if roi.mask is not None:
                combined |= roi.mask
        return combined

    def sync_with_shapes_data(
        self,
        shapes_data: List[np.ndarray],
        existing_roi_ids: Optional[List[Optional[int]]] = None,
        pixel_size_um: Optional[float] = None,
    ) -> Tuple[List[ROI], List[int], List[ROI]]:
        """
        Full bidirectional synchronization between Napari's `shapes_layer.data`
        and `ROIManager`:
        - Handles newly drawn shapes
        - Handles edited / moved / resized shapes (recomputing masks and areas)
        - Handles deleted shapes cleanly while preserving original ROI IDs of survivors

        Args:
            shapes_data: List of `(N, 2)` vertex arrays from Napari Shapes layer.
            existing_roi_ids: Parallel list of ROI IDs from `shapes_layer.features['roi_id']`
                (entries may be `None`, `""`, or invalid for newly drawn shapes).
            pixel_size_um: Optional pixel size for updating newly created/edited ROIs.

        Returns:
            `(added_rois, deleted_roi_ids, modified_rois)`
        """
        added: List[ROI] = []
        modified: List[ROI] = []
        seen_ids = set()

        for idx, verts in enumerate(shapes_data):
            raw_id = None
            if existing_roi_ids is not None and idx < len(existing_roi_ids):
                val = existing_roi_ids[idx]
                try:
                    if val is not None and str(val).strip() != "" and int(val) > 0:
                        raw_id = int(val)
                except (ValueError, TypeError):
                    raw_id = None

            if raw_id is not None and raw_id in self.rois and raw_id not in seen_ids:
                roi_obj = self.rois[raw_id]
                roi_obj.shape_index = idx
                seen_ids.add(raw_id)
                verts_arr = np.asarray(verts, dtype=np.float64)
                if (
                    verts_arr.shape != roi_obj.vertices.shape
                    or not np.allclose(verts_arr, roi_obj.vertices, atol=1e-4)
                ):
                    roi_obj.update_vertices(verts_arr)
                    if pixel_size_um and pixel_size_um > 0:
                        roi_obj.set_area_physical(pixel_size_um)
                    modified.append(roi_obj)
            else:
                roi_obj = self.add_roi(verts, shape_index=idx)
                if roi_obj is not None:
                    if pixel_size_um and pixel_size_um > 0:
                        roi_obj.set_area_physical(pixel_size_um)
                    seen_ids.add(roi_obj.id)
                    added.append(roi_obj)

        deleted_ids = [rid for rid in list(self.rois.keys()) if rid not in seen_ids]
        for rid in deleted_ids:
            del self.rois[rid]
            logger.info(f"Synced deletion of ROI {rid} from Shapes layer.")

        return added, deleted_ids, modified

    def export_rois_to_csv(self, file_path: str) -> bool:
        """Export ROI polygon vertices and metadata to UTF-8-SIG CSV."""
        if not self.rois:
            logger.warning("No ROIs to export.")
            return False

        try:
            with open(file_path, "w", newline="", encoding="utf-8-sig") as csvfile:
                csv_writer = csv.writer(csvfile)
                header = [
                    "roi_id",
                    "creation_timestamp",
                    "vertex_index",
                    "axis-0 (y)",
                    "axis-1 (x)",
                    "is_background",
                ]
                csv_writer.writerow(header)

                for _, roi in sorted(self.rois.items()):
                    timestamp_str = roi.creation_time.strftime("%Y-%m-%d %H:%M:%S")
                    for vertex_idx, vertex in enumerate(roi.vertices):
                        csv_writer.writerow(
                            [
                                roi.id,
                                timestamp_str,
                                vertex_idx,
                                float(vertex[0]),
                                float(vertex[1]),
                                int(roi.is_background),
                            ]
                        )

            logger.info(f"Successfully exported {len(self.rois)} ROIs to {file_path}")
            return True
        except Exception as e:
            logger.error(f"Error exporting ROIs CSV {file_path}: {e}")
            return False

    def import_rois_from_csv(
        self, file_path: str, pixel_size_um: Optional[float] = None, clear_existing: bool = True
    ) -> List[ROI]:
        """
        Import ROIs previously exported with `export_rois_to_csv` for exact cross-session
        reproducibility.
        """
        grouped: Dict[int, List[Tuple[int, float, float, bool]]] = {}
        try:
            with open(file_path, "r", newline="", encoding="utf-8-sig") as csvfile:
                reader = csv.DictReader(csvfile)
                for row in reader:
                    rid = int(row["roi_id"])
                    vidx = int(row["vertex_index"])
                    y_val = float(row["axis-0 (y)"])
                    x_val = float(row["axis-1 (x)"])
                    is_bg = bool(int(row.get("is_background", 0) or 0))
                    grouped.setdefault(rid, []).append((vidx, y_val, x_val, is_bg))
        except Exception as e:
            logger.error(f"Failed to import ROIs from CSV {file_path}: {e}")
            return []

        if clear_existing:
            self.clear()

        imported: List[ROI] = []
        for idx, rid in enumerate(sorted(grouped.keys())):
            pts = sorted(grouped[rid], key=lambda p: p[0])
            verts = np.array([[p[1], p[2]] for p in pts], dtype=np.float64)
            is_bg = pts[0][3]
            roi_obj = self.add_roi(verts, shape_index=len(self.rois), roi_id=rid, is_background=is_bg)
            if roi_obj is not None:
                if pixel_size_um and pixel_size_um > 0:
                    roi_obj.set_area_physical(pixel_size_um)
                imported.append(roi_obj)

        logger.info(f"Imported {len(imported)} ROIs from {file_path}")
        return imported

    def update_image_shape(self, new_image_shape_thw: Tuple[int, int, int]):
        self.image_shape_thw = tuple(int(x) for x in new_image_shape_thw)
        logger.info(f"ROIManager image shape updated to {self.image_shape_thw}")
