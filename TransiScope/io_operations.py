# TransiScope/io_operations.py
"""
Memory-efficient media loading and structured CSV/JSON export utilities.

Supports:
- Video formats via OpenCV: .avi, .mov, .mp4, .mkv, .m4v
- Multi-page / 3D / OME / ImageJ TIFF stacks via tifffile (with optional lazy memmap/dask)
- Single-pass greyscale loading to avoid duplicating RGB + greyscale copies in RAM
- Export of Event CSV, ROI Summary CSV (including 0-event ROIs), Time-Traces CSV,
  and Run Metadata JSON for full reproducibility.
"""

import csv
import json
import logging
import os
import shutil
import subprocess
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import tifffile

logger = logging.getLogger(__name__)

SUPPORTED_VIDEO_EXTENSIONS = (".avi", ".mov", ".mp4", ".mkv", ".m4v")
SUPPORTED_TIFF_EXTENSIONS = (".tif", ".tiff")


def _extract_tiff_metadata(tif: tifffile.TiffFile, default_fps: float) -> Tuple[float, Optional[float]]:
    """Extract FPS and optional pixel size (µm/pixel) from ImageJ/OME TIFF metadata."""
    actual_fps = float(default_fps)
    pixel_size_um: Optional[float] = None

    ij = getattr(tif, "imagej_metadata", None) or {}
    if isinstance(ij, dict):
        if "finterval" in ij and ij["finterval"] and float(ij["finterval"]) > 0:
            actual_fps = 1.0 / float(ij["finterval"])
        elif "fps" in ij and ij["fps"] and float(ij["fps"]) > 0:
            actual_fps = float(ij["fps"])

    # Try XResolution tag if unit is micrometer/um
    try:
        page0 = tif.pages[0]
        xres_tag = page0.tags.get("XResolution")
        if xres_tag is not None:
            val = xres_tag.value
            if isinstance(val, tuple) and len(val) == 2 and val[0] > 0 and val[1] > 0:
                px_per_unit = float(val[0]) / float(val[1])
                unit = str(ij.get("unit", "")).lower() if isinstance(ij, dict) else ""
                if unit in ("um", "µm", "micron", "microns", "micrometer", "micrometers"):
                    pixel_size_um = 1.0 / px_per_unit
    except Exception:
        pass

    return actual_fps, pixel_size_um


def _frame_to_grey(frame: np.ndarray) -> np.ndarray:
    """Convert a single 2D or 3D BGR/BGRA frame to a 2D greyscale array."""
    if frame.ndim == 2:
        return frame
    if frame.ndim == 3:
        channels = frame.shape[2]
        if channels == 3:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if channels == 4:
            return cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
        if channels == 1:
            return frame[:, :, 0]
        return np.mean(frame, axis=2).astype(frame.dtype)
    raise ValueError(f"Unsupported frame shape: {frame.shape}")


def _find_ffmpeg_executable() -> Optional[str]:
    """Locate a working ffmpeg executable on PATH or via imageio-ffmpeg."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _decode_video_via_ffmpeg(
    file_path: str,
    height: int,
    width: int,
    as_greyscale: bool,
) -> Optional[Any]:
    """
    Fallback video decoder using an external `ffmpeg` pipe.
    Bypasses OpenCV's internal `swscaler` bug on odd-height/odd-width `yuv420p`
    QuickTime `.mov`/`.mp4` files (which otherwise emit `Slice parameters 0, H are invalid`
    and return all-zero black frames).
    """
    ffmpeg_exe = _find_ffmpeg_executable()
    if not ffmpeg_exe or height <= 0 or width <= 0:
        return None

    pix_fmt = "gray" if as_greyscale else "bgr24"
    channels = 1 if as_greyscale else 3
    frame_bytes = height * width * channels

    cmd = [
        ffmpeg_exe,
        "-nostdin",
        "-loglevel",
        "error",
        "-i",
        file_path,
        "-f",
        "rawvideo",
        "-pix_fmt",
        pix_fmt,
        "-",
    ]
    try:
        raw = subprocess.check_output(cmd)
    except Exception as exc:
        logger.warning(f"ffmpeg fallback decode failed for {file_path}: {exc}")
        return None

    n_frames = len(raw) // frame_bytes
    if n_frames <= 0:
        return None

    buf = np.frombuffer(raw[: n_frames * frame_bytes], dtype=np.uint8)
    if as_greyscale:
        return buf.reshape((n_frames, height, width)).copy()
    arr = buf.reshape((n_frames, height, width, 3)).copy()
    return [arr[i] for i in range(n_frames)]


def load_video(
    file_path: str,
    as_greyscale: bool = False,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Tuple[Optional[Any], Optional[Dict[str, Any]]]:
    """
    Loads a video file (.avi, .mov, .mp4, .mkv, .m4v) via OpenCV (with automatic
    ffmpeg fallback for odd-dimension QuickTime/MP4 `yuv420p` streams).

    When `as_greyscale=True`, converts each frame on-the-fly directly into a single
    contiguous `(T, H, W)` array, reducing peak memory usage by ~4x compared to
    keeping a list of full-color frames plus a separate greyscale copy.
    """
    try:
        cap = cv2.VideoCapture(file_path)
        if not cap.isOpened():
            logger.error(f"Error: Could not open video file: {file_path}")
            return None, None

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        height_meta = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        width_meta = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)

        ext = os.path.splitext(file_path)[1].lstrip(".").upper() or "VIDEO"
        needs_odd_dim_ffmpeg = (
            file_path.lower().endswith((".mov", ".mp4", ".m4v", ".mkv"))
            and height_meta > 0
            and width_meta > 0
            and ((height_meta % 2 == 1) or (width_meta % 2 == 1))
        )

        if needs_odd_dim_ffmpeg:
            cap.release()
            ff_result = _decode_video_via_ffmpeg(file_path, height_meta, width_meta, as_greyscale=as_greyscale)
            if ff_result is not None:
                fps_detected = fps > 0.0
                if not fps_detected:
                    fps = 10.0
                if as_greyscale:
                    actual_count, actual_h, actual_w = ff_result.shape
                    if progress_callback:
                        progress_callback(actual_count, actual_count)
                    metadata = {
                        "file_path": file_path,
                        "fps": fps,
                        "fps_from_metadata": fps_detected,
                        "frame_count": actual_count,
                        "height": actual_h,
                        "width": actual_w,
                        "dtype": str(ff_result.dtype),
                        "original_format": ext,
                        "lazy_loaded": False,
                    }
                    logger.info(
                        f"Loaded greyscale video (ffmpeg pipe) {file_path}: Frames={actual_count}, "
                        f"FPS={fps:.3f}, Dimensions={actual_h}x{actual_w}, dtype={ff_result.dtype}"
                    )
                    return ff_result, metadata
                else:
                    actual_count = len(ff_result)
                    actual_h, actual_w = ff_result[0].shape[:2]
                    if progress_callback:
                        progress_callback(actual_count, actual_count)
                    metadata = {
                        "file_path": file_path,
                        "fps": fps,
                        "fps_from_metadata": fps_detected,
                        "frame_count": actual_count,
                        "height": actual_h,
                        "width": actual_w,
                        "original_format": ext,
                        "lazy_loaded": False,
                    }
                    return ff_result, metadata
            # Re-open OpenCV if ffmpeg was unavailable
            cap = cv2.VideoCapture(file_path)

        if as_greyscale:
            stack: Optional[np.ndarray] = None
            overflow_frames: List[np.ndarray] = []
            idx = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                grey = _frame_to_grey(frame)
                if stack is None:
                    h, w = grey.shape
                    if frame_count_meta > 0:
                        try:
                            stack = np.empty((frame_count_meta, h, w), dtype=grey.dtype)
                        except MemoryError:
                            logger.error(f"Insufficient memory to allocate stack ({frame_count_meta}, {h}, {w}).")
                            cap.release()
                            return None, None
                    else:
                        stack = np.empty((0, h, w), dtype=grey.dtype)

                if idx < stack.shape[0]:
                    stack[idx] = grey
                else:
                    overflow_frames.append(grey)
                idx += 1
                if progress_callback and (idx % 50 == 0 or idx == frame_count_meta):
                    progress_callback(idx, max(frame_count_meta, idx))

            cap.release()

            if idx == 0 or stack is None:
                logger.warning(f"No frames extracted from {file_path}.")
                return None, None

            if overflow_frames:
                extra = np.stack(overflow_frames, axis=0)
                final_stack = np.concatenate([stack, extra], axis=0) if stack.shape[0] > 0 else extra
            elif idx < stack.shape[0]:
                final_stack = stack[:idx].copy()
            else:
                final_stack = stack

            actual_count, actual_h, actual_w = final_stack.shape
            fps_detected = fps > 0.0
            if not fps_detected:
                logger.warning(f"Video {file_path} reported FPS={fps}; defaulting to 10.0 FPS (user-editable).")
                fps = 10.0

            metadata: Dict[str, Any] = {
                "file_path": file_path,
                "fps": fps,
                "fps_from_metadata": fps_detected,
                "frame_count": actual_count,
                "height": actual_h,
                "width": actual_w,
                "dtype": str(final_stack.dtype),
                "original_format": ext,
                "lazy_loaded": False,
            }
            logger.info(
                f"Loaded greyscale video {file_path}: Frames={actual_count}, "
                f"FPS={fps:.3f}, Dimensions={actual_h}x{actual_w}, dtype={final_stack.dtype}"
            )
            return final_stack, metadata

        # Legacy mode: list of raw frames
        frames: List[np.ndarray] = []
        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
            idx += 1
            if progress_callback and (idx % 50 == 0 or idx == frame_count_meta):
                progress_callback(idx, max(frame_count_meta, idx))

        cap.release()

        if not frames:
            logger.warning(f"No frames extracted from {file_path}.")
            return None, None

        actual_frame_count = len(frames)
        actual_height, actual_width = frames[0].shape[:2]
        fps_detected = fps > 0.0
        if not fps_detected:
            fps = 10.0

        metadata = {
            "file_path": file_path,
            "fps": fps,
            "fps_from_metadata": fps_detected,
            "frame_count": actual_frame_count,
            "height": actual_height,
            "width": actual_width,
            "original_format": ext,
            "lazy_loaded": False,
        }
        logger.info(
            f"Successfully loaded {file_path}. Frames: {actual_frame_count}, "
            f"FPS: {fps:.3f}, Dimensions: {actual_height}x{actual_width}"
        )
        return frames, metadata

    except Exception as e:
        logger.error(f"An unexpected error occurred while loading video {file_path}: {e}")
        return None, None


def load_avi(file_path: str) -> Tuple[Optional[List[np.ndarray]], Optional[Dict[str, Any]]]:
    """
    Backward-compatible loader for .avi files returning `(frames_list, metadata)`.
    """
    return load_video(file_path, as_greyscale=False)


def load_multitiff_stack(
    file_path: str,
    fps: float = 30.0,
    lazy: bool = True,
    lazy_threshold_mb: float = 256.0,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Tuple[Optional[Any], Optional[Dict[str, Any]]]:
    """
    Loads a multi-page or 3D TIFF stack as a `(T, H, W)` greyscale array.

    For large uncompressed stacks exceeding `lazy_threshold_mb`, attempts
    zero-copy `tifffile.memmap` (or Dask array wrapping a memmap) so Napari
    and analysis routines do not exhaust system RAM.
    """
    try:
        with tifffile.TiffFile(file_path) as tif:
            actual_fps, pixel_size_um = _extract_tiff_metadata(tif, default_fps=fps)
            fps_from_meta = (
                bool(getattr(tif, "imagej_metadata", None))
                and (
                    "finterval" in (tif.imagej_metadata or {})
                    or "fps" in (tif.imagej_metadata or {})
                )
            )

            series = tif.series[0] if tif.series else None
            if series is None or len(tif.pages) == 0:
                logger.error(f"No image data found in TIFF file: {file_path}")
                return None, None

            est_bytes = int(np.prod(series.shape)) * np.dtype(series.dtype).itemsize
            est_mb = est_bytes / (1024.0 * 1024.0)

            # Attempt lazy memory-mapping for large 3D greyscale stacks
            if lazy and est_mb >= lazy_threshold_mb and len(series.shape) == 3:
                try:
                    mm = tifffile.memmap(file_path, mode="r")
                    if mm.ndim == 3:
                        t_len, h, w = mm.shape
                        metadata: Dict[str, Any] = {
                            "file_path": file_path,
                            "fps": actual_fps,
                            "fps_from_metadata": fps_from_meta,
                            "frame_count": int(t_len),
                            "height": int(h),
                            "width": int(w),
                            "dtype": str(mm.dtype),
                            "original_format": "TIFF",
                            "lazy_loaded": True,
                        }
                        if pixel_size_um is not None:
                            metadata["pixel_size_um"] = pixel_size_um
                        logger.info(
                            f"Memory-mapped large TIFF {file_path} ({est_mb:.1f} MB): "
                            f"Shape={mm.shape}, FPS={actual_fps:.3f}"
                        )
                        return mm, metadata
                except Exception as mm_err:
                    logger.info(f"TIFF memmap unavailable ({mm_err}); falling back to standard read.")

            # Standard read via series or pages
            raw_arr = tif.asarray()

        # Normalize dimensions to (T, H, W)
        if raw_arr.ndim == 2:
            stack = raw_arr[np.newaxis, :, :]
        elif raw_arr.ndim == 3:
            # Handle rare single RGB image (H, W, 3) vs (T, H, W)
            if raw_arr.shape[2] in (3, 4) and raw_arr.shape[0] > 4 and raw_arr.shape[1] > 4:
                # Could be a 3-frame or 4-frame movie or 1 RGB frame; prefer (T, H, W) if
                # multi-page TIFF had >1 page, otherwise treat as 1 RGB frame
                with tifffile.TiffFile(file_path) as tif_check:
                    if len(tif_check.pages) == 1:
                        stack = _frame_to_grey(raw_arr)[np.newaxis, :, :]
                    else:
                        stack = raw_arr
            else:
                stack = raw_arr
        elif raw_arr.ndim == 4:
            # Assume (T, H, W, C) -> convert frame-by-frame to greyscale
            t_len, h, w, _ = raw_arr.shape
            stack = np.empty((t_len, h, w), dtype=raw_arr.dtype)
            for i in range(t_len):
                stack[i] = _frame_to_grey(raw_arr[i])
                if progress_callback and (i % 50 == 0 or i == t_len - 1):
                    progress_callback(i + 1, t_len)
        else:
            logger.error(f"Unsupported TIFF dimensionality {raw_arr.ndim} (shape {raw_arr.shape}).")
            return None, None

        t_len, h, w = stack.shape
        metadata = {
            "file_path": file_path,
            "fps": actual_fps,
            "fps_from_metadata": fps_from_meta,
            "frame_count": int(t_len),
            "height": int(h),
            "width": int(w),
            "dtype": str(stack.dtype),
            "original_format": "TIFF",
            "lazy_loaded": False,
        }
        if pixel_size_um is not None:
            metadata["pixel_size_um"] = pixel_size_um

        logger.info(
            f"Successfully loaded TIFF stack {file_path}: Frames={t_len}, "
            f"FPS={actual_fps:.3f}, Dimensions={h}x{w}, dtype={stack.dtype}"
        )
        return stack, metadata

    except Exception as e:
        logger.error(f"An unexpected error occurred while loading TIFF {file_path}: {e}")
        return None, None


def load_multitiff(
    file_path: str, fps: float = 30.0
) -> Tuple[Optional[List[np.ndarray]], Optional[Dict[str, Any]]]:
    """
    Backward-compatible multi-page TIFF loader returning `(frames_list, metadata)`.
    """
    stack, metadata = load_multitiff_stack(file_path, fps=fps, lazy=False)
    if stack is None or metadata is None:
        return None, None
    frames = [np.asarray(stack[i]) for i in range(stack.shape[0])]
    return frames, metadata


def load_greyscale_stack(
    file_path: str,
    fps: float = 30.0,
    lazy: bool = True,
    lazy_threshold_mb: float = 256.0,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Tuple[Optional[np.ndarray], Optional[Dict[str, Any]]]:
    """
    Primary v2.0 media loader. Loads `.avi`, `.mov`, `.mp4`, `.mkv`, `.m4v`,
    or `.tif`/`.tiff` directly into a single `(T, H, W)` greyscale array
    (or memory-mapped array for large TIFFs).
    """
    file_lower = file_path.lower()
    if file_lower.endswith(SUPPORTED_VIDEO_EXTENSIONS):
        return load_video(file_path, as_greyscale=True, progress_callback=progress_callback)
    if file_lower.endswith(SUPPORTED_TIFF_EXTENSIONS):
        return load_multitiff_stack(
            file_path,
            fps=fps,
            lazy=lazy,
            lazy_threshold_mb=lazy_threshold_mb,
            progress_callback=progress_callback,
        )
    supported = ", ".join(SUPPORTED_VIDEO_EXTENSIONS + SUPPORTED_TIFF_EXTENSIONS)
    logger.error(f"Unsupported file format: {file_path}. Supported formats: {supported}.")
    return None, None


def load_file(
    file_path: str, fps: float = 30.0
) -> Tuple[Optional[List[np.ndarray]], Optional[Dict[str, Any]]]:
    """
    Backward-compatible loader returning `(frames_list, metadata)`.
    Supports .avi, .mov, .mp4, .mkv, .m4v, and .tif/.tiff files.
    """
    file_lower = file_path.lower()
    if file_lower.endswith(SUPPORTED_VIDEO_EXTENSIONS):
        return load_video(file_path, as_greyscale=False)
    if file_lower.endswith(SUPPORTED_TIFF_EXTENSIONS):
        return load_multitiff(file_path, fps=fps)
    supported = ", ".join(SUPPORTED_VIDEO_EXTENSIONS + SUPPORTED_TIFF_EXTENSIONS)
    logger.error(f"Unsupported file format: {file_path}. Supported formats: {supported}.")
    return None, None


def convert_to_greyscale_stack(frames: List[np.ndarray]) -> Optional[np.ndarray]:
    """
    Converts a list of BGR/BGRA or greyscale frames to a 3D NumPy stack `(T, H, W)`.
    """
    if not frames:
        logger.warning("Cannot convert to greyscale: No frames provided.")
        return None
    try:
        grey_frames: List[np.ndarray] = []
        for frame in frames:
            if frame.ndim == 3 and frame.shape[2] in (1, 3, 4):
                grey_frames.append(_frame_to_grey(frame))
            elif frame.ndim == 2:
                grey_frames.append(frame)
            else:
                logger.warning(f"Skipping frame with unexpected shape: {frame.shape}")
                continue

        if not grey_frames:
            logger.error("No valid frames found for greyscale conversion.")
            return None

        return np.asarray(grey_frames)
    except Exception as e:
        logger.error(f"Error during greyscale conversion: {e}")
        return None


def save_to_multitiff(
    frames_stack: np.ndarray, output_path: str, metadata: Optional[Dict[str, Any]] = None
) -> bool:
    """
    Saves a stack of frames `(T, H, W)` or `(T, H, W, C)` as a multi-page ImageJ TIFF.
    """
    if frames_stack is None or frames_stack.ndim < 3:
        logger.error("Invalid frame stack for TIFF saving. Must be at least 3D.")
        return False
    try:
        imagej_metadata: Dict[str, Any] = {}
        if metadata and "fps" in metadata and float(metadata["fps"]) > 0:
            fps_val = float(metadata["fps"])
            imagej_metadata["finterval"] = 1.0 / fps_val
            imagej_metadata["fps"] = fps_val
            imagej_metadata["unit"] = "sec"

        if not (output_path.lower().endswith(".tif") or output_path.lower().endswith(".tiff")):
            output_path += ".tif"
            logger.info(f"Appending .tif extension. Output path: {output_path}")

        tifffile.imwrite(output_path, np.asarray(frames_stack), imagej=True, metadata=imagej_metadata)
        logger.info(f"Successfully saved multi-page TIFF to {output_path}")
        return True
    except Exception as e:
        logger.error(f"Error saving TIFF to {output_path}: {e}")
        return False


def export_results_to_csv(
    file_path: str,
    headers: List[str],
    table_data: List[List[str]],
    analysis_timestamp: str,
    metadata_lines: Optional[List[str]] = None,
) -> bool:
    """
    Exports event-level analysis results to a UTF-8-SIG CSV file with timestamp
    and optional parameter provenance comments.
    """
    try:
        with open(file_path, "w", newline="", encoding="utf-8-sig") as csvfile:
            csv_writer = csv.writer(csvfile)
            csv_writer.writerow([f"Analysis Run At: {analysis_timestamp}"])
            if metadata_lines:
                for line in metadata_lines:
                    csv_writer.writerow([line])
            csv_writer.writerow(headers)
            csv_writer.writerows(table_data)
        logger.info(f"Successfully exported analysis results to {file_path}")
        return True
    except Exception as e:
        logger.error(f"Error exporting results CSV {file_path}: {e}")
        return False


def export_roi_summary_to_csv(
    file_path: str,
    roi_summary_rows: List[Dict[str, Any]],
    analysis_timestamp: str,
) -> bool:
    """
    Exports one summary row per ROI (GUARANTEED to include 0-event negative-control ROIs).
    Includes area, duration, raw/filtered counts, normalized rate, Poisson SE,
    exact Garwood 95% Poisson CI, IEI burst statistics, and per-ROI parameters.
    """
    if not roi_summary_rows:
        logger.warning("No ROI summary rows to export.")
        return False

    columns = [
        "roi_id",
        "is_background",
        "is_tracked",
        "area_pixels",
        "area_sq_um",
        "duration_s",
        "raw_event_count",
        "filtered_event_count",
        "norm_rate_events_per_s_um2",
        "poisson_se",
        "poisson_ci95_lower",
        "poisson_ci95_upper",
        "mean_iei_s",
        "median_iei_s",
        "cv_iei",
        "noise_sigma",
        "parameters_used",
    ]
    try:
        with open(file_path, "w", newline="", encoding="utf-8-sig") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow([f"Analysis Run At: {analysis_timestamp}"])
            writer.writerow(columns)
            for row in roi_summary_rows:
                writer.writerow([row.get(col, "") for col in columns])
        logger.info(f"Successfully exported ROI summary ({len(roi_summary_rows)} ROIs) to {file_path}")
        return True
    except Exception as e:
        logger.error(f"Error exporting ROI summary CSV {file_path}: {e}")
        return False


def export_traces_to_csv(
    file_path: str,
    time_s: np.ndarray,
    traces_by_roi: Dict[int, Dict[str, np.ndarray]],
    analysis_timestamp: Optional[str] = None,
    start_frame_offset: int = 0,
) -> bool:
    """
    Exports full time-dependent fluorescence traces for all ROIs to CSV.
    Columns: frame, time_s, and for each ROI: raw, bg, F0, dFF0, dog (when available).
    """
    if time_s is None or len(time_s) == 0 or not traces_by_roi:
        logger.warning("No traces available to export.")
        return False

    n_frames = len(time_s)
    sorted_ids = sorted(traces_by_roi.keys())
    trace_keys = ["raw", "bg", "F0", "dFF0", "dog"]

    header = ["frame", "time_s"]
    col_specs: List[Tuple[int, str]] = []
    for rid in sorted_ids:
        tdict = traces_by_roi[rid]
        for k in trace_keys:
            if k in tdict and tdict[k] is not None and len(tdict[k]) == n_frames:
                header.append(f"ROI_{rid}_{k}")
                col_specs.append((rid, k))

    try:
        with open(file_path, "w", newline="", encoding="utf-8-sig") as csvfile:
            writer = csv.writer(csvfile)
            if analysis_timestamp:
                writer.writerow([f"Analysis Run At: {analysis_timestamp}"])
            writer.writerow(header)
            for i in range(n_frames):
                row: List[Any] = [start_frame_offset + i, f"{float(time_s[i]):.6f}"]
                for rid, k in col_specs:
                    row.append(f"{float(traces_by_roi[rid][k][i]):.6f}")
                writer.writerow(row)
        logger.info(f"Successfully exported time traces for {len(sorted_ids)} ROIs to {file_path}")
        return True
    except Exception as e:
        logger.error(f"Error exporting traces CSV {file_path}: {e}")
        return False


def export_run_metadata_json(file_path: str, run_metadata: Dict[str, Any]) -> bool:
    """Exports full JSON provenance metadata for exact computational reproducibility."""
    try:
        with open(file_path, "w", encoding="utf-8") as jf:
            json.dump(run_metadata, jf, indent=2, default=str)
        logger.info(f"Successfully exported run metadata JSON to {file_path}")
        return True
    except Exception as e:
        logger.error(f"Error exporting run metadata JSON {file_path}: {e}")
        return False
