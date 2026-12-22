# TransiScope/utilities.py
"""Shared logging, statistical uncertainty, and utility helpers for TransiScope."""

import logging
import math
import sys
from typing import Dict, Sequence, Tuple
import numpy as np
from scipy.stats import chi2

_LOGGING_INITIALIZED = False


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure application logging idempotently (emits initialization once)."""
    global _LOGGING_INITIALIZED
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
            handlers=[logging.StreamHandler(sys.stdout)],
        )
    else:
        root_logger.setLevel(min(root_logger.level or level, level))

    app_logger = logging.getLogger("TransiScope")
    app_logger.setLevel(level)
    if not _LOGGING_INITIALIZED:
        _LOGGING_INITIALIZED = True
        app_logger.info("Logging initialized.")
    return app_logger


def poisson_rate_uncertainty(
    event_count: int,
    observation_duration_seconds: float,
    roi_area_sq_um: float,
    confidence: float = 0.95,
) -> Dict[str, float]:
    """
    Compute normalized event rate, Poisson counting standard error, and exact
    Garwood two-sided Poisson confidence interval for a single ROI.

    Args:
        event_count: Number of detected events N >= 0.
        observation_duration_seconds: Observation window T > 0 (seconds).
        roi_area_sq_um: Physical ROI area A > 0 (um^2).
        confidence: Confidence level (default 0.95).

    Returns:
        Dict with keys 'rate', 'poisson_se', 'ci_lower', 'ci_upper'.
    """
    if (
        event_count < 0
        or observation_duration_seconds <= 0
        or roi_area_sq_um <= 0
        or not (0.0 < confidence < 1.0)
    ):
        return {
            "rate": 0.0,
            "poisson_se": 0.0,
            "ci_lower": 0.0,
            "ci_upper": 0.0,
        }

    denom = float(observation_duration_seconds) * float(roi_area_sq_um)
    n = int(event_count)
    alpha = 1.0 - confidence

    rate = n / denom
    poisson_se = math.sqrt(n) / denom if n > 0 else 0.0

    # Exact Garwood Poisson confidence interval:
    # Lower = 0.5 * chi2.ppf(alpha/2, 2*n) / denom  (0 if n == 0)
    # Upper = 0.5 * chi2.ppf(1 - alpha/2, 2*(n+1)) / denom
    ci_lower = (0.5 * float(chi2.ppf(alpha / 2.0, 2 * n)) / denom) if n > 0 else 0.0
    ci_upper = 0.5 * float(chi2.ppf(1.0 - alpha / 2.0, 2 * (n + 1))) / denom

    return {
        "rate": rate,
        "poisson_se": poisson_se,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
    }


def summarize_group_rates(rates: Sequence[float]) -> Dict[str, float]:
    """
    Compute descriptive group statistics across multiple replicate ROIs.
    Explicitly separates multi-ROI Mean ± SD/SEM from single-ROI Poisson SE.
    """
    arr = np.asarray(rates, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": 0.0, "sd": 0.0, "sem": 0.0, "median": 0.0, "iqr": 0.0}
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    sem = sd / math.sqrt(n) if n > 1 else 0.0
    median = float(np.median(arr))
    q75, q25 = np.percentile(arr, [75, 25]) if n > 1 else (median, median)
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "sem": sem,
        "median": median,
        "iqr": float(q75 - q25),
    }


def format_frame_range(start_frame: int, end_frame: int, total_frames: int) -> Tuple[int, int]:
    """Clamp and validate an inclusive-exclusive [start_frame, end_frame) slice."""
    if total_frames <= 0:
        return 0, 0
    s = max(0, min(int(start_frame), total_frames - 1))
    e = max(s + 1, min(int(end_frame), total_frames))
    return s, e
