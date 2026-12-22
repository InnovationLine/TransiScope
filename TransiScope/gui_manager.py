# TransiScope/gui_manager.py
"""
TransiScope v2.0 Napari Plugin & Desktop GUI.

Key capabilities:
- Native Napari npe2 dock widget (`create_transiscope_widget`) AND standalone `transiscope` CLI
- Memory-efficient single-pass greyscale loading (.avi, .mov, .mp4, .mkv, .tif/.tiff)
- Editable Frame Rate (FPS), Pixel Size (µm/px), and Frame Range [Start, End] calibration
- Whole-video subpixel drift stabilization (`registration.py`)
- Automated 2D spot/active-ROI detection & Hungarian frame-by-frame ROI tracking (`tracking.py`)
- Full bidirectional Napari Shapes layer sync (draw, edit/move vertices, delete ROIs, CSV import/export)
- Local annulus background subtraction & rolling-percentile F0 / dF/F0 normalization
- Dual parameter estimation (Global Consensus pooled vs. Per-ROI Adaptive MAD-SNR)
- Multi-detector engine: Noise-guarded Otsu/MAD-Z/Manual Threshold, mode='nearest' 1D DoG,
  and real ruptures PELT Scission step detection with strength-preserving NMS
- Interactive non-modal Fluorescence Trace Viewer (Single-ROI diagnostic + Multi-ROI waterfall),
  fixed Summary Plot (Poisson 95% CI vs. Poisson SE + multi-ROI group stats), annotated ROI map export
- Non-blocking background execution via `napari.qt.threading.thread_worker` with progress bar
- Complete provenance exports: Event CSV, ROI Summary CSV (including 0-event ROIs),
  Time-Traces CSV, and Run Metadata JSON.
"""

import logging
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import napari
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from napari.layers import Image as NapariImageLayer
from napari.layers import Shapes as NapariShapesLayer
from napari.layers import Tracks as NapariTracksLayer
from napari.qt.threading import thread_worker
from napari.utils.notifications import show_error, show_info, show_warning
from qtpy.QtCore import QObject, Qt, Signal
from qtpy.QtGui import QFont
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from . import (
    __version__,
    analysis_processor,
    io_operations,
    registration,
    roi_handler,
    tracking,
    utilities,
)

logger = logging.getLogger("TransiScope")


class _LogSignalEmitter(QObject):
    message_logged = Signal(str)


class QtLogHandler(logging.Handler):
    """Thread-safe log handler that marshals messages onto the main Qt UI thread."""

    def __init__(self, text_widget: QTextEdit):
        super().__init__()
        self.widget = text_widget
        self.widget.setReadOnly(True)
        self._emitter = _LogSignalEmitter()
        self._emitter.message_logged.connect(self._append_on_main_thread)

    def _append_on_main_thread(self, msg: str):
        try:
            self.widget.append(msg)
            bar = self.widget.verticalScrollBar()
            if bar is not None:
                bar.setValue(bar.maximum())
        except RuntimeError:
            pass

    def emit(self, record: logging.LogRecord):
        try:
            msg = self.format(record)
            self._emitter.message_logged.emit(msg)
        except RuntimeError:
            pass


class TraceViewerDialog(QDialog):
    """
    Non-modal interactive fluorescence intensity trace viewer displaying:
    - Single-ROI Diagnostic mode: Raw F(t), Local Background F_bg(t), Rolling F0(t),
      analyzed signal (dF/F0 or dF), 1D DoG response D(t), detected event markers & spans
    - Multi-ROI Stacked Waterfall mode: normalized traces for all ROIs with event markers
    Includes Matplotlib NavigationToolbar and publication-grade 300-DPI export.
    """

    def __init__(
        self,
        parent: QWidget,
        traces_by_roi: Dict[int, Dict[str, np.ndarray]],
        events_by_roi: Dict[int, List[analysis_processor.Event]],
        signal_mode_label: str = "dF/F0",
    ):
        super().__init__(parent)
        self.setWindowTitle("TransiScope — Fluorescence Intensity Traces & Detected Events")
        self.setMinimumSize(920, 620)
        self.traces_by_roi = traces_by_roi
        self.events_by_roi = events_by_roi
        self.signal_mode_label = signal_mode_label
        self.roi_ids = sorted(traces_by_roi.keys())

        layout = QVBoxLayout(self)

        # Controls bar
        top_bar = QHBoxLayout()
        top_bar.addWidget(QLabel("View Mode:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["Single ROI (Diagnostic)", "All ROIs (Waterfall)"])
        self.mode_combo.currentIndexChanged.connect(self._redraw)
        top_bar.addWidget(self.mode_combo)

        top_bar.addWidget(QLabel("ROI:"))
        self.roi_combo = QComboBox()
        for rid in self.roi_ids:
            n_ev = len(events_by_roi.get(rid, []))
            self.roi_combo.addItem(f"ROI {rid} ({n_ev} events)", rid)
        self.roi_combo.currentIndexChanged.connect(self._redraw)
        top_bar.addWidget(self.roi_combo)

        self.cb_show_dog = QCheckBox("Show 1D DoG Panel")
        self.cb_show_dog.setChecked(True)
        self.cb_show_dog.stateChanged.connect(self._redraw)
        top_bar.addWidget(self.cb_show_dog)

        top_bar.addStretch()

        self.btn_save = QPushButton("Save High-DPI Figure...")
        self.btn_save.clicked.connect(self._save_figure)
        top_bar.addWidget(self.btn_save)
        layout.addLayout(top_bar)

        # Matplotlib canvas + toolbar
        self.fig = Figure(figsize=(9.5, 6.0), dpi=100)
        self.canvas = FigureCanvas(self.fig)
        self.toolbar = NavigationToolbar(self.canvas, self)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)

        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.close)
        layout.addWidget(close_btn)

        self._redraw()

    def _redraw(self):
        self.fig.clear()
        if not self.roi_ids:
            ax = self.fig.add_subplot(111)
            ax.text(0.5, 0.5, "No traces available.", ha="center", va="center")
            self.canvas.draw()
            return

        is_waterfall = self.mode_combo.currentIndex() == 1
        self.roi_combo.setEnabled(not is_waterfall)
        self.cb_show_dog.setEnabled(not is_waterfall)

        if is_waterfall:
            self._draw_waterfall()
        else:
            rid = self.roi_combo.currentData()
            if rid is None:
                rid = self.roi_ids[0]
            self._draw_single_roi(int(rid))

        self.fig.tight_layout()
        self.canvas.draw()

    def _draw_single_roi(self, rid: int):
        tdict = self.traces_by_roi[rid]
        time_s = tdict["time_s"]
        raw = tdict["raw"]
        bg = tdict.get("bg")
        f0 = tdict.get("F0")
        sig = tdict.get("analyzed", tdict.get("dFF0", raw))
        dog = tdict.get("dog")
        events = self.events_by_roi.get(rid, [])

        show_dog = self.cb_show_dog.isChecked() and dog is not None and len(dog) == len(time_s)
        n_rows = 3 if show_dog else 2

        ax1 = self.fig.add_subplot(n_rows, 1, 1)
        ax1.plot(time_s, raw, color="#1f77b4", lw=1.2, label="Raw Mean F(t)")
        if bg is not None and np.any(bg != 0):
            ax1.plot(time_s, bg, color="#7f7f7f", lw=1.0, ls="--", label="Local Annulus BG F_bg(t)")
        if f0 is not None:
            corr = tdict.get("corrected", raw)
            ax1.plot(time_s, corr, color="#2ca02c", lw=1.0, alpha=0.85, label="BG-Corrected F_corr(t)")
            ax1.plot(time_s, f0, color="#ff7f0e", lw=1.2, ls=":", label="Rolling Baseline F0(t)")
        ax1.set_ylabel("Intensity (a.u.)")
        ax1.set_title(f"ROI {rid} — Fluorescence Intensity & Detected Events (N = {len(events)})")
        ax1.legend(loc="upper right", fontsize=8, ncol=2)
        ax1.grid(True, alpha=0.3)

        ax2 = self.fig.add_subplot(n_rows, 1, 2, sharex=ax1)
        ax2.plot(time_s, sig, color="#111111", lw=1.1, label=f"Analyzed Trace ({self.signal_mode_label})")
        for idx, ev in enumerate(events):
            ax2.axvspan(
                ev.start_time,
                ev.end_time,
                color="#ff9896",
                alpha=0.35,
                label="Event Span" if idx == 0 else None,
            )
            pk_i = max(0, min(ev.peak_frame, len(sig) - 1))
            ax2.plot(
                time_s[pk_i],
                sig[pk_i],
                "o",
                color="#d62728",
                ms=5,
                label="Detected Peak" if idx == 0 else None,
            )
        ax2.set_ylabel(self.signal_mode_label)
        if not show_dog:
            ax2.set_xlabel("Time (s)")
        ax2.legend(loc="upper right", fontsize=8)
        ax2.grid(True, alpha=0.3)

        if show_dog:
            ax3 = self.fig.add_subplot(n_rows, 1, 3, sharex=ax1)
            ax3.plot(time_s, dog, color="#9467bd", lw=1.1, label="1D DoG Signal D(t) [mode='nearest']")
            ax3.axhline(0.0, color="#888888", lw=0.7, ls="--")
            for ev in events:
                if ev.event_type == "dog":
                    pk_i = max(0, min(ev.peak_frame, len(dog) - 1))
                    ax3.plot(time_s[pk_i], dog[pk_i], "o", color="#d62728", ms=4.5)
            ax3.set_ylabel("DoG Response")
            ax3.set_xlabel("Time (s)")
            ax3.legend(loc="upper right", fontsize=8)
            ax3.grid(True, alpha=0.3)

    def _draw_waterfall(self):
        ax = self.fig.add_subplot(111)
        offset = 0.0
        yticks = []
        ylabels = []
        for rid in self.roi_ids:
            tdict = self.traces_by_roi[rid]
            time_s = tdict["time_s"]
            sig = np.asarray(tdict.get("analyzed", tdict["raw"]), dtype=np.float64)
            ptp = float(np.ptp(sig))
            norm_sig = (sig - float(np.median(sig))) / (ptp if ptp > 1e-12 else 1.0)
            ax.plot(time_s, norm_sig + offset, lw=1.0, color="#1f77b4")
            for ev in self.events_by_roi.get(rid, []):
                pk_i = max(0, min(ev.peak_frame, len(norm_sig) - 1))
                ax.plot(time_s[pk_i], norm_sig[pk_i] + offset, "o", color="#d62728", ms=4)
            yticks.append(offset)
            ylabels.append(f"ROI {rid} (N={len(self.events_by_roi.get(rid, []))})")
            offset += 1.35

        ax.set_yticks(yticks)
        ax.set_yticklabels(ylabels, fontsize=8)
        ax.set_xlabel("Time (s)")
        ax.set_title(f"Multi-ROI Normalized Trace Waterfall ({self.signal_mode_label}, Red Dots = Detected Events)")
        ax.grid(True, axis="x", alpha=0.3)

    def _save_figure(self):
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Trace Figure",
            "transiscope_traces.png",
            "PNG Image (*.png);;SVG Vector (*.svg);;PDF Document (*.pdf)",
        )
        if path:
            self.fig.savefig(path, dpi=300, bbox_inches="tight")
            show_info(f"Saved trace figure to {path}")


class SummaryPlotDialog(QDialog):
    """
    Non-modal normalized event rate summary chart with non-overlapping labels,
    explicit distinction between single-ROI Poisson uncertainty (95% Garwood CI
    or ± Poisson SE) and multi-ROI group Mean ± SD / SEM, including 0-event ROIs.
    """

    def __init__(self, parent: QWidget, roi_summary_stats: Dict[int, Dict[str, Any]]):
        super().__init__(parent)
        self.setWindowTitle("TransiScope — Normalized Event Rate Summary")
        self.setMinimumSize(820, 560)
        self.roi_summary_stats = roi_summary_stats

        layout = QVBoxLayout(self)

        ctrl = QHBoxLayout()
        ctrl.addWidget(QLabel("Error Bar Metric:"))
        self.err_combo = QComboBox()
        self.err_combo.addItems(["Exact 95% Poisson CI (Garwood)", "Single-ROI Poisson SE (√N / TA)"])
        self.err_combo.currentIndexChanged.connect(self._redraw)
        ctrl.addWidget(self.err_combo)
        ctrl.addStretch()

        self.btn_save = QPushButton("Save High-DPI Figure...")
        self.btn_save.clicked.connect(self._save_figure)
        ctrl.addWidget(self.btn_save)
        layout.addLayout(ctrl)

        self.fig = Figure(figsize=(8.8, 5.4), dpi=100)
        self.canvas = FigureCanvas(self.fig)
        self.toolbar = NavigationToolbar(self.canvas, self)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)

        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.close)
        layout.addWidget(close_btn)

        self._redraw()

    def _redraw(self):
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        roi_ids = sorted(self.roi_summary_stats.keys())
        if not roi_ids:
            ax.text(0.5, 0.5, "No ROI summary data.", ha="center", va="center")
            self.canvas.draw()
            return

        rates = np.array([float(self.roi_summary_stats[r]["rate"]) for r in roi_ids], dtype=np.float64)
        counts = [int(self.roi_summary_stats[r]["count"]) for r in roi_ids]
        is_bgs = [bool(self.roi_summary_stats[r].get("is_background", False)) for r in roi_ids]
        use_ci = self.err_combo.currentIndex() == 0

        if use_ci:
            lows = np.array([float(self.roi_summary_stats[r]["ci_lower"]) for r in roi_ids], dtype=np.float64)
            highs = np.array([float(self.roi_summary_stats[r]["ci_upper"]) for r in roi_ids], dtype=np.float64)
            yerr = np.vstack([np.maximum(0.0, rates - lows), np.maximum(0.0, highs - rates)])
            upper_tops = highs
            err_title = "Exact 95% Poisson CI"
        else:
            ses = np.array([float(self.roi_summary_stats[r]["se"]) for r in roi_ids], dtype=np.float64)
            yerr = ses
            upper_tops = rates + ses
            err_title = "Single-ROI Poisson SE"

        x = np.arange(len(roi_ids))
        bar_colors = ["#00a8b5" if bg else "#4C8CBF" for bg in is_bgs]
        bars = ax.bar(
            x,
            rates,
            yerr=yerr,
            align="center",
            alpha=0.82,
            color=bar_colors,
            capsize=4,
            error_kw={"ecolor": "#222222", "elinewidth": 1.3},
        )

        max_top = float(np.max(upper_tops)) if len(upper_tops) else 1.0
        if max_top <= 0:
            max_top = 1.0
        ax.set_ylim(0.0, max_top * 1.28)
        pad = max_top * 0.025
        crowded = len(roi_ids) > 12

        for i, bar in enumerate(bars):
            y_text = float(upper_tops[i]) + pad
            if crowded and i % 2 == 1:
                left_close = abs(float(upper_tops[i]) - float(upper_tops[i - 1])) < 0.04 * max_top
                right_close = (i + 1 < len(roi_ids)) and (
                    abs(float(upper_tops[i]) - float(upper_tops[i + 1])) < 0.04 * max_top
                )
                if left_close or right_close:
                    y_text += max_top * 0.055
            rate_str = "0" if (crowded and counts[i] == 0) else f"{rates[i]:.2e}"
            lbl = f"{rate_str}\n(N={counts[i]})"
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_text,
                lbl,
                va="bottom",
                ha="center",
                fontsize=6.8 if crowded else 7.8,
            )

        active_rates = [rates[i] for i, bg in enumerate(is_bgs) if not bg]
        grp = utilities.summarize_group_rates(active_rates if active_rates else rates)
        grp_lbl = f"Active ROIs (n={grp['n']})" if active_rates and any(is_bgs) else f"Across {grp['n']} ROIs"
        ax.set_xticks(x)
        ax.set_xticklabels([f"{r}\n(BG)" if is_bgs[i] else str(r) for i, r in enumerate(roi_ids)])
        ax.set_xlabel("ROI ID")
        ax.set_ylabel("Normalized Event Rate (Events / s / µm²)")
        ax.set_title(
            f"Normalized Event Rates per ROI ({err_title})\n"
            f"{grp_lbl}: Mean = {grp['mean']:.2e} ± {grp['sem']:.2e} SEM (SD = {grp['sd']:.2e})",
            fontsize=10,
        )
        ax.yaxis.grid(True, linestyle="--", alpha=0.6)
        self.fig.tight_layout()
        self.canvas.draw()

    def _save_figure(self):
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Summary Plot",
            "transiscope_summary.png",
            "PNG Image (*.png);;SVG Vector (*.svg);;PDF Document (*.pdf)",
        )
        if path:
            self.fig.savefig(path, dpi=300, bbox_inches="tight")
            show_info(f"Saved summary plot to {path}")


class TransiScopeGUI:
    """Main TransiScope v2.0 interactive controller docked in Napari."""

    def __init__(
        self,
        viewer: napari.Viewer,
        add_dock: bool = True,
        use_threading: bool = True,
    ):
        self.viewer = viewer
        self.use_threading = bool(use_threading)
        self.viewer.title = f"TransiScope v{__version__}"

        # --- Internal State ---
        self.original_stack: Optional[np.ndarray] = None  # Original loaded (T, H, W)
        self.greyscale_stack: Optional[np.ndarray] = None  # Active (T, H, W) (original or stabilized)
        self.drift_shifts: Optional[np.ndarray] = None
        self.drift_summary: Optional[Dict[str, float]] = None
        self.current_image_layer: Optional[NapariImageLayer] = None
        self.shapes_layer: Optional[NapariShapesLayer] = None
        self.tracks_layer: Optional[NapariTracksLayer] = None
        self.roi_manager: Optional[roi_handler.ROIManager] = None
        self.metadata: Dict[str, Any] = {}
        self.pixel_size_um: float = 0.160
        self.fps: float = 10.0

        # Analysis outputs
        self.all_detected_events: List[analysis_processor.Event] = []
        self.events_by_roi: Dict[int, List[analysis_processor.Event]] = {}
        self.traces_by_roi: Dict[int, Dict[str, np.ndarray]] = {}
        self.roi_summary_stats: Dict[int, Dict[str, Any]] = {}
        self.roi_summary_rows: List[Dict[str, Any]] = []
        self.last_run_metadata: Dict[str, Any] = {}
        self.analysis_timestamp: Optional[datetime] = None

        self._syncing_shapes: bool = False
        self._active_workers: List[Any] = []
        self._open_dialogs: List[QDialog] = []

        self._build_ui()

        if add_dock:
            self.viewer.window.add_dock_widget(
                self.main_widget, name="TransiScope Controls", area="right"
            )

    def _build_ui(self):
        self.main_widget = QWidget()
        self.main_layout = QVBoxLayout(self.main_widget)
        self.main_widget.setMinimumWidth(380)

        splitter = QSplitter(Qt.Vertical)

        # --- Controls Area (Scrollable) ---
        controls_scroll = QScrollArea()
        controls_scroll.setWidgetResizable(True)
        self.controls_widget = QWidget()
        controls_layout = QVBoxLayout(self.controls_widget)
        controls_scroll.setWidget(self.controls_widget)

        # === 1. File Operations & Calibration ===
        file_group = QGroupBox("1. File Operations & Calibration")
        file_layout = QFormLayout(file_group)

        self.btn_load_avi = QPushButton("Load Video / Stack (.avi, .mov, .mp4, .tif)")
        self.btn_load_avi.setToolTip(
            "Load time-lapse microscopy data (.avi, .mov, .mp4, .mkv, .tif/.tiff)."
        )
        self.btn_load_avi.clicked.connect(self._load_file_action)
        file_layout.addRow(self.btn_load_avi)

        self.lbl_file_info = QLabel("No file loaded.")
        self.lbl_file_info.setWordWrap(True)
        file_layout.addRow(self.lbl_file_info)

        # Editable FPS
        self.fps_input = QDoubleSpinBox()
        self.fps_input.setSuffix(" fps")
        self.fps_input.setDecimals(3)
        self.fps_input.setRange(0.001, 10000.0)
        self.fps_input.setValue(10.0)
        self.fps_input.setToolTip(
            "Frame rate (frames per second). Auto-filled from file metadata when available; user-overridable."
        )
        self.fps_input.valueChanged.connect(self._on_fps_changed)
        file_layout.addRow("Frame Rate (FPS):", self.fps_input)

        # Editable Pixel Size
        self.pixel_size_input = QDoubleSpinBox()
        self.pixel_size_input.setSuffix(" µm/pixel")
        self.pixel_size_input.setDecimals(4)
        self.pixel_size_input.setRange(0.0001, 100.0)
        self.pixel_size_input.setValue(0.1600)
        self.pixel_size_input.setToolTip(
            "Physical pixel size (µm/pixel) for area normalization (events/s/µm²)."
        )
        self.pixel_size_input.valueChanged.connect(self._update_pixel_size)
        file_layout.addRow("Pixel Size:", self.pixel_size_input)

        # Frame Range [Start, End]
        range_row = QHBoxLayout()
        self.start_frame_input = QSpinBox()
        self.start_frame_input.setRange(0, 0)
        self.start_frame_input.setPrefix("Start: ")
        self.start_frame_input.valueChanged.connect(self._mark_params_dirty)
        self.end_frame_input = QSpinBox()
        self.end_frame_input.setRange(0, 0)
        self.end_frame_input.setPrefix("End: ")
        self.end_frame_input.valueChanged.connect(self._mark_params_dirty)
        range_row.addWidget(self.start_frame_input)
        range_row.addWidget(self.end_frame_input)
        file_layout.addRow("Frame Range:", range_row)

        roi_io_row = QHBoxLayout()
        self.btn_export_rois = QPushButton("Export ROIs CSV")
        self.btn_export_rois.clicked.connect(self._export_rois_action)
        self.btn_export_rois.setEnabled(False)
        self.btn_import_rois = QPushButton("Import ROIs CSV")
        self.btn_import_rois.clicked.connect(self._import_rois_action)
        self.btn_import_rois.setEnabled(False)
        roi_io_row.addWidget(self.btn_export_rois)
        roi_io_row.addWidget(self.btn_import_rois)
        file_layout.addRow(roi_io_row)

        self.btn_export_roi_img = QPushButton("Export Annotated ROI Image (PNG)")
        self.btn_export_roi_img.clicked.connect(self._export_annotated_roi_image)
        self.btn_export_roi_img.setEnabled(False)
        file_layout.addRow(self.btn_export_roi_img)

        controls_layout.addWidget(file_group)

        # === 2. Motion Stabilization, Auto-ROIs & Tracking ===
        motion_group = QGroupBox("2. Drift Stabilization, Auto-ROIs & Tracking")
        motion_layout = QFormLayout(motion_group)

        self.drift_mode_combo = QComboBox()
        self.drift_mode_combo.addItems(["median_initial", "frame", "sequential"])
        self.drift_mode_combo.setToolTip(
            "Registration reference: median of initial frames, current frame, or sequential frame-to-frame."
        )
        motion_layout.addRow("Drift Ref Mode:", self.drift_mode_combo)

        drift_btn_row = QHBoxLayout()
        self.btn_stabilize = QPushButton("Stabilize Drift")
        self.btn_stabilize.clicked.connect(self._stabilize_drift_action)
        self.btn_stabilize.setEnabled(False)
        self.btn_revert_drift = QPushButton("Revert Raw")
        self.btn_revert_drift.clicked.connect(self._revert_drift_action)
        self.btn_revert_drift.setEnabled(False)
        self.btn_export_shifts = QPushButton("Shifts CSV")
        self.btn_export_shifts.clicked.connect(self._export_shifts_action)
        self.btn_export_shifts.setEnabled(False)
        drift_btn_row.addWidget(self.btn_stabilize)
        drift_btn_row.addWidget(self.btn_revert_drift)
        drift_btn_row.addWidget(self.btn_export_shifts)
        motion_layout.addRow(drift_btn_row)

        self.auto_roi_method_combo = QComboBox()
        self.auto_roi_method_combo.addItems(["activity_map", "max_projection", "reference_slice"])
        motion_layout.addRow("Auto-ROI Map:", self.auto_roi_method_combo)

        auto_roi_row = QHBoxLayout()
        self.auto_roi_radius_input = QDoubleSpinBox()
        self.auto_roi_radius_input.setRange(1.5, 50.0)
        self.auto_roi_radius_input.setValue(4.5)
        self.auto_roi_radius_input.setPrefix("r=")
        self.auto_roi_radius_input.setSuffix(" px")
        self.auto_roi_snr_input = QDoubleSpinBox()
        self.auto_roi_snr_input.setRange(1.5, 25.0)
        self.auto_roi_snr_input.setValue(4.0)
        self.auto_roi_snr_input.setPrefix("SNR≥")
        auto_roi_row.addWidget(self.auto_roi_radius_input)
        auto_roi_row.addWidget(self.auto_roi_snr_input)
        motion_layout.addRow("Spot Settings:", auto_roi_row)

        self.cb_include_bg_roi = QCheckBox("Auto-place negative-control background ROI")
        self.cb_include_bg_roi.setChecked(True)
        motion_layout.addRow(self.cb_include_bg_roi)

        self.btn_auto_detect_rois = QPushButton("Auto-Detect Active ROIs")
        self.btn_auto_detect_rois.clicked.connect(self._auto_detect_rois_action)
        self.btn_auto_detect_rois.setEnabled(False)
        motion_layout.addRow(self.btn_auto_detect_rois)

        self.track_disp_input = QDoubleSpinBox()
        self.track_disp_input.setRange(1.0, 50.0)
        self.track_disp_input.setValue(8.0)
        self.track_disp_input.setSuffix(" px/frame")
        motion_layout.addRow("Max Track Step:", self.track_disp_input)

        track_btn_row = QHBoxLayout()
        self.btn_track_drawn = QPushButton("Track Drawn ROIs")
        self.btn_track_drawn.clicked.connect(self._track_existing_rois_action)
        self.btn_track_drawn.setEnabled(False)
        self.btn_auto_track_spots = QPushButton("Auto-Track Spots")
        self.btn_auto_track_spots.clicked.connect(self._auto_track_spots_action)
        self.btn_auto_track_spots.setEnabled(False)
        track_btn_row.addWidget(self.btn_track_drawn)
        track_btn_row.addWidget(self.btn_auto_track_spots)
        motion_layout.addRow(track_btn_row)

        controls_layout.addWidget(motion_group)

        # === 3. ROI Management & Trace Preprocessing ===
        roi_group = QGroupBox("3. ROI Drawing & Trace Preprocessing")
        roi_layout = QFormLayout(roi_group)

        self.roi_mode_combo = QComboBox()
        self.roi_mode_combo.addItems(["Rectangle", "Ellipse", "Polygon", "Path (Freehand)"])
        self.roi_mode_combo.currentIndexChanged.connect(self._on_roi_mode_changed)
        roi_layout.addRow("Drawing Mode:", self.roi_mode_combo)

        draw_row = QHBoxLayout()
        self.btn_add_roi_mode = QPushButton("Activate ROI Drawing")
        self.btn_add_roi_mode.setCheckable(True)
        self.btn_add_roi_mode.clicked.connect(self._toggle_roi_drawing_mode)
        self.btn_add_roi_mode.setEnabled(False)
        self.btn_delete_roi = QPushButton("Delete Selected")
        self.btn_delete_roi.clicked.connect(self._delete_selected_rois)
        self.btn_delete_roi.setEnabled(False)
        draw_row.addWidget(self.btn_add_roi_mode)
        draw_row.addWidget(self.btn_delete_roi)
        roi_layout.addRow(draw_row)

        self.btn_clear_rois = QPushButton("Clear All ROIs")
        self.btn_clear_rois.clicked.connect(self._clear_all_rois)
        self.btn_clear_rois.setEnabled(False)
        roi_layout.addRow(self.btn_clear_rois)

        self.cb_local_bg = QCheckBox("Local Annulus Background Subtraction")
        self.cb_local_bg.setChecked(True)
        self.cb_local_bg.stateChanged.connect(self._mark_params_dirty)
        roi_layout.addRow(self.cb_local_bg)

        self.signal_mode_combo = QComboBox()
        self.signal_mode_combo.addItems(["dF/F0", "dF (Baseline-Subtracted)", "Raw / BG-Corrected"])
        self.signal_mode_combo.currentIndexChanged.connect(self._mark_params_dirty)
        roi_layout.addRow("Trace Signal:", self.signal_mode_combo)

        self.baseline_win_input = QDoubleSpinBox()
        self.baseline_win_input.setRange(1.0, 300.0)
        self.baseline_win_input.setValue(15.0)
        self.baseline_win_input.setSuffix(" s")
        self.baseline_win_input.valueChanged.connect(self._mark_params_dirty)
        roi_layout.addRow("Rolling F0 Window:", self.baseline_win_input)

        controls_layout.addWidget(roi_group)

        # === 4. Event Detection Parameters ===
        analysis_group = QGroupBox("4. Event Detection Parameters")
        af = QFormLayout(analysis_group)

        self.param_mode_combo = QComboBox()
        self.param_mode_combo.addItems(
            ["Global Consensus (Pooled Median)", "Per-ROI Adaptive (Independent)"]
        )
        self.param_mode_combo.currentIndexChanged.connect(self._mark_params_dirty)
        af.addRow("Auto-Param Mode:", self.param_mode_combo)

        self.btn_auto_dog_params = QPushButton("Auto-set DoG Params from Selected ROIs")
        self.btn_auto_dog_params.clicked.connect(self._auto_set_dog_params)
        af.addRow(self.btn_auto_dog_params)

        # Threshold Detection
        self.cb_enable_threshold = QCheckBox("Enable Threshold Detection")
        self.cb_enable_threshold.setChecked(True)
        self.cb_enable_threshold.stateChanged.connect(self._mark_params_dirty)
        af.addRow(self.cb_enable_threshold)

        self.threshold_mode_combo = QComboBox()
        self.threshold_mode_combo.addItems(["Otsu (Noise-Guarded)", "MAD Z-Score", "Manual"])
        self.threshold_mode_combo.currentIndexChanged.connect(self._on_threshold_mode_changed)
        af.addRow("Threshold Method:", self.threshold_mode_combo)

        self.threshold_value_input = QDoubleSpinBox()
        self.threshold_value_input.setRange(-10000.0, 65535.0)
        self.threshold_value_input.setDecimals(3)
        self.threshold_value_input.setValue(3.5)
        self.threshold_value_input.setEnabled(False)
        self.threshold_value_input.valueChanged.connect(self._mark_params_dirty)
        af.addRow("Threshold / Z Value:", self.threshold_value_input)

        # Backward-compat alias checkbox (hidden/synced via mode combo if inspected by legacy code)
        self.cb_use_otsu = QCheckBox("Use Otsu")
        self.cb_use_otsu.setChecked(True)
        self.cb_use_otsu.setVisible(False)

        self.max_event_dur_input = QDoubleSpinBox()
        self.max_event_dur_input.setRange(0.0, 600.0)
        self.max_event_dur_input.setValue(10.0)
        self.max_event_dur_input.setSuffix(" s (0=off)")
        self.max_event_dur_input.setToolTip(
            "Maximum duration guard prevents sustained scene cuts/plateaus from being counted as brief flashes."
        )
        self.max_event_dur_input.valueChanged.connect(self._mark_params_dirty)
        af.addRow("Max Event Duration:", self.max_event_dur_input)

        # DoG Detection (1D mode='nearest')
        self.cb_enable_dog = QCheckBox("Enable 1D DoG Detection (mode='nearest')")
        self.cb_enable_dog.setChecked(True)
        self.cb_enable_dog.stateChanged.connect(self._mark_params_dirty)
        af.addRow(self.cb_enable_dog)

        self.dog_sigma1_input = QDoubleSpinBox()
        self.dog_sigma1_input.setRange(0.1, 100.0)
        self.dog_sigma1_input.setSingleStep(0.1)
        self.dog_sigma1_input.setValue(1.5)
        self.dog_sigma1_input.valueChanged.connect(self._mark_params_dirty)
        af.addRow("DoG Sigma 1 (frames):", self.dog_sigma1_input)

        self.dog_sigma2_input = QDoubleSpinBox()
        self.dog_sigma2_input.setRange(0.2, 200.0)
        self.dog_sigma2_input.setSingleStep(0.1)
        self.dog_sigma2_input.setValue(2.4)
        self.dog_sigma2_input.valueChanged.connect(self._mark_params_dirty)
        af.addRow("DoG Sigma 2 (frames):", self.dog_sigma2_input)

        self.dog_prominence_input = QDoubleSpinBox()
        self.dog_prominence_input.setRange(0.0, 10000.0)
        self.dog_prominence_input.setDecimals(4)
        self.dog_prominence_input.setValue(0.0)
        self.dog_prominence_input.setToolTip(
            "Minimum DoG peak prominence. Set 0.0 to use adaptive 3.5×σ_DoG noise threshold."
        )
        self.dog_prominence_input.valueChanged.connect(self._mark_params_dirty)
        af.addRow("DoG Min Prominence:", self.dog_prominence_input)

        # Scission Step Detection (Real ruptures PELT)
        self.cb_enable_scission = QCheckBox("Enable Scission Step Detection (PELT)")
        self.cb_enable_scission.setChecked(False)
        self.cb_enable_scission.stateChanged.connect(self._mark_params_dirty)
        af.addRow(self.cb_enable_scission)
        self.cb_enable_scisson = self.cb_enable_scission  # backward-compat attribute alias

        self.scission_model_combo = QComboBox()
        self.scission_model_combo.addItems(["l2", "rbf"])
        self.scission_model_combo.currentIndexChanged.connect(self._mark_params_dirty)
        af.addRow("Scission Model:", self.scission_model_combo)

        self.cb_scission_auto_pen = QCheckBox("Auto BIC Penalty (factor × σ² ln T)")
        self.cb_scission_auto_pen.setChecked(True)
        self.cb_scission_auto_pen.stateChanged.connect(self._mark_params_dirty)
        af.addRow(self.cb_scission_auto_pen)

        self.scission_penalty_input = QDoubleSpinBox()
        self.scission_penalty_input.setRange(0.1, 100000.0)
        self.scission_penalty_input.setValue(3.0)
        self.scission_penalty_input.setToolTip(
            "Penalty multiplier (when Auto BIC is checked) or raw PELT penalty β."
        )
        self.scission_penalty_input.valueChanged.connect(self._mark_params_dirty)
        af.addRow("Scission Penalty / Factor:", self.scission_penalty_input)
        self.scisson_penalty_input = self.scission_penalty_input  # backward-compat alias

        # Post-processing / NMS
        self.min_event_separation_input = QDoubleSpinBox()
        self.min_event_separation_input.setSuffix(" s")
        self.min_event_separation_input.setRange(0.0, 300.0)
        self.min_event_separation_input.setValue(0.5)
        self.min_event_separation_input.valueChanged.connect(self._mark_params_dirty)
        af.addRow("Min Event Separation:", self.min_event_separation_input)

        self.nms_policy_combo = QComboBox()
        self.nms_policy_combo.addItems(["strongest", "earliest"])
        self.nms_policy_combo.currentIndexChanged.connect(self._mark_params_dirty)
        af.addRow("De-duplication Policy:", self.nms_policy_combo)

        controls_layout.addWidget(analysis_group)

        # === 5. Run, Plots & Exports ===
        self.lbl_dirty_warning = QLabel("")
        self.lbl_dirty_warning.setStyleSheet("color: #f39c12; font-weight: bold;")
        self.lbl_dirty_warning.setVisible(False)
        controls_layout.addWidget(self.lbl_dirty_warning)

        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setRange(0, 100)
        controls_layout.addWidget(self.progress_bar)

        self.btn_run_analysis = QPushButton("Run Full Analysis")
        self.btn_run_analysis.setStyleSheet(
            "QPushButton { background-color: #2E7D32; color: white; font-weight: bold; padding: 7px; }"
        )
        self.btn_run_analysis.clicked.connect(self._run_full_analysis)
        self.btn_run_analysis.setEnabled(False)
        controls_layout.addWidget(self.btn_run_analysis)

        plot_row = QHBoxLayout()
        self.btn_show_traces = QPushButton("Show Intensity Traces")
        self.btn_show_traces.clicked.connect(self._show_traces_action)
        self.btn_show_traces.setEnabled(False)
        self.btn_show_summary_plot = QPushButton("Show Summary Plot")
        self.btn_show_summary_plot.clicked.connect(self._show_summary_plot_action)
        self.btn_show_summary_plot.setEnabled(False)
        plot_row.addWidget(self.btn_show_traces)
        plot_row.addWidget(self.btn_show_summary_plot)
        controls_layout.addLayout(plot_row)

        exp_row1 = QHBoxLayout()
        self.btn_export_results = QPushButton("Export Events CSV")
        self.btn_export_results.clicked.connect(self._export_results_action)
        self.btn_export_results.setEnabled(False)
        self.btn_export_roi_summary = QPushButton("Export ROI Summary CSV")
        self.btn_export_roi_summary.clicked.connect(self._export_roi_summary_action)
        self.btn_export_roi_summary.setEnabled(False)
        exp_row1.addWidget(self.btn_export_results)
        exp_row1.addWidget(self.btn_export_roi_summary)
        controls_layout.addLayout(exp_row1)

        exp_row2 = QHBoxLayout()
        self.btn_export_traces = QPushButton("Export Traces CSV")
        self.btn_export_traces.clicked.connect(self._export_traces_action)
        self.btn_export_traces.setEnabled(False)
        self.btn_export_metadata = QPushButton("Export Metadata JSON")
        self.btn_export_metadata.clicked.connect(self._export_metadata_action)
        self.btn_export_metadata.setEnabled(False)
        exp_row2.addWidget(self.btn_export_traces)
        exp_row2.addWidget(self.btn_export_metadata)
        controls_layout.addLayout(exp_row2)

        controls_layout.addStretch()
        splitter.addWidget(controls_scroll)

        # --- Results & Log Area ---
        results_widget = QWidget()
        results_layout = QVBoxLayout(results_widget)
        results_widget.setMinimumHeight(200)

        self.results_table = QTableWidget()
        self.results_table.setColumnCount(8)
        self.results_table.setHorizontalHeaderLabels(
            ["ROI ID", "Type", "Start (s)", "Peak (s)", "End (s)", "Dur (s)", "Events/s/µm²", "Details"]
        )
        self.results_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.results_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.results_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.results_table.cellClicked.connect(self._on_result_row_clicked)
        results_layout.addWidget(QLabel("Analysis Results (click row to jump to event frame):"))
        results_layout.addWidget(self.results_table)

        self.log_display = QTextEdit()
        self.log_display.setReadOnly(True)
        results_layout.addWidget(QLabel("Log:"))
        results_layout.addWidget(self.log_display)

        self.log_handler = QtLogHandler(self.log_display)
        self.log_handler.setFormatter(
            logging.Formatter("%(asctime)s - %(levelname)s - %(name)s - %(message)s")
        )
        logging.getLogger().addHandler(self.log_handler)
        logging.getLogger().setLevel(logging.INFO)

        splitter.addWidget(results_widget)
        # Avoid deprecated viewer.window.qt_viewer access; use clean stretch proportions
        splitter.setStretchFactor(0, 6)
        splitter.setStretchFactor(1, 4)

        self.main_layout.addWidget(splitter)

        QToolTip.setFont(QFont("Arial", 9))
        self.main_widget.setStyleSheet(
            "QToolTip { background-color: #ffffcc; color: black; border: 1px solid #555; padding: 2px; }"
        )

    # ------------------------------------------------------------------
    # Helpers: dirty state, progress bar, worker runner
    # ------------------------------------------------------------------
    def _mark_params_dirty(self):
        if self.analysis_timestamp is not None:
            self.lbl_dirty_warning.setText("Parameters changed since last run — re-run analysis.")
            self.lbl_dirty_warning.setVisible(True)

    def _clear_params_dirty(self):
        self.lbl_dirty_warning.setVisible(False)

    def _set_busy(self, busy: bool, message: str = ""):
        self.progress_bar.setVisible(busy)
        if busy:
            self.progress_bar.setValue(0)
            if message:
                self.progress_bar.setFormat(f"{message} (%p%)")
        else:
            self.progress_bar.setValue(100)
        for btn in (
            self.btn_load_avi,
            self.btn_run_analysis,
            self.btn_stabilize,
            self.btn_auto_detect_rois,
            self.btn_track_drawn,
            self.btn_auto_track_spots,
        ):
            btn.setEnabled((not busy) and (self.greyscale_stack is not None or btn is self.btn_load_avi))

    def _update_progress(self, value_tuple: Tuple[int, int]):
        done, total = value_tuple
        if total > 0:
            pct = int(min(100, max(0, round(100.0 * done / total))))
            self.progress_bar.setValue(pct)

    def _run_background(self, fn, on_returned, on_error=None, busy_label: str = "Working..."):
        """Runs `fn(progress_cb)` in a Napari thread worker (or synchronously when `use_threading=False`)."""
        self._set_busy(True, busy_label)
        if not self.use_threading:
            try:
                res = fn(lambda d, t: self._update_progress((d, t)))
                self._set_busy(False)
                on_returned(res)
            except Exception as e:
                self._set_busy(False)
                if on_error:
                    on_error(e)
                else:
                    show_error(f"Operation failed: {e}")
                    logger.error(f"Operation failed: {e}", exc_info=True)
            return

        @thread_worker
        def _worker():
            return fn(lambda d, t: None)

        worker = _worker()

        def _done(res):
            self._set_busy(False)
            if worker in self._active_workers:
                self._active_workers.remove(worker)
            on_returned(res)

        def _err(e):
            self._set_busy(False)
            if worker in self._active_workers:
                self._active_workers.remove(worker)
            if on_error:
                on_error(e)
            else:
                show_error(f"Operation failed: {e}")
                logger.error(f"Background task failed: {e}", exc_info=True)

        worker.returned.connect(_done)
        worker.errored.connect(_err)
        self._active_workers.append(worker)
        worker.start()

    # ------------------------------------------------------------------
    # Calibration & UI callbacks
    # ------------------------------------------------------------------
    def _on_fps_changed(self):
        self.fps = float(self.fps_input.value())
        self.metadata["fps"] = self.fps
        self._mark_params_dirty()

    def _update_pixel_size(self):
        self.pixel_size_um = float(self.pixel_size_input.value())
        if self.roi_manager:
            for roi_obj in self.roi_manager.get_all_rois():
                roi_obj.set_area_physical(self.pixel_size_um)
        self._mark_params_dirty()

    def _on_threshold_mode_changed(self):
        idx = self.threshold_mode_combo.currentIndex()
        is_otsu = idx == 0
        self.cb_use_otsu.setChecked(is_otsu)
        self.threshold_value_input.setEnabled(not is_otsu)
        if idx == 1:
            self.threshold_value_input.setValue(3.5)
        self._mark_params_dirty()

    def _on_roi_mode_changed(self):
        if self.btn_add_roi_mode.isChecked():
            self._toggle_roi_drawing_mode()

    def _get_frame_slice(self) -> Tuple[int, int]:
        if self.greyscale_stack is None:
            return 0, 0
        total = self.greyscale_stack.shape[0]
        return utilities.format_frame_range(
            self.start_frame_input.value(), self.end_frame_input.value(), total
        )

    def _get_signal_key(self) -> Tuple[str, str]:
        idx = self.signal_mode_combo.currentIndex()
        if idx == 0:
            return "dFF0", "ΔF/F₀"
        if idx == 1:
            return "dF", "ΔF (a.u.)"
        return "corrected", "Intensity (a.u.)"

    # ------------------------------------------------------------------
    # 1. File Loading & Calibration
    # ------------------------------------------------------------------
    def _load_file_action(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self.main_widget,
            "Open Microscopy Video or Stack",
            "",
            "Microscopy Media (*.avi *.mov *.mp4 *.mkv *.m4v *.tif *.tiff);;"
            "Video Files (*.avi *.mov *.mp4 *.mkv);;TIFF Stacks (*.tif *.tiff);;All Files (*.*)",
        )
        if not file_path:
            return
        self.load_media_from_path(file_path)

    def load_media_from_path(self, file_path: str):
        """Programmatic / GUI entry point to load a media file asynchronously or synchronously."""
        default_fps = float(self.fps_input.value())

        def _task(progress_cb):
            return io_operations.load_greyscale_stack(
                file_path, fps=default_fps, lazy=True, progress_callback=progress_cb
            )

        def _on_loaded(result):
            stack, meta = result
            if stack is None or meta is None:
                show_error(f"Failed to load file: {file_path}")
                self.lbl_file_info.setText("Failed to load file.")
                return

            self.original_stack = stack
            self.greyscale_stack = stack
            self.drift_shifts = None
            self.drift_summary = None
            self.metadata = dict(meta)

            self.fps_input.blockSignals(True)
            self.fps_input.setValue(float(meta["fps"]))
            self.fps_input.blockSignals(False)
            self.fps = float(meta["fps"])

            if "pixel_size_um" in meta and meta["pixel_size_um"] > 0:
                self.pixel_size_input.setValue(float(meta["pixel_size_um"]))

            n_frames = int(meta["frame_count"])
            self.start_frame_input.blockSignals(True)
            self.end_frame_input.blockSignals(True)
            self.start_frame_input.setRange(0, max(0, n_frames - 1))
            self.end_frame_input.setRange(1, max(1, n_frames))
            self.start_frame_input.setValue(0)
            self.end_frame_input.setValue(n_frames)
            self.start_frame_input.blockSignals(False)
            self.end_frame_input.blockSignals(False)

            fname = os.path.basename(file_path)
            lazy_tag = " [memmap]" if meta.get("lazy_loaded") else ""
            self.lbl_file_info.setText(
                f"Loaded: {fname}{lazy_tag}\n"
                f"Frames: {n_frames}, FPS: {self.fps:.2f}, Size: {meta['height']}x{meta['width']} ({meta.get('dtype', '')})"
            )

            self._display_image_stack(stack, name=f"Greyscale_{fname}")
            self.roi_manager = roi_handler.ROIManager(stack.shape)
            self._setup_shapes_layer()

            for b in (
                self.btn_add_roi_mode,
                self.btn_delete_roi,
                self.btn_clear_rois,
                self.btn_import_rois,
                self.btn_stabilize,
                self.btn_auto_detect_rois,
                self.btn_track_drawn,
                self.btn_auto_track_spots,
                self.btn_run_analysis,
            ):
                b.setEnabled(True)
            self.btn_revert_drift.setEnabled(False)
            self.btn_export_shifts.setEnabled(False)
            self.btn_export_rois.setEnabled(False)
            self.btn_export_roi_img.setEnabled(False)
            show_info(f"Loaded {fname} ({n_frames} frames @ {self.fps:.2f} FPS).")

        self._run_background(_task, _on_loaded, busy_label="Loading media")

    def _display_image_stack(self, stack: np.ndarray, name: str):
        for layer_attr in ("current_image_layer", "tracks_layer"):
            layer = getattr(self, layer_attr, None)
            if layer is not None and layer in self.viewer.layers:
                self.viewer.layers.remove(layer)
            setattr(self, layer_attr, None)

        self.current_image_layer = self.viewer.add_image(
            stack, name=name, metadata=self.metadata
        )
        self.viewer.dims.current_step = (0, 0, 0)
        self.viewer.reset_view()

    # ------------------------------------------------------------------
    # 2. Drift Stabilization, Auto-ROIs, & Tracking
    # ------------------------------------------------------------------
    def _stabilize_drift_action(self):
        if self.original_stack is None:
            show_warning("Load a video/stack first.")
            return

        ref_mode = self.drift_mode_combo.currentText()
        cur_frame = int(self.viewer.dims.current_step[0]) if len(self.viewer.dims.current_step) > 0 else 0
        src_stack = self.original_stack

        def _task(progress_cb):
            return registration.stabilize_stack(
                src_stack,
                reference_mode=ref_mode,
                reference_frame=cur_frame,
                progress_callback=progress_cb,
            )

        def _on_done(result):
            stab_stack, shifts, summary = result
            self.greyscale_stack = stab_stack
            self.drift_shifts = shifts
            self.drift_summary = summary
            if self.current_image_layer is not None and self.current_image_layer in self.viewer.layers:
                self.current_image_layer.data = stab_stack
                self.current_image_layer.name = f"Stabilized_{os.path.basename(self.metadata.get('file_path', 'stack'))}"
            self.btn_revert_drift.setEnabled(True)
            self.btn_export_shifts.setEnabled(True)
            self._mark_params_dirty()
            show_info(
                f"Drift stabilized ({ref_mode}): max={summary['max_shift_px']:.2f} px, "
                f"RMS={summary['rms_shift_px']:.2f} px."
            )

        self._run_background(_task, _on_done, busy_label="Stabilizing drift")

    def _revert_drift_action(self):
        if self.original_stack is None:
            return
        self.greyscale_stack = self.original_stack
        self.drift_shifts = None
        self.drift_summary = None
        if self.current_image_layer is not None and self.current_image_layer in self.viewer.layers:
            self.current_image_layer.data = self.original_stack
            self.current_image_layer.name = f"Greyscale_{os.path.basename(self.metadata.get('file_path', 'stack'))}"
        self.btn_revert_drift.setEnabled(False)
        self.btn_export_shifts.setEnabled(False)
        self._mark_params_dirty()
        show_info("Reverted to unstabilized raw greyscale stack.")

    def _export_shifts_action(self):
        if self.drift_shifts is None:
            show_warning("No drift shifts available. Run Stabilize Drift first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self.main_widget, "Export Drift Shifts CSV", "drift_shifts.csv", "CSV Files (*.csv)"
        )
        if path:
            if registration.export_shifts_to_csv(path, self.drift_shifts, self.fps, self.pixel_size_um):
                show_info(f"Exported drift shifts to {path}")

    def _auto_detect_rois_action(self):
        if self.greyscale_stack is None or self.roi_manager is None:
            show_warning("Please load a video/stack first.")
            return

        method = self.auto_roi_method_combo.currentText()
        radius = float(self.auto_roi_radius_input.value())
        snr_thr = float(self.auto_roi_snr_input.value())
        include_bg = self.cb_include_bg_roi.isChecked()
        ref_frame = int(self.viewer.dims.current_step[0]) if len(self.viewer.dims.current_step) > 0 else 0
        t0, t1 = self._get_frame_slice()
        sub_stack = self.greyscale_stack[t0:t1]
        local_ref = max(0, min(ref_frame - t0, sub_stack.shape[0] - 1))

        proposals = tracking.detect_active_rois(
            sub_stack,
            method=method,
            threshold_sigma=snr_thr,
            roi_radius_px=radius,
            reference_frame=local_ref,
            include_background_roi=include_bg,
        )
        if not proposals:
            show_warning("No active spots exceeded the SNR threshold. Try lowering SNR threshold.")
            return

        self._populate_shapes_from_proposals(proposals, clear_existing=False)
        show_info(f"Auto-detected {len(proposals)} ROIs via '{method}'.")

    def _populate_shapes_from_proposals(self, proposals: List[Dict[str, Any]], clear_existing: bool = False):
        if self.roi_manager is None or self.shapes_layer is None:
            return
        if clear_existing:
            self.roi_manager.clear()

        self._syncing_shapes = True
        try:
            existing_verts = [] if clear_existing else [r.vertices for r in self.roi_manager.get_all_rois()]
            for p in proposals:
                roi_obj = self.roi_manager.add_roi(
                    p["vertices"],
                    shape_index=len(existing_verts),
                    is_background=bool(p.get("is_background", False)),
                )
                if roi_obj is not None:
                    roi_obj.set_area_physical(self.pixel_size_um)
                    if "trajectory" in p and p["trajectory"] is not None:
                        roi_obj.set_trajectory(p["trajectory"], anchor_frame=int(p.get("anchor_frame", 0)))
                    existing_verts.append(roi_obj.vertices)
            self._push_rois_to_shapes_layer()
        finally:
            self._syncing_shapes = False
        self._update_roi_buttons()

    def _track_existing_rois_action(self):
        if self.greyscale_stack is None or self.roi_manager is None or not self.roi_manager.get_all_rois():
            show_warning("Draw or auto-detect at least one ROI before tracking.")
            return

        ref_frame = int(self.viewer.dims.current_step[0]) if len(self.viewer.dims.current_step) > 0 else 0
        search_r = float(self.track_disp_input.value())
        roi_centers = {r.id: r.centroid for r in self.roi_manager.get_all_rois() if not r.is_background}
        if not roi_centers:
            show_warning("No non-background ROIs available to track.")
            return
        stack = self.greyscale_stack

        def _task(progress_cb):
            return tracking.track_existing_rois(
                stack,
                roi_centers=roi_centers,
                reference_frame=ref_frame,
                search_radius_px=search_r,
                progress_callback=progress_cb,
            )

        def _on_done(trajs: Dict[int, np.ndarray]):
            for rid, traj in trajs.items():
                roi_obj = self.roi_manager.get_roi(rid)
                if roi_obj is not None:
                    roi_obj.set_trajectory(traj, anchor_frame=ref_frame)
            self._show_tracks_layer(trajs)
            self._mark_params_dirty()
            show_info(f"Tracked {len(trajs)} ROIs across all {stack.shape[0]} frames.")

        self._run_background(_task, _on_done, busy_label="Tracking ROIs")

    def _auto_track_spots_action(self):
        if self.greyscale_stack is None or self.roi_manager is None:
            show_warning("Please load a video/stack first.")
            return

        max_disp = float(self.track_disp_input.value())
        radius = float(self.auto_roi_radius_input.value())
        snr_thr = float(self.auto_roi_snr_input.value())
        stack = self.greyscale_stack
        h, w = stack.shape[1], stack.shape[2]

        def _task(progress_cb):
            return tracking.track_spots_across_frames(
                stack,
                threshold_sigma=snr_thr,
                max_displacement_px=max_disp,
                roi_radius_px=radius,
                progress_callback=progress_cb,
            )

        def _on_done(tracks: List[Dict[str, Any]]):
            if not tracks:
                show_warning("No persistent spot tracks found. Try lowering SNR threshold.")
                return
            proposals = []
            for tr in tracks[:30]:
                y0, x0 = tr["full_coords"][tr["anchor_frame"]]
                verts = tracking.make_circle_polygon(y0, x0, radius, (h, w))
                proposals.append(
                    {
                        "vertices": verts,
                        "trajectory": tr["full_coords"],
                        "anchor_frame": tr["anchor_frame"],
                        "is_background": False,
                    }
                )
            self._populate_shapes_from_proposals(proposals, clear_existing=True)
            trajs_by_roi = {
                r.id: r.trajectory for r in self.roi_manager.get_all_rois() if r.is_tracked
            }
            self._show_tracks_layer(trajs_by_roi)
            self._mark_params_dirty()
            show_info(f"Auto-tracked {len(proposals)} moving spots via Hungarian linking.")

        self._run_background(_task, _on_done, busy_label="Tracking spots")

    def _show_tracks_layer(self, trajs_by_id: Dict[int, np.ndarray]):
        arr = tracking.tracks_to_napari_array(trajs_by_id)
        if self.tracks_layer is not None and self.tracks_layer in self.viewer.layers:
            self.viewer.layers.remove(self.tracks_layer)
        if len(arr) > 0:
            self.tracks_layer = self.viewer.add_tracks(arr, name="Tracked ROIs")

    # ------------------------------------------------------------------
    # 3. Napari Shapes Layer & Full Bidirectional ROI Sync
    # ------------------------------------------------------------------
    def _setup_shapes_layer(self):
        if self.shapes_layer is not None and self.shapes_layer in self.viewer.layers:
            self.viewer.layers.remove(self.shapes_layer)

        # Initialize features upfront to prevent Napari style_encoding RuntimeWarning
        self.shapes_layer = self.viewer.add_shapes(
            data=[],
            name="ROIs",
            ndim=2,
            face_color="transparent",
            edge_color="red",
            edge_width=2,
            features={"roi_id": np.array([], dtype=object)},
            text={"string": "{roi_id}", "anchor": "center", "size": 12, "color": "yellow"},
        )
        self.shapes_layer.events.data.connect(self._on_roi_added_or_changed)
        self.btn_add_roi_mode.setChecked(False)
        self._toggle_roi_drawing_mode()

    def _push_rois_to_shapes_layer(self):
        """Synchronize ROIManager -> Napari Shapes layer cleanly without triggering recursion."""
        if self.shapes_layer is None or self.roi_manager is None:
            return
        rois = self.roi_manager.get_all_rois()
        for idx, roi_obj in enumerate(rois):
            roi_obj.shape_index = idx
        verts_list = [r.vertices for r in rois]
        labels = [f"{r.id} (BG)" if r.is_background else str(r.id) for r in rois]
        edge_colors = ["cyan" if r.is_background else "red" for r in rois]

        self._syncing_shapes = True
        try:
            self.shapes_layer.data = []
            if verts_list:
                self.shapes_layer.add_polygons(
                    verts_list,
                    edge_color=edge_colors,
                    face_color="transparent",
                    edge_width=2,
                )
            self.shapes_layer.features = {"roi_id": np.array(labels, dtype=object)}
            self.shapes_layer.refresh()
        finally:
            self._syncing_shapes = False

    def _on_roi_added_or_changed(self, event=None):
        """Bidirectional sync handler for draw, vertex edit/move, and Delete key."""
        if self._syncing_shapes or self.roi_manager is None or self.shapes_layer is None:
            return

        shapes_data = list(self.shapes_layer.data)
        feat_ids: List[Optional[int]] = []
        try:
            if "roi_id" in self.shapes_layer.features:
                for val in self.shapes_layer.features["roi_id"]:
                    s = str(val).split()[0].strip() if val is not None else ""
                    feat_ids.append(int(s) if s.isdigit() else None)
        except Exception:
            feat_ids = []

        added, deleted_ids, modified = self.roi_manager.sync_with_shapes_data(
            shapes_data,
            existing_roi_ids=feat_ids if len(feat_ids) == len(shapes_data) else None,
            pixel_size_um=self.pixel_size_um,
        )

        # Update Napari text labels cleanly
        rois = self.roi_manager.get_all_rois()
        labels = []
        for idx in range(len(shapes_data)):
            r = self.roi_manager.get_roi_by_shape_index(idx)
            if r is not None:
                labels.append(f"{r.id} (BG)" if r.is_background else str(r.id))
            else:
                labels.append("")

        self._syncing_shapes = True
        try:
            self.shapes_layer.features = {"roi_id": np.array(labels, dtype=object)}
        finally:
            self._syncing_shapes = False

        for r in added:
            show_info(f"ROI {r.id} added (Area: {r.area_pixels:.1f} px, {r.area_sq_um or 0:.2f} µm²).")
        for r in modified:
            logger.info(f"ROI {r.id} geometry updated (Area: {r.area_pixels:.1f} px, {r.area_sq_um or 0:.2f} µm²).")
        if deleted_ids:
            show_info(f"Removed ROI(s): {', '.join(map(str, deleted_ids))}.")

        if added:
            self.shapes_layer.selected_data = {added[-1].shape_index}

        self._update_roi_buttons()
        if added or deleted_ids or modified:
            self._mark_params_dirty()

    def _update_roi_buttons(self):
        has_rois = self.roi_manager is not None and len(self.roi_manager.get_all_rois()) > 0
        self.btn_export_rois.setEnabled(has_rois)
        self.btn_export_roi_img.setEnabled(has_rois)

    def _toggle_roi_drawing_mode(self):
        if self.shapes_layer is None:
            return
        if self.btn_add_roi_mode.isChecked():
            mode_map = {
                "Rectangle": ("add_rectangle", "Click and drag to draw rectangles."),
                "Ellipse": ("add_ellipse", "Click and drag to draw ellipses."),
                "Polygon": ("add_polygon", "Click vertices to draw polygons; double-click to finish."),
                "Path (Freehand)": ("add_path", "Click and drag to draw freehand paths."),
            }
            mode, msg = mode_map.get(self.roi_mode_combo.currentText(), ("add_rectangle", ""))
            self.shapes_layer.mode = mode
            self.btn_add_roi_mode.setText("Finish Drawing")
            show_info(f"ROI drawing active: {msg}")
        else:
            self.shapes_layer.mode = "select"
            self.btn_add_roi_mode.setText("Activate ROI Drawing")

    def _delete_selected_rois(self):
        if self.shapes_layer is None or self.roi_manager is None:
            return
        sel = sorted(self.shapes_layer.selected_data, reverse=True)
        if not sel:
            show_warning("Select one or more ROIs in the Shapes layer first.")
            return
        for idx in sel:
            roi_obj = self.roi_manager.get_roi_by_shape_index(idx)
            if roi_obj is not None:
                self.roi_manager.remove_roi(roi_obj.id)
        self._push_rois_to_shapes_layer()
        self._update_roi_buttons()
        self._mark_params_dirty()
        show_info(f"Deleted {len(sel)} selected ROI(s).")

    def _clear_all_rois(self):
        if self.roi_manager:
            self.roi_manager.clear()
        if self.shapes_layer:
            self._syncing_shapes = True
            try:
                self.shapes_layer.data = []
                self.shapes_layer.features = {"roi_id": np.array([], dtype=object)}
                self.shapes_layer.refresh()
            finally:
                self._syncing_shapes = False
        if self.tracks_layer is not None and self.tracks_layer in self.viewer.layers:
            self.viewer.layers.remove(self.tracks_layer)
            self.tracks_layer = None
        self._update_roi_buttons()
        self._mark_params_dirty()
        show_info("All ROIs cleared.")

    def _export_rois_action(self):
        if self.roi_manager is None or not self.roi_manager.get_all_rois():
            show_warning("No ROIs available to export.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self.main_widget, "Export ROIs to CSV", "rois.csv", "CSV Files (*.csv)"
        )
        if path and self.roi_manager.export_rois_to_csv(path):
            show_info(f"Exported ROIs to {path}")

    def _import_rois_action(self):
        if self.roi_manager is None:
            show_warning("Load a video/stack before importing ROIs.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self.main_widget, "Import ROIs from CSV", "", "CSV Files (*.csv)"
        )
        if not path:
            return
        imported = self.roi_manager.import_rois_from_csv(
            path, pixel_size_um=self.pixel_size_um, clear_existing=True
        )
        if imported:
            self._push_rois_to_shapes_layer()
            self._update_roi_buttons()
            self._mark_params_dirty()
            show_info(f"Imported {len(imported)} ROIs from {os.path.basename(path)}.")
        else:
            show_error("Failed to import ROIs from CSV.")

    def _export_annotated_roi_image(self):
        """Render publication-ready frame with clearly numbered ROIs and calibrated scale bar."""
        if self.greyscale_stack is None or self.roi_manager is None or not self.roi_manager.get_all_rois():
            show_warning("Load media and define ROIs first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self.main_widget,
            "Export Annotated ROI Frame",
            "transiscope_rois.png",
            "PNG Image (*.png);;SVG Vector (*.svg);;PDF Document (*.pdf)",
        )
        if not path:
            return

        cur_t = int(self.viewer.dims.current_step[0]) if len(self.viewer.dims.current_step) > 0 else 0
        cur_t = max(0, min(cur_t, self.greyscale_stack.shape[0] - 1))
        frame = np.asarray(self.greyscale_stack[cur_t], dtype=np.float64)
        h, w = frame.shape

        fig = Figure(figsize=(6, 6), dpi=300)
        ax = fig.add_subplot(111)
        ax.imshow(frame, cmap="gray")
        for roi in self.roi_manager.get_all_rois():
            verts = np.vstack([roi.vertices, roi.vertices[0]])
            color = "#00E5FF" if roi.is_background else "#FF3B30"
            ax.plot(verts[:, 1], verts[:, 0], color=color, lw=1.6)
            cy, cx = roi.centroid
            lbl = f"{roi.id} (BG)" if roi.is_background else str(roi.id)
            ax.text(
                cx,
                cy,
                lbl,
                color="yellow",
                fontsize=9,
                fontweight="bold",
                ha="center",
                va="center",
                bbox={"facecolor": "black", "alpha": 0.55, "pad": 1.2, "edgecolor": "none"},
            )

        # Draw calibrated scale bar in lower-left
        bar_um = 5.0 if (w * self.pixel_size_um) >= 15.0 else round(w * self.pixel_size_um * 0.2, 1)
        bar_px = bar_um / self.pixel_size_um if self.pixel_size_um > 0 else 0.0
        if 5.0 <= bar_px <= w * 0.5:
            x0 = w * 0.06
            y0 = h * 0.92
            ax.plot([x0, x0 + bar_px], [y0, y0], color="white", lw=3.0)
            ax.text(
                x0 + bar_px / 2.0,
                y0 - h * 0.025,
                f"{bar_um:g} µm",
                color="white",
                fontsize=9,
                fontweight="bold",
                ha="center",
                va="bottom",
            )

        ax.set_axis_off()
        fig.tight_layout(pad=0.1)
        fig.savefig(path, dpi=300, bbox_inches="tight")
        show_info(f"Exported annotated ROI figure to {path}")

    # ------------------------------------------------------------------
    # 4. Data-Driven Parameter Estimation (Consensus Pool)
    # ------------------------------------------------------------------
    def _auto_set_dog_params(self):
        """
        Estimate Global Consensus DoG parameters independently across all selected ROIs
        (avoiding naive trace averaging that cancels out asynchronous transients).
        """
        if self.roi_manager is None or self.shapes_layer is None or self.greyscale_stack is None:
            show_warning("Please load media and draw at least one ROI first.")
            return

        selected_indices = list(self.shapes_layer.selected_data)
        if not selected_indices:
            # Default to all non-background ROIs if user didn't explicitly highlight one
            rois = [r for r in self.roi_manager.get_all_rois() if not r.is_background]
        else:
            rois = [
                r
                for idx in selected_indices
                if (r := self.roi_manager.get_roi_by_shape_index(idx)) is not None
            ]

        if not rois:
            show_warning("No ROIs available for parameter estimation.")
            return

        sig_key, _ = self._get_signal_key()
        frame_slice = self._get_frame_slice()
        use_bg = self.cb_local_bg.isChecked()
        base_win = float(self.baseline_win_input.value())

        traces: List[np.ndarray] = []
        for roi_obj in rois:
            excl = self.roi_manager.get_combined_mask(exclude_roi_id=roi_obj.id) if use_bg else None
            tdict = roi_obj.extract_traces(
                self.greyscale_stack,
                fps=self.fps,
                use_local_background=use_bg,
                exclude_mask=excl,
                baseline_window_s=base_win,
                frame_slice=frame_slice,
            )
            if tdict is not None:
                traces.append(tdict[sig_key])

        consensus = analysis_processor.estimate_dog_params_consensus(traces, mode="nearest")
        if consensus is None:
            show_warning(
                "No peaks exceeded the statistical noise floor in the selected ROIs; "
                "keeping existing DoG parameters."
            )
            return

        s1, s2, prom, details = consensus
        self.dog_sigma1_input.setValue(s1)
        self.dog_sigma2_input.setValue(s2)
        self.dog_prominence_input.setValue(prom)
        show_info(
            f"Consensus DoG params updated from {details['n_active_rois_used']}/{details['n_input_rois']} "
            f"active ROIs: σ₁={s1:.2f}, σ₂={s2:.2f}, prom={prom:.4f}."
        )

    # ------------------------------------------------------------------
    # 5. Full Analysis Execution (Background Thread)
    # ------------------------------------------------------------------
    def _run_full_analysis(self):
        if self.greyscale_stack is None or self.roi_manager is None or not self.roi_manager.get_all_rois():
            show_warning("Please load media and define at least one ROI before running analysis.")
            return
        if self.fps <= 0:
            show_error("Frame Rate (FPS) must be positive.")
            return

        # Snapshot all parameters upfront so thread execution is deterministic and safe
        frame_slice = self._get_frame_slice()
        t_start, t_end = frame_slice
        n_frames = t_end - t_start
        duration_s = n_frames / self.fps
        sig_key, sig_label = self._get_signal_key()
        use_bg = self.cb_local_bg.isChecked()
        base_win = float(self.baseline_win_input.value())
        per_roi_adaptive = self.param_mode_combo.currentIndex() == 1

        en_thresh = self.cb_enable_threshold.isChecked()
        thresh_mode_idx = self.threshold_mode_combo.currentIndex()
        thresh_method = ["otsu", "mad_z", "manual"][thresh_mode_idx]
        thresh_val = float(self.threshold_value_input.value())
        max_dur_s = float(self.max_event_dur_input.value())
        max_dur_frames = int(round(max_dur_s * self.fps)) if max_dur_s > 0 else None

        en_dog = self.cb_enable_dog.isChecked()
        s1_global = float(self.dog_sigma1_input.value())
        s2_global = float(self.dog_sigma2_input.value())
        prom_global = float(self.dog_prominence_input.value())

        en_scission = self.cb_enable_scission.isChecked()
        sciss_model = self.scission_model_combo.currentText()
        sciss_auto_pen = self.cb_scission_auto_pen.isChecked()
        sciss_pen_val = float(self.scission_penalty_input.value())

        min_sep = float(self.min_event_separation_input.value())
        nms_policy = self.nms_policy_combo.currentText()

        rois_snapshot = self.roi_manager.get_all_rois()
        stack = self.greyscale_stack
        fps = self.fps
        px_um = self.pixel_size_um
        roi_mgr = self.roi_manager

        logger.info("--- Starting Full Analysis (TransiScope v2.0) ---")

        def _task(progress_cb):
            all_events: List[analysis_processor.Event] = []
            events_by_roi: Dict[int, List[analysis_processor.Event]] = {}
            traces_by_roi: Dict[int, Dict[str, np.ndarray]] = {}
            summary_stats: Dict[int, Dict[str, Any]] = {}
            summary_rows: List[Dict[str, Any]] = []

            total_rois = len(rois_snapshot)
            for idx, roi_obj in enumerate(rois_snapshot):
                roi_obj.set_area_physical(px_um)
                excl = roi_mgr.get_combined_mask(exclude_roi_id=roi_obj.id) if use_bg else None
                tdict = roi_obj.extract_traces(
                    stack,
                    fps=fps,
                    use_local_background=use_bg,
                    exclude_mask=excl,
                    baseline_window_s=base_win,
                    frame_slice=frame_slice,
                )
                if tdict is None:
                    continue

                trace = tdict[sig_key]
                tdict["analyzed"] = trace
                noise_sigma = analysis_processor.estimate_trace_noise_sigma(trace)
                roi_events: List[analysis_processor.Event] = []
                params_used_parts: List[str] = [f"sig={sig_key}"]

                # 1. Threshold Detection
                if en_thresh:
                    ev_t = analysis_processor.detect_events_threshold(
                        trace,
                        fps=fps,
                        roi_id=roi_obj.id,
                        threshold_value=thresh_val if thresh_method == "manual" else None,
                        method=thresh_method,
                        mad_z_threshold=thresh_val if thresh_method == "mad_z" else 3.5,
                        max_duration_frames=max_dur_frames,
                    )
                    roi_events.extend(ev_t)
                    params_used_parts.append(f"thresh={thresh_method}")

                # 2. 1D DoG Detection (mode='nearest')
                if en_dog:
                    s1_use, s2_use = s1_global, s2_global
                    prom_use: Optional[float] = prom_global if prom_global > 0 else None
                    skip_dog = False

                    if per_roi_adaptive:
                        est = analysis_processor.estimate_dog_params_from_trace(trace, mode="nearest")
                        if est is not None:
                            s1_use, s2_use, prom_use = est
                        else:
                            # Quiet/background ROI with no transient above universal noise floor
                            skip_dog = True
                            params_used_parts.append("dog=adaptive_null")

                    if not skip_dog and s2_use > s1_use and len(trace) >= max(5, int(np.ceil(s2_use * 3))):
                        tdict["dog"] = analysis_processor.compute_dog_signal(
                            trace, sigma1=s1_use, sigma2=s2_use, mode="nearest"
                        )
                        ev_d = analysis_processor.detect_events_dog(
                            trace,
                            fps=fps,
                            roi_id=roi_obj.id,
                            sigma1=s1_use,
                            sigma2=s2_use,
                            min_prominence=prom_use,
                            mode="nearest",
                            max_duration_frames=max_dur_frames,
                        )
                        roi_events.extend(ev_d)
                        params_used_parts.append(
                            f"dog=({s1_use:.2f},{s2_use:.2f},{prom_use if prom_use is not None else 'auto'})"
                        )

                # 3. Scission Step Detection (PELT)
                if en_scission:
                    ev_s = analysis_processor.detect_events_scission(
                        trace,
                        fps=fps,
                        roi_id=roi_obj.id,
                        model_type=sciss_model,
                        penalty_value=None if sciss_auto_pen else sciss_pen_val,
                        penalty_factor=sciss_pen_val if sciss_auto_pen else 3.0,
                        max_duration_frames=max_dur_frames,
                    )
                    roi_events.extend(ev_s)
                    params_used_parts.append(
                        f"scission=({sciss_model},{'auto*' if sciss_auto_pen else ''}{sciss_pen_val:.2f})"
                    )

                # 4. Strength-Preserving Temporal NMS
                filtered = analysis_processor.filter_duplicate_events(
                    roi_events, min_separation_seconds=min_sep, keep_policy=nms_policy
                )
                all_events.extend(filtered)
                events_by_roi[roi_obj.id] = filtered
                traces_by_roi[roi_obj.id] = tdict

                # 5. Rate, Poisson SE & Exact Garwood 95% CI, and IEI stats
                area_um2 = float(roi_obj.area_sq_um or 0.0)
                unc = analysis_processor.compute_roi_rate_stats(len(filtered), duration_s, area_um2)
                iei = analysis_processor.compute_iei_statistics(filtered)

                summary_stats[roi_obj.id] = {
                    "rate": unc["rate"],
                    "se": unc["poisson_se"],
                    "ci_lower": unc["ci_lower"],
                    "ci_upper": unc["ci_upper"],
                    "count": len(filtered),
                    "raw_count": len(roi_events),
                    "area_sq_um": area_um2,
                    "is_background": bool(roi_obj.is_background),
                }
                summary_rows.append(
                    {
                        "roi_id": roi_obj.id,
                        "is_background": int(roi_obj.is_background),
                        "is_tracked": int(roi_obj.is_tracked),
                        "area_pixels": f"{roi_obj.area_pixels:.1f}",
                        "area_sq_um": f"{area_um2:.4f}",
                        "duration_s": f"{duration_s:.3f}",
                        "raw_event_count": len(roi_events),
                        "filtered_event_count": len(filtered),
                        "norm_rate_events_per_s_um2": f"{unc['rate']:.6e}",
                        "poisson_se": f"{unc['poisson_se']:.6e}",
                        "poisson_ci95_lower": f"{unc['ci_lower']:.6e}",
                        "poisson_ci95_upper": f"{unc['ci_upper']:.6e}",
                        "mean_iei_s": f"{iei['mean_iei_s']:.4f}" if iei["mean_iei_s"] is not None else "",
                        "median_iei_s": f"{iei['median_iei_s']:.4f}" if iei["median_iei_s"] is not None else "",
                        "cv_iei": f"{iei['cv_iei']:.4f}" if iei["cv_iei"] is not None else "",
                        "noise_sigma": f"{noise_sigma:.6f}",
                        "parameters_used": "; ".join(params_used_parts),
                    }
                )
                logger.info(
                    f"ROI {roi_obj.id}: raw={len(roi_events)}, filtered={len(filtered)}, "
                    f"rate={unc['rate']:.4e} ± {unc['poisson_se']:.2e} "
                    f"(95% CI [{unc['ci_lower']:.2e}, {unc['ci_upper']:.2e}])"
                )
                progress_cb(idx + 1, total_rois)

            return all_events, events_by_roi, traces_by_roi, summary_stats, summary_rows

        def _on_complete(result):
            all_events, events_by_roi, traces_by_roi, summary_stats, summary_rows = result
            self.analysis_timestamp = datetime.now()
            self.all_detected_events = all_events
            self.events_by_roi = events_by_roi
            self.traces_by_roi = traces_by_roi
            self.roi_summary_stats = summary_stats
            self.roi_summary_rows = summary_rows

            self.last_run_metadata = {
                "transiscope_version": __version__,
                "analysis_timestamp": self.analysis_timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                "file_path": self.metadata.get("file_path", ""),
                "fps": fps,
                "pixel_size_um": px_um,
                "frame_range": [t_start, t_end],
                "duration_s": duration_s,
                "drift_stabilized": self.drift_shifts is not None,
                "drift_summary": self.drift_summary,
                "local_background_subtraction": use_bg,
                "signal_mode": sig_key,
                "baseline_window_s": base_win,
                "parameter_mode": "per_roi_adaptive" if per_roi_adaptive else "global_consensus",
                "threshold": {"enabled": en_thresh, "method": thresh_method, "value": thresh_val},
                "dog": {
                    "enabled": en_dog,
                    "mode": "nearest",
                    "sigma1": s1_global,
                    "sigma2": s2_global,
                    "min_prominence": prom_global,
                },
                "scission": {
                    "enabled": en_scission,
                    "model": sciss_model,
                    "auto_bic": sciss_auto_pen,
                    "penalty_or_factor": sciss_pen_val,
                },
                "min_separation_s": min_sep,
                "nms_policy": nms_policy,
                "max_event_duration_s": max_dur_s,
                "n_rois": len(summary_rows),
                "total_unique_events": len(all_events),
            }

            # Populate results table
            self.results_table.setRowCount(0)
            for ev in all_events:
                r = self.results_table.rowCount()
                self.results_table.insertRow(r)
                rate_val = summary_stats[ev.roi_id]["rate"]
                self.results_table.setItem(r, 0, QTableWidgetItem(str(ev.roi_id)))
                self.results_table.setItem(r, 1, QTableWidgetItem(ev.event_type))
                self.results_table.setItem(r, 2, QTableWidgetItem(f"{ev.start_time:.2f}"))
                self.results_table.setItem(r, 3, QTableWidgetItem(f"{ev.peak_time:.2f}"))
                self.results_table.setItem(r, 4, QTableWidgetItem(f"{ev.end_time:.2f}"))
                self.results_table.setItem(r, 5, QTableWidgetItem(f"{ev.duration:.2f}"))
                self.results_table.setItem(r, 6, QTableWidgetItem(f"{rate_val:.3e}"))
                prop_str = ", ".join(
                    f"{k}:{v:.3f}" if isinstance(v, float) else f"{k}:{v}"
                    for k, v in ev.properties.items()
                )
                self.results_table.setItem(r, 7, QTableWidgetItem(prop_str))

            has_traces = len(traces_by_roi) > 0
            self.btn_show_traces.setEnabled(has_traces)
            self.btn_show_summary_plot.setEnabled(len(summary_stats) > 0)
            self.btn_export_results.setEnabled(len(all_events) > 0)
            self.btn_export_roi_summary.setEnabled(len(summary_rows) > 0)
            self.btn_export_traces.setEnabled(has_traces)
            self.btn_export_metadata.setEnabled(True)
            self._clear_params_dirty()

            show_info(
                f"Analysis complete: {len(all_events)} unique events across {len(summary_rows)} ROIs."
            )
            logger.info("--- Full Analysis Finished ---")

        self._run_background(_task, _on_complete, busy_label="Running analysis")

    def _on_result_row_clicked(self, row: int, _col: int):
        """Jump Napari time slider to the clicked event's peak frame and highlight its ROI."""
        if row < 0 or row >= len(self.all_detected_events):
            return
        ev = self.all_detected_events[row]
        t0, _ = self._get_frame_slice()
        target_frame = t0 + ev.peak_frame
        if self.greyscale_stack is not None:
            target_frame = max(0, min(target_frame, self.greyscale_stack.shape[0] - 1))
            step = list(self.viewer.dims.current_step)
            if step:
                step[0] = target_frame
                self.viewer.dims.current_step = tuple(step)
        if self.roi_manager is not None and self.shapes_layer is not None:
            roi_obj = self.roi_manager.get_roi(ev.roi_id)
            if roi_obj is not None and 0 <= roi_obj.shape_index < len(self.shapes_layer.data):
                self.shapes_layer.selected_data = {roi_obj.shape_index}

    # ------------------------------------------------------------------
    # 6. Visualizations & Exports
    # ------------------------------------------------------------------
    def _show_traces_action(self):
        if not self.traces_by_roi:
            show_warning("Run analysis first to inspect fluorescence intensity traces.")
            return
        _, sig_label = self._get_signal_key()
        dlg = TraceViewerDialog(
            self.main_widget,
            self.traces_by_roi,
            self.events_by_roi,
            signal_mode_label=sig_label,
        )
        dlg.show()  # Non-modal so user can inspect Napari simultaneously
        self._open_dialogs.append(dlg)

    def _show_summary_plot_action(self):
        if not self.roi_summary_stats:
            show_warning("Run analysis first to view summary plot.")
            return
        dlg = SummaryPlotDialog(self.main_widget, self.roi_summary_stats)
        dlg.show()  # Non-modal
        self._open_dialogs.append(dlg)

    def _export_results_action(self):
        if self.results_table.rowCount() == 0 or self.analysis_timestamp is None:
            show_warning("No events to export. Use 'Export ROI Summary CSV' for 0-event ROIs.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self.main_widget, "Export Event Results CSV", "transiscope_events.csv", "CSV Files (*.csv)"
        )
        if not path:
            return
        headers = [
            self.results_table.horizontalHeaderItem(c).text()
            for c in range(self.results_table.columnCount())
        ]
        rows = [
            [self.results_table.item(r, c).text() for c in range(self.results_table.columnCount())]
            for r in range(self.results_table.rowCount())
        ]
        meta_lines = [
            f"File: {self.metadata.get('file_path', '')} | FPS: {self.fps:.3f} | "
            f"PixelSize_um: {self.pixel_size_um:.4f} | Signal: {self._get_signal_key()[0]}"
        ]
        if io_operations.export_results_to_csv(
            path, headers, rows, self.analysis_timestamp.strftime("%Y-%m-%d %H:%M:%S"), meta_lines
        ):
            show_info(f"Exported events CSV to {path}")

    def _export_roi_summary_action(self):
        if not self.roi_summary_rows or self.analysis_timestamp is None:
            show_warning("No ROI summary available. Run analysis first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self.main_widget, "Export ROI Summary CSV", "transiscope_roi_summary.csv", "CSV Files (*.csv)"
        )
        if path and io_operations.export_roi_summary_to_csv(
            path, self.roi_summary_rows, self.analysis_timestamp.strftime("%Y-%m-%d %H:%M:%S")
        ):
            show_info(f"Exported ROI summary CSV (including 0-event ROIs) to {path}")

    def _export_traces_action(self):
        if not self.traces_by_roi:
            show_warning("No traces available. Run analysis first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self.main_widget, "Export Fluorescence Traces CSV", "transiscope_traces.csv", "CSV Files (*.csv)"
        )
        if not path:
            return
        first_roi = next(iter(self.traces_by_roi.values()))
        t0, _ = self._get_frame_slice()
        ts = self.analysis_timestamp.strftime("%Y-%m-%d %H:%M:%S") if self.analysis_timestamp else None
        if io_operations.export_traces_to_csv(
            path, first_roi["time_s"], self.traces_by_roi, analysis_timestamp=ts, start_frame_offset=t0
        ):
            show_info(f"Exported fluorescence traces CSV to {path}")

    def _export_metadata_action(self):
        if not self.last_run_metadata:
            show_warning("No analysis metadata available yet.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self.main_widget, "Export Run Metadata JSON", "transiscope_metadata.json", "JSON Files (*.json)"
        )
        if path and io_operations.export_run_metadata_json(path, self.last_run_metadata):
            show_info(f"Exported run metadata JSON to {path}")


def create_transiscope_widget(viewer: napari.Viewer) -> QWidget:
    """npe2 plugin entry point returning the TransiScope QWidget for Napari."""
    utilities.setup_logging(level=logging.INFO)
    gui = TransiScopeGUI(viewer, add_dock=False)
    # Keep reference alive on the QWidget so Python GC does not collect the controller
    gui.main_widget._transiscope_gui = gui
    return gui.main_widget


def main():
    """Standalone CLI entry point (`transiscope`) launching Napari with TransiScope docked."""
    utilities.setup_logging(level=logging.INFO)
    try:
        viewer = napari.Viewer()
        gui = TransiScopeGUI(viewer, add_dock=True)
        viewer.window._transiscope_gui = gui
        napari.run()
    except Exception as e:
        logger.critical(f"Critical error launching TransiScope: {e}", exc_info=True)


if __name__ == "__main__":
    main()
