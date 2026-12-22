# TransiScope v2.0.0 — User Guide

This guide walks through the complete graphical workflow for **TransiScope v2.0.0** — from loading time-lapse fluorescence microscopy recordings and correcting stage/organelle motion to extracting ΔF/F₀(t) traces, detecting discrete transient events, verifying waveforms visually, and exporting publication-ready quantitative tables and figures.

For an interactive walkthrough with live Python API examples and benchmark plots, see the [Interactive Analysis Guide (`examples/comprehensive_analysis_guide.ipynb`)](./examples/comprehensive_analysis_guide.ipynb).

---

## Step 1: Launch TransiScope

Choose whichever launch method matches your installation:

- **Standalone Installer (Windows / macOS):** Double-click `TransiScope.exe` (Windows) or `TransiScope` (macOS) inside the extracted release folder.
- **Command Line (`pip install TransiScope`):** Activate your Python (`>= 3.9`) virtual environment and run:
  ```bash
  transiscope
  ```
- **Inside Napari (`npe2` plugin):** Launch `napari` and open **Plugins → TransiScope**.

The main Napari viewer will open with the **TransiScope Controls** panel docked on the right.

---

## Step 2: Load Media & Set Physical Calibration (`1. File Operations & Calibration`)

![Section 1: File Operations & Calibration](./examples/images/01_file_calibration.png)

1. Click **"Load Video / Stack (.avi, .mov, .mp4, .tif)"** and select your time-lapse recording:
   - **Video files** (`.avi`, `.mov`, `.mp4`, `.mkv`, `.m4v`) are streamed in a single pass directly into a greyscale `(T, H, W)` array (with automatic FFmpeg fallback via `imageio-ffmpeg`), minimizing RAM usage.
   - **Multi-page / OME-TIFF stacks** (`.tif`, `.tiff`) larger than 256 MB are opened lazily via `tifffile.memmap`.
2. **Verify or edit physical calibration:**
   - **Frame Rate (FPS):** Auto-populated from file/ImageJ metadata and always editable in the GUI if container metadata is missing or overridden.
   - **Pixel Size (µm/pixel):** Enter your microscope calibration (e.g., `0.160 µm/px`). This sets the physical ROI area A = N_px · p² required for normalized rates in **events·s⁻¹·µm⁻²**.
   - **Frame Range (`Start` / `End`):** Restrict analysis to a specific sub-interval (useful for excluding pre-stimulation baselines, focus jumps, or spliced clips).
3. **ROI Persistence & Figures:**
   - Use **"Export ROIs CSV"** / **"Import ROIs CSV"** to save or reload ROI coordinates across sessions.
   - Use **"Export Annotated ROI Image (PNG)"** to export a publication-ready projection overlaid with numbered ROIs and a calibrated scale bar.

---

## Step 3: Stabilize Drift, Auto-Detect ROIs & Track Moving Puncta (`2. Drift Stabilization, Auto-ROIs & Tracking`)

![Section 2: Drift Stabilization, Auto-ROIs & Tracking](./examples/images/02_drift_auto_roi_tracking.png)

### Whole-Video Subpixel Drift Stabilization
If your specimen exhibits lateral stage drift during acquisition:
1. Choose a reference strategy:
   - `median_initial` *(recommended)*: registers all frames against the temporal median of the initial frames.
   - `frame`: registers against a single chosen reference frame.
   - `sequential`: chains frame-to-frame shifts across gradual long-term drift.
2. Click **"Stabilize Drift"**. TransiScope computes subpixel shifts via upsampled Fourier phase cross-correlation and warps frames with `mode='nearest'` border replication (preserving bit depth without wrap-around artifacts).
3. Click **"Shifts CSV"** to export the estimated `(Δy, Δx)` trajectory, or **"Revert Raw"** at any time to restore the unstabilized stack.

### Automated Active-ROI Detection
1. Select an automated detection projection:
   - `activity_map` *(recommended)*: computes `P99(t) − median(t)` to highlight pixels that flash transiently while suppressing static background fluorescence.
   - `max_projection`: uses the temporal maximum intensity projection.
   - `reference_slice`: detects puncta on a single frame.
2. Check **"Auto-place negative-control background ROI"** to automatically place a quiescent background control ROI maximally distant from active hotspots.
3. Click **"Auto-Detect Active ROIs"**. Numbered circular ROIs appear directly on the Napari viewer.

### Frame-by-Frame Spot & ROI Tracking
When vesicles, synaptic boutons, or cells move independently after global drift correction:
- **"Track Drawn ROIs"**: Propagates existing manual or auto-detected ROIs forward and backward across time by locking onto the nearest local 2D-DoG peak within the configured search radius. When a transiently flashing punctum dims between events, the ROI holds its last confident position rather than drifting onto background noise.
- **"Auto-Track Spots"**: Detects 2D-DoG puncta per frame and links trajectories via minimum-cost Hungarian assignment with gap closing, rendering a Napari `Tracks` overlay.

---

## Step 4: Manual ROI Editing & Trace Preprocessing (`3. ROI Drawing & Trace Preprocessing`)

![Section 3: ROI Drawing & Trace Preprocessing](./examples/images/03_roi_drawing_preprocessing.png)

### Drawing and Managing ROIs
1. Select a shape mode from the dropdown: **Rectangle**, **Ellipse**, **Polygon**, or **Path (Freehand)**.
2. Click **"Activate ROI Drawing"** and draw directly over cells or puncta on the Napari canvas. Each ROI receives a persistent sequential ID (`1, 2, 3, ...`) synchronized bidirectionally with Napari's `Shapes` layer (moving, resizing, adding, or deleting shapes keeps surviving IDs intact).
3. Click **"Delete Selected"** to remove the highlighted ROI or **"Clear All ROIs"** to reset all ROIs.

![Loaded Napari Window with Stabilized Stack, Active/BG ROIs, and Tracking Trail](./examples/images/04_gui_loaded_rois_tracked.png)

### Background Subtraction & Trace Normalization
- **Local Annulus Background Subtraction:** When checked, TransiScope constructs a concentric peri-ROI ring around each ROI (excluding all other ROIs) and subtracts the ring's spatial median intensity frame-by-frame to remove uneven local illumination and bleed-through.
- **Signal Mode:** Choose the 1D temporal signal passed to the event detectors:
  - `dF/F0` *(recommended)*: Computes rolling-percentile baseline F₀(t) (default 20th percentile, `mode='nearest'`) and outputs `(F_corr(t) − F₀(t)) / max(|F₀(t)|, ε)`, compensating for exponential photobleaching.
  - `dF (Baseline-Subtracted)`: Outputs `F_corr(t) − F₀(t)` without division.
  - `Raw / BG-Corrected`: Uses `F_corr(t)` directly without baseline detrending.

---

## Step 5: Configure Event Detection Parameters (`4. Event Detection Parameters`)

![Section 4: Event Detection Parameters](./examples/images/05_event_detection_params.png)

### Noise-Calibrated Auto-Set Parameter Estimation
Select how automated parameter initialization operates before clicking **"Auto-set DoG Params from Selected ROIs"**:
- **Global Consensus** *(recommended for uniform cross-ROI comparison)*: Evaluates every ROI independently, automatically discards pure-noise/background ROIs that fail the universal Gaussian extreme-value noise guard (`median + max(k_seed, √(2 ln T) + 0.5) · σ̂`), and pools the median `(σ₁, σ₂, min_prominence)` across active ROIs.
- **Per-ROI Adaptive**: Fits noise-calibrated `(σ₁, σ₂, min_prominence)` individually for each active ROI when kinetics or SNR vary widely across cells.

### Three Complementary 1D Event Detectors
Enable one or more detectors depending on your event waveform:

1. **1D Difference of Gaussians (`Enable 1D DoG Detection (mode='nearest')`)** — *Best for transient flashes and Ca²⁺ spikes*
   - Computes `D(t) = G_σ1(x; mode='nearest') − G_σ2(x; mode='nearest')`. Using nearest-edge padding eliminates artificial boundary spikes when bright events occur near `t = 0` or `t = T − 1`.
   - Tune **DoG Sigma 1** (narrow smoothing kernel), **DoG Sigma 2** (broad background kernel, typically `1.6 × σ₁`), and **DoG Min Prominence** (calibrated in DoG noise units).
   - Reports peak timestamp, FWHM start/end bounds, duration, integrated AUC, and event SNR.

2. **Detrended Threshold Detection (`Enable Threshold Detection`)** — *Best for amplitude-gated supra-threshold excursions*
   - Choose **`Otsu (Noise-Guarded)`** (automatic Otsu cutoff guarded by the universal extreme-value SNR floor so pure-noise background ROIs yield 0 false positives), **`MAD Z-Score`** (`median + z · σ̂`), or **`Manual`** cutoff.
   - Configure **Min Duration** and optional **Max Duration** bounds to reject single-frame hot-pixel artifacts or sustained baseline shifts.

3. **Scission Step/Plateau Detection (`Enable Scission Step Detection (PELT)`)** — *Best for step-like rises and sustained plateaus*
   - Uses Pruned Exact Linear Time (`ruptures` PELT) with cost model `l2` (mean shifts) or `rbf` (non-parametric shifts).
   - Check **"Auto BIC Penalty (factor × σ² ln T)"** for noise-calibrated regularization (default factor `3.0`, robust across `2.0–5.0`), or uncheck to enter a manual penalty value.

### Temporal Non-Maximum Suppression (NMS)
- Set **Min Event Separation (`min_sep`, in seconds)** to consolidate overlapping detections across detectors or closely spaced sub-peaks within a refractory window.
- Choose NMS policy:
  - `strongest` *(default)*: Retains the highest-SNR event within any conflicting window.
  - `earliest`: Retains the chronologically earliest event.

> **Stale-Parameter Guard:** If you modify any preprocessing or detection parameter after running an analysis, a warning banner reminds you to re-run before exporting so saved tables always match displayed settings.

---

## Step 6: Run Analysis & Visually Inspect Waveforms

1. Click the green **"Run Full Analysis"** button. All heavy computation runs on a background worker thread with live status updates in the **Log** pane.
2. **Navigate from the Results Table:** The **Analysis Results** table lists every detected event (ROI ID, detector type, start/peak/end times, duration, normalized rate, amplitude/SNR). **Click any row** to jump the Napari viewer directly to that event's peak frame.
3. **Interactive Trace Viewer (`Show Intensity Traces`):**
   - **Single ROI (Diagnostic):** Inspect raw F(t), local background, rolling F₀(t), ΔF/F₀(t), optional **1D DoG Panel**, detection threshold, and shaded event spans for any ROI.
   - **All ROIs (Waterfall):** Compare normalized ΔF/F₀(t) waveforms stacked across all active and background ROIs simultaneously to assess synchrony and confirm 0 false positives in negative controls.
   - Click **"Save High-DPI Figure..."** to export publication-quality PNG/PDF/SVG plots.

![Interactive Trace Viewer — Single-ROI Diagnostic](./examples/images/06_trace_viewer_diagnostic.png)

![Interactive Trace Viewer — Multi-ROI Waterfall](./examples/images/07_trace_viewer_waterfall.png)

4. **Summary Plot (`Show Summary Plot`):**
   - Displays per-ROI normalized event rates (`events·s⁻¹·µm⁻²`) alongside event counts `n`, distinguishing **Exact 95% Poisson CI (Garwood)** (which provides a rigorous non-zero upper confidence bound even when `n = 0`) or **Single-ROI Poisson SE (`√N / TA`)** from **Active Group Mean ± SEM** across active ROIs.

![Summary Plot with Exact 95% Garwood Poisson CIs](./examples/images/08_summary_plot_poisson_ci.png)

---

## Step 7: Export Reproducible Results & Provenance

TransiScope provides four dedicated export buttons for downstream statistics and full auditability:

| Button | Output File | Contents |
|---|---|---|
| **Export Events CSV** | `*_events.csv` | Event-level table (ROI ID, detector, start/peak/end times, duration, AUC, SNR, normalized rate) with timestamp and parameter provenance header. |
| **Export ROI Summary CSV** | `*_roi_summary.csv` | One row per ROI (**guaranteed to include 0-event negative-control ROIs**): `roi_id`, `is_background`, `is_tracked`, `area_pixels`, `area_sq_um`, `duration_s`, `raw_event_count`, `filtered_event_count`, `norm_rate_events_per_s_um2`, `poisson_se`, `poisson_ci95_lower`, `poisson_ci95_upper`, `mean_iei_s`, `median_iei_s`, `cv_iei`, `noise_sigma`, `parameters_used`. |
| **Export Traces CSV** | `*_traces.csv` | Full time-indexed raw F(t), local background, rolling F₀(t), and ΔF/F₀(t) traces for every ROI. |
| **Export Metadata JSON** | `*_metadata.json` | Complete machine-readable snapshot of TransiScope version, file calibration, drift registration settings, ROI geometry, detector parameters, and timestamp. |

---

## Practical Tips & Troubleshooting

- **Always include a background ROI:** Either enable **"Auto-place negative-control background ROI"** or draw a manual ROI over a cell-free patch. Confirming `0` detected events in the background control validates that your noise calibration and thresholds are free of false positives.
- **Photobleaching & spliced clips:** Use `dF/F0` mode with local annulus subtraction for decaying baselines, and use the **Frame Range** controls in Section 1 to analyze individual contiguous segments when a movie contains abrupt scene cuts.
- **Choosing `min_sep` for bursty recordings:** Set `min_sep` shorter than your intra-burst inter-event interval (IEI) to count individual spikes within a burst, or longer than the intra-burst IEI to consolidate burst trains into single burst episodes (`strongest` NMS preserves the highest-SNR peak).
- **Inspect the Log panel:** Real-time messages report video dimensions, FPS metadata, drift excursion magnitudes (`|Δr|_max`), Auto-Set consensus pool counts, and any warnings.
- **Programmatic batch analysis:** For running headless across folders of movies using identical settings, see the Python API batch-processing section of [`examples/comprehensive_analysis_guide.ipynb`](./examples/comprehensive_analysis_guide.ipynb).
