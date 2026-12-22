---
title: 'TransiScope: An Interactive Napari Plugin for Drift-Stabilized, ROI-Tracked Detection and Analysis of Transient Fluorescence Events in Time-Lapse Microscopy'
tags:
  - Python
  - microscopy
  - image analysis
  - event detection
  - calcium imaging
  - vesicle exocytosis
  - fluorescence microscopy
  - napari
authors:
  - name: Rinki Dasgupta
    orcid: 0009-0008-5478-840X
    affiliation: "1, 2"
  - name: Kaushik Das
    corresponding: true
    orcid: 0009-0009-8828-2631
    affiliation: 3
affiliations:
 - name: Department of Psychiatry and Neuroscience, Dell Medical Center, University of Texas at Austin, Austin, TX, 78701, USA
   index: 1
 - name: Department of Biology, Texas Woman's University, Denton, TX, 76204, USA
   index: 2
 - name: Department of Computer Applications, National Institute of Technology Jharkhand, Jamshedpur, 831014, India
   index: 3
date: 20 December 2026
bibliography: paper.bib
---

# Summary

Quantifying discrete transient cellular events—such as secretory granule exocytosis, synaptic vesicle fusion, and intracellular $\text{Ca}^{2+}$ elevations—from time-lapse fluorescence microscopy requires separating genuine temporal signal transients from stage drift, organelle motion, photobleaching, and background shot noise [@Pelet2012; @Hummer2017; @Hummer2020]. `TransiScope` (v2.0) is an open-source Python application and `npe2` Napari plugin [@Chiu2022] that unifies two-dimensional spatial preprocessing and one-dimensional temporal event inference within a single interactive workflow. At the spatial image level, `TransiScope` provides subpixel whole-video drift stabilization [@GuizarSicairos2008], automated 2D Difference-of-Gaussians (DoG) active-region discovery, bidirectional manual/automated region-of-interest (ROI) editing, Hungarian frame-by-frame spot/ROI tracking, and concentric local-annulus background subtraction. At the temporal trace level, `TransiScope` computes rolling-percentile baselines $F_0(t)$ and $\Delta F/F_0(t)$ trajectories, offers dual noise-calibrated parameter estimation (**Global Consensus** pooled across active ROIs vs. **Per-ROI Adaptive** MAD-SNR scaling), and executes three complementary detectors: 1D temporal DoG (`mode='nearest'`), null-guarded Otsu [@Otsu1979] or MAD-Z thresholding, and Pruned Exact Linear Time (PELT) step/plateau ("scission") change-point detection [@Killick2012; @Truong2020]. All time-dependent intensity traces ($F(t)$, $F_0(t)$, $\Delta F/F_0(t)$, DoG) are interactively inspectable and exportable alongside event kinetics, inter-event interval (IEI) burst metrics, exact Garwood 95% Poisson confidence intervals, and JSON provenance metadata.

# Statement of Need and Intended Scope

Analyzing functional cellular signaling in fluorescence time-lapse recordings presents coupled spatial and temporal challenges [@Dittie1996; @Hummer2017]. Stationary ROIs become invalid whenever cells or vesicles drift across frames, while applying thresholds to raw, non-detrended intensity traces conflates slow baseline shifts with rapid biological transients. Conversely, assembling custom multi-tool pipelines across separate registration, tracking, and time-series scripting packages introduces manual parameter subjectivity and reproducibility barriers [@Held2013; @Dudda2025].

Existing open-source bioimage tools address distinct analytical regimes:

- **ImageJ/Fiji** [@Schindelin2012] and **TrackMate** [@Tinevez2017; @Ershov2022] provide comprehensive frame-by-frame particle detection and trajectory linking. However, TrackMate does not natively perform automated temporal transient-event segmentation, baseline $\Delta F/F_0(t)$ detrending, and area-normalized event-rate inference across user-defined or activity-mapped cellular regions without external post-processing scripts.
- **CellProfiler** [@Carpenter2006] is architected for high-throughput morphological cell segmentation across multi-well image sets rather than interactive temporal transient detection.
- **ThunderSTORM** [@Ovesny2014] targets sub-diffraction single-molecule localization microscopy (PALM/STORM) rather than functional fluorescence trace kinetics.

**Intended Scope vs. Out-of-Scope Applications:** `TransiScope` is designed for widefield, TIRF, and confocal time-lapse recordings containing discrete transient flashes or step-like plateau transitions in stationary, drifting, or trackable regions (e.g., vesicle fusion flashes, somatic/neuritic $\text{Ca}^{2+}$ transients, localized reporter bursts). Applications outside its intended scope include sub-diffraction single-molecule localization (use ThunderSTORM), dense 3D volumetric lineage segmentation, and sub-millisecond electrophysiological action-potential spike deconvolution where indicator decay times greatly exceed inter-spike intervals.

# Software Design and Two-Stage Methodology

`TransiScope` strictly separates spatial image operations from one-dimensional temporal signal analysis across modular Python components (`io_operations.py`, `registration.py`, `tracking.py`, `roi_handler.py`, `analysis_processor.py`, `simulation.py`, `validation.py`, and `gui_manager.py`):

1. **Memory-Efficient Media Import & Calibration (`io_operations.py`)**: Streams `.avi`, `.mov`, `.mp4`, `.mkv`, and `.m4v` recordings directly into single-pass greyscale `(T, H, W)` arrays and memory-maps large multi-page/OME-TIFF stacks via `tifffile`, avoiding duplicate RGB frame buffers. Acquisition frame rate (FPS), spatial pixel size ($\mu\text{m/pixel}$), and analysis frame range $[t_{\text{start}}, t_{\text{end}}]$ are user-editable in the GUI.
2. **Stage 1 — 2D+T Spatial Stabilization, Spot Detection, & Tracking (`registration.py`, `tracking.py`, `roi_handler.py`)**:
   - *Subpixel Drift Stabilization*: Estimates lateral translation $(\Delta y_t, \Delta x_t)$ via phase cross-correlation [@GuizarSicairos2008] (`scikit-image` [@VanDerWalt2014]) and warps frames with `scipy.ndimage.shift(..., mode='nearest')`.
   - *Manual & Automated ROIs*: Supports interactive rectangle, ellipse, polygon, and freehand ROIs with full Napari `Shapes` add/move/delete synchronization, as well as automated active-ROI detection on temporal contrast maps ($P_{99}(t) - \text{median}(t)$) via 2D spatial DoG (`mode='nearest'`) plus automatic quiescent background-control ROI placement.
   - *Frame-by-Frame Tracking & Local Background*: Tracks spots and user-drawn ROIs across frames via Hungarian minimum-cost assignment (`scipy.optimize.linear_sum_assignment` [@Virtanen2020]) and subtracts local background measured in a concentric dilated annulus around each ROI mask.
3. **Stage 2 — 1D Temporal Detrending, Dual Parameter Estimation, & Event Inference (`analysis_processor.py`)**:
   - *Baseline Detrending*: Computes rolling-percentile baseline $F_0(t)$ and relative fluorescence $\Delta F/F_0(t)$ (`mode='nearest'`).
   - *Dual Noise-Calibrated Auto-Set*: Estimates baseline noise via the first-difference median absolute deviation $\hat{\sigma} = 1.4826 \cdot \text{MAD}(\Delta x)/\sqrt{2}$ with a Donoho–Johnstone universal extreme-value guard ($\sqrt{2\ln T} + 0.5$) so pure-noise background ROIs yield zero false parameter triggers. Users select either **Global Consensus Mode** (pooling median FWHM-derived $\sigma_1 = \max(0.5, w_{1/2}/2.355)$, $\sigma_2 = 1.6\sigma_1$, and DoG prominence across active ROIs without averaging asynchronous traces) or **Per-ROI Adaptive Mode** (tailoring parameters to each ROI's local SNR).
   - *Multi-Detector Engine & Strength-Preserving NMS*: Combines 1D DoG peak detection (`mode='nearest'`, FWHM bounds via `peak_widths`), null-guarded Otsu [@Otsu1979] or MAD-Z thresholding with maximum-duration bounds, and PELT step/plateau detection (`ruptures` [@Truong2020]) minimizing $\sum \mathcal{C}(x_{t_{m-1}:t_m}) + c\hat{\sigma}^2 \ln(T) K$. Candidate events are consolidated via strength-preserving temporal non-maximum suppression (`min_sep` refractory dead-time) and summarized with normalized rates ($\text{events}\cdot\text{s}^{-1}\cdot\mu\text{m}^{-2}$), exact Garwood 95% Poisson confidence intervals, multi-ROI group Mean $\pm$ SEM, and IEI burst statistics.

# Quantitative Ground-Truth Validation

To establish objective accuracy beyond qualitative negative controls, `TransiScope` includes synthetic 1D trace and 2D+T drifting/moving-spot generators (`simulation.py`) paired with Hungarian temporal event-matching benchmarks (`validation.py`, `benchmarks/run_validation_benchmarks.py`). Across bi-exponential transients ($\text{SNR}=7$), `DoG (Auto-Set)` achieves $\text{Precision}=1.000$, $\text{Recall}=1.000$, $\text{F1}=1.000$, and sub-2-frame temporal MAE while maintaining $93\text{--}100\%$ zero-false-positive specificity on photobleaching pure-noise controls and matching oracle 2D $(\sigma_1, \text{prom}_{\min})$ grid optima. On simulated 2D+T movies combining lateral stage drift ($6\text{ px}$) and independent vesicle motion ($4\text{ px}$), subpixel stabilization plus ROI tracking improves event-detection F1 from $0.645$ (static ROIs on raw video) to $1.000$ (registration MAE $0.33\text{ px}$, tracking MAE $0.58\text{ px}$).

# Acknowledgements

We thank the authors of the publicly available fluorescence microscopy datasets used for biological validation [@Hummer2017; @Hummer2020] and acknowledge the open-source Python scientific community, including Napari [@Chiu2022], NumPy [@Harris2020], SciPy [@Virtanen2020], scikit-image [@VanDerWalt2014], Matplotlib [@Hunter2007], and `ruptures` [@Truong2020]. Development was conducted as an independent open-source initiative without dedicated external grant funding. The authors have declared that no conflicting interests exist.

# References
