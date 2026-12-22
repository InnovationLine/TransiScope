# TransiScope

[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![PyPI](https://img.shields.io/pypi/v/TransiScope.svg)](https://pypi.org/project/TransiScope/2.0.0/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25531446.svg)](https://doi.org/10.5281/zenodo.25531446)

**An Interactive Napari Plugin and Desktop Platform for Drift-Corrected Transient Fluorescence Analysis**

![TransiScope v2.0.0 Interface](https://raw.githubusercontent.com/InnovationLine/TransiScope/main/image/README/transiscope_v2_gui.png)

***A screenshot of the main TransiScope v2.0.0 interface.***

---

## Overview

TransiScope is an open-source desktop application and native [Napari](https://napari.org/) (`npe2`) plugin for quantifying transient fluorescence events in 2D time-lapse microscopy (widefield, TIRF, and confocal). It streamlines the complete analysis workflow—from memory-efficient video/TIFF loading, subpixel drift stabilization, and manual or automated ROI tracking to rolling-baseline ΔF/F₀(t) trace inspection, noise-calibrated multi-detector event inference, and statistical CSV/JSON export—without requiring custom scripts.

## Statement of Need

Quantifying discrete cellular fluorescence transients—such as neuronal Ca²⁺ influx, synaptic vesicle fusion, secretory granule exocytosis, or sustained step/plateau intensity shifts—requires accurate measurement in both space and time. In routine live-cell imaging, three recurring bottlenecks hinder reproducible quantification:

- **Specimen drift and organelle motion**: Measuring fluorescence inside static masks on drifting or moving samples distorts baselines and misses genuine biological events.
- **Photobleaching and subjective parameter tuning**: Manual threshold and smoothing selection across noisy, drifting baselines introduces observer bias and limits cross-experiment reproducibility.
- **Disconnected workflows**: Separating spatial ROI tracking, ΔF/F₀(t) trace inspection, and statistical event-rate reporting across ad hoc scripts creates barriers for experimental biologists.

**TransiScope addresses these needs directly by providing:**

1. **Integrated spatial motion handling**: Subpixel phase cross-correlation drift stabilization, manual or automated 2D-DoG ROI placement, frame-by-frame spot/ROI tracking, and concentric local-annulus background subtraction before temporal analysis begins.
2. **Noise-calibrated, dual-mode parameter estimation**: Automatically proposes detection parameters using either **Global Consensus** (one uniform parameter set pooled across active ROIs) or **Per-ROI Adaptive** scaling, guarded against false positives on quiescent background controls.
3. **Interactive visual verification**: A built-in Trace Viewer displays raw F(t), local background, rolling F₀(t), ΔF/F₀(t), and 1D DoG signals alongside multi-ROI waterfall plots so every detected event can be visually verified.
4. **Standardized, validated quantification**: Reports time- and area-normalized rates (events·s⁻¹·µm⁻²) with exact 95% Garwood Poisson confidence intervals and multi-ROI group SEM, backed by reproducible synthetic 1D and 2D+T ground-truth benchmarks ([`benchmarks/run_validation_benchmarks.py`](./benchmarks/run_validation_benchmarks.py)) and complete run-metadata logging.

## Key Features

- **Memory-Efficient Media Import & Calibration:** Load `.avi`, `.mov`, `.mp4`, `.mkv`, `.m4v` videos (single-pass greyscale streaming with automatic FFmpeg fallback) and multi-page / OME `.tif`/`.tiff` stacks (lazy memory-mapped for large files), with user-editable FPS, pixel size (µm/pixel), and frame-range selection.
- **Drift Stabilization, Auto-ROIs & Tracking:** Subpixel phase cross-correlation video stabilization (`mode='nearest'`), bidirectional Napari `Shapes` add/move/delete sync, automated 2D DoG active-ROI discovery with optional negative-control background placement, and Hungarian frame-by-frame spot/ROI tracking with local concentric-annulus background subtraction.
- **Multi-Detector 1D Temporal Event Engine:**
  - **1D Difference of Gaussians (DoG, `mode='nearest'`):** Detects transient intensity peaks with FWHM duration bounds and dual **Global Consensus** or **Per-ROI Adaptive** noise-calibrated parameter estimation.
  - **Detrended Threshold Detection:** Supports null-guarded Otsu, robust MAD-Z, and manual thresholds with configurable minimum and maximum duration bounds.
  - **Scission Step/Plateau Detection (`ruptures` PELT):** Penalized piecewise-constant change-point detection (β = c·σ̂²·ln T) for step and plateau transitions, consolidated via strength-preserving temporal non-maximum suppression (`min_sep`).
- **Interactive Trace Viewer & Complete Exports:** Inspect single-ROI diagnostic and multi-ROI waterfall traces (`F(t)`, `F₀(t)`, `ΔF/F₀(t)`, DoG) and export Event CSV, ROI Summary CSV (including 0-event negative controls, Garwood 95% Poisson CIs, and Inter-Event Interval burst metrics), Time-Traces CSV, annotated ROI PNG maps, and Run Metadata JSON.

## Installation

### Option 1: Standalone Installers (Recommended for most users)

Download the pre-built installer for your operating system — **no Python installation required**:

| Platform | Download | Size | Status |
|----------|----------|------|--------|
| Windows | [TransiScope-Windows.zip](https://github.com/InnovationLine/TransiScope/releases/download/v2.0.0/TransiScope-Windows.zip) | ~294 MB | **Tested** |
| macOS | [TransiScope-macOS.zip](https://github.com/InnovationLine/TransiScope/releases/download/v2.0.0/TransiScope-macOS.zip) | ~265 MB | Experimental |

**Windows:**
1. Download and extract `TransiScope-Windows.zip`
2. Open the extracted `TransiScope` folder
3. Double-click `TransiScope.exe` to launch

**macOS (experimental):**
1. Download and extract `TransiScope-macOS.zip`
2. Open the extracted `TransiScope` folder
3. Double-click `TransiScope` to launch
4. If you see a security warning, go to **System Settings → Privacy & Security** and click **"Open Anyway"**

> **Note:** The macOS standalone installer has not been fully tested on all hardware. If you encounter issues on macOS, please use the `pip` installation method below or [open an issue](https://github.com/InnovationLine/TransiScope/issues).

### Option 2: Install via pip from PyPI (For Python & Napari users)

TransiScope v2.0.0 is available on PyPI: [https://pypi.org/project/TransiScope/2.0.0/](https://pypi.org/project/TransiScope/2.0.0/).

```bash
# 1. Create and activate a virtual environment (Python >= 3.9)
python -m venv venv
source venv/bin/activate  # On Windows (Command Prompt / PowerShell): venv\Scripts\activate

# 2. Install TransiScope from PyPI
pip install TransiScope
```

To install the latest development version directly from GitHub:

```bash
pip install git+https://github.com/InnovationLine/TransiScope.git
```

## Quick Start

1. **Launch TransiScope:**
   - **Standalone**: Double-click `TransiScope.exe` (Windows) or `TransiScope` (macOS).
   - **Command line (pip install)**: With your virtual environment activated, run:
     ```bash
     transiscope
     ```
   - **Inside Napari (`npe2` plugin)**: Launch `napari` and open **Plugins → TransiScope**.
2. **Load & Calibrate Data:**
   In **1. File Operations & Calibration**, click **"Load Video / Stack (.avi, .mov, .mp4, .tif)"**, then verify or edit **Frame Rate (FPS)**, **Pixel Size (µm/pixel)**, and **Frame Range**.
3. **Stabilize Drift & Define/Track ROIs:**
   - For drifting samples, click **"Stabilize Drift"** in **2. Drift Stabilization, Auto-ROIs & Tracking**.
   - Click **"Auto-Detect Active ROIs"** to find active hotspots (with an optional negative-control background ROI), or draw manual ROIs (Rectangle, Ellipse, Polygon, Freehand Path) in **3. ROI Drawing & Trace Preprocessing**.
   - For moving vesicles or cells, click **"Track Drawn ROIs"** or **"Auto-Track Spots"**.
4. **Set Parameters & Run Analysis:**
   In **4. Event Detection Parameters**, choose **Global Consensus** or **Per-ROI Adaptive** mode, click **"Auto-set DoG Params from Selected ROIs"** (or enable Detrended Threshold / Scission PELT), and click **"Run Full Analysis"**.
5. **Inspect Traces & Export Results:**
   Click **"Show Intensity Traces"** or **"Show Summary Plot"** to visually inspect ΔF/F₀(t) waveforms and Garwood 95% Poisson rate CIs, then export via **"Export Events CSV"**, **"Export ROI Summary CSV"**, **"Export Traces CSV"**, or **"Export Metadata JSON"**.

For a detailed step-by-step reference, see the [User Guide](./UserGuide.md).

## System Requirements

- **Python >= 3.9** (for `pip` / source installations; not required for standalone installers)
- Core dependencies (automatically installed from `pyproject.toml`):
  - `numpy`, `scipy`, `scikit-image`, `matplotlib`, `dask`
  - `opencv-python-headless`, `imageio-ffmpeg`, `tifffile`
  - `napari[all]`, `npe2`
  - `shapely`, `ruptures`

## Tutorial: An Interactive Guide

For a hands-on Jupyter Notebook walking through an end-to-end analysis workflow:

<a href="./examples/comprehensive_analysis_guide.ipynb" target="_blank" rel="noopener noreferrer">
    <img src="https://img.shields.io/badge/Launch-Interactive%20Tutorial-blue?style=for-the-badge&logo=jupyter" alt="Launch Interactive Tutorial" />
</a>

## For Developers

We welcome contributions! To set up a local development and test environment:

```bash
# Clone the repository
git clone https://github.com/InnovationLine/TransiScope.git
cd TransiScope

# Create and activate a virtual environment (Python >= 3.9)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install in editable mode with test dependencies
pip install -e ".[dev]"

# Run the automated test suite
pytest
```

To launch the GUI directly from source:

```bash
python -m TransiScope.gui_manager
```

To run the synthetic ground-truth validation benchmarks:

```bash
python benchmarks/run_validation_benchmarks.py
```

For more details on the project structure and architecture, see the [Architecture Guide](./ARCHITECTURE.md).

## License

This project is licensed under the MIT License. See the [LICENSE](./LICENSE) file for details.

## Citation

*TransiScope* is academic software. If you use it in your research, please cite it as follows:

> Dasgupta, Rinki, & Das, Kaushik. (2026). *TransiScope* (Version 2.0.0) \[Software\]. Zenodo. https://doi.org/10.5281/zenodo.25531446
