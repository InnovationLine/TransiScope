# TransiScope

[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![PyPI](https://img.shields.io/pypi/v/transiscope.svg)](https://pypi.org/project/transiscope/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25531446.svg)](https://doi.org/10.5281/zenodo.25531446)

**An Interactive Open-Source Platform for Automated Detection and Analysis of Transient Events in Time-Lapse Microscopy**

![TransiScope v2.0.0 Interface](https://raw.githubusercontent.com/InnovationLine/TransiScope/main/image/README/transiscope_v2_gui.png)

***A screenshot of the main TransiScope v2.0.0 interface.***

---

## Overview

TransiScope is a user-friendly desktop application designed for biologists and researchers to analyze time-lapse microscopy data. It simplifies the entire workflow from data import to results export, enabling rapid, reproducible analysis of cellular events.

The tool provides an intuitive graphical user interface (GUI) built on the powerful [Napari](https://napari.org/) viewer, allowing users to perform end-to-end analysis of cellular events.

## Statement of Need

Quantifying transient cellular events—such as calcium transients, vesicle fusion, or fluorescence fluctuations—is fundamental to understanding biological processes. While powerful algorithms for event detection exist (Difference of Gaussians, Otsu thresholding, peak detection), applying them requires either:

- **Programming expertise**: Writing custom scripts in ImageJ/Fiji or Python
- **Manual parameter tuning**: Time-consuming trial-and-error that introduces subjective bias
- **Complex multi-step workflows**: Juggling multiple tools and file formats

Existing bioimage analysis platforms face specific limitations:

- **ImageJ/Fiji** with plugins like TrackMate excel at particle tracking but require complex, multi-step workflows for temporal event detection
- **CellProfiler** is optimized for high-throughput segmentation but not for analyzing rapid intensity-based temporal events within user-defined regions
- **Specialized tools** like ThunderSTORM focus on single-molecule localization, not functional temporal dynamics

**TransiScope bridges this gap** by providing:

1. **Interactive, data-driven parameter optimization**: Analyzes multiple regions of interest (ROIs) to automatically propose optimal detection parameters, eliminating subjective manual tuning
2. **Unified workflow**: Complete analysis from file import to results export within a single, intuitive GUI—no scripting required
3. **Automated normalization**: Event rates normalized by time and ROI area (events/sec/µm²) for direct cross-experiment comparison
4. **Complete transparency**: All parameters and analysis steps automatically logged for reproducibility

TransiScope makes sophisticated event detection accessible to biologists without computational backgrounds, while maintaining the rigor and reproducibility required for quantitative research.

## Key Features

- **Versatile, Memory-Efficient Data Import:** Load `.avi`, `.mov`, `.mp4`, `.mkv`, `.m4v` videos (single-pass greyscale) and multi-page / OME `.tif`/`.tiff` stacks (lazy memory-mapped for large recordings), with user-editable FPS, pixel size ($\mu\text{m/pixel}$), and frame-range selection.
- **Drift Stabilization & Frame-by-Frame ROI Tracking:** Subpixel phase cross-correlation video stabilization (`registration.py`), automated 2D DoG active-ROI discovery, bidirectional Napari `Shapes` add/edit/delete sync, and Hungarian frame-by-frame spot/ROI tracking (`tracking.py`) with local concentric annulus background subtraction.
- **Multi-Detector Temporal Event Engine (`mode='nearest'`):**
  - **1D Difference of Gaussians (DoG):** Detects transient intensity peaks with FWHM duration bounds and dual noise-calibrated **Global Consensus** or **Per-ROI Adaptive** parameter estimation.
  - **Detrended Threshold Detection:** Supports null-guarded Otsu, robust MAD-Z, and manual thresholds with configurable min/max duration bounds.
  - **Scission Step/Plateau Detection (`ruptures` PELT):** Penalized piecewise-constant change-point detection ($\beta = c\hat{\sigma}^2\ln T$) for step and plateau transitions.
- **Interactive Trace Viewer & Statistical Rigor:** Inspect $F(t)$, $F_0(t)$, $\Delta F/F_0(t)$, and DoG traces with shaded events, export Event CSV, ROI Summary CSV (including 0-event negative controls), Time-Traces CSV, annotated ROI maps, and exact Garwood 95% Poisson confidence intervals vs. multi-ROI group SEM.

## Installation

### Option 1: Standalone Installers (Recommended for most users)

Download the pre-built installer for your operating system — **no Python installation required**:

| Platform | Download | Size | Status |
|----------|----------|------|--------|
| Windows | [TransiScope-Windows.zip](https://github.com/InnovationLine/TransiScope/releases/download/v2.0.0/TransiScope-Windows.zip) | ~291 MB | **Tested** |
| macOS | [TransiScope-macOS.zip](https://github.com/InnovationLine/TransiScope/releases/download/v2.0.0/TransiScope-macOS.zip) | ~261 MB | Experimental |

**Windows:**
1. Download and extract `TransiScope-Windows.zip`
2. Open the extracted `TransiScope` folder
3. Double-click `TransiScope.exe` to launch

**macOS (experimental):**
1. Download and extract `TransiScope-macOS.zip`
2. Open the extracted `TransiScope` folder
3. Double-click `TransiScope` to launch
4. If you see a security warning, go to System Preferences → Privacy & Security and click "Open Anyway"

> **Note:** The macOS standalone installer has not been fully tested. If you encounter issues on macOS, please use the pip installation method below or [open an issue](https://github.com/InnovationLine/TransiScope/issues).

### Option 2: Install via pip (For Python users)

If you prefer using Python or want to integrate TransiScope into your workflow:

```bash
# First, create and activate a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows, use: venv\Scripts\activate

# Now, install the package from PyPI
pip install transiscope
```

For the latest development version, you can also install directly from GitHub:

```bash
pip install git+https://github.com/InnovationLine/TransiScope.git
```

## Quick Start

1. **Launch the application:**
   Open your terminal or command prompt (with the virtual environment activated) and run:

   ```bash
   transiscope
   ```
2. **Load Data:**
   Click the **"Load File"** button to open your microscopy data (`.avi` or `.tif`/`.tiff`).
3. **Draw an ROI:**Select your preferred **ROI drawing mode** (Rectangle, Ellipse, Polygon, or Freehand Path) from the dropdown menu in the "Preprocessing & ROI" section, then draw one or more regions around the cells you want to analyze. The interface now provides helpful tooltips for all controls.
4. **Run Analysis:**
   Adjust parameters in the GUI dock widget as needed (e.g., Gaussian sigma, thresholding method). Click the **"Run Analysis"** button to start processing.
5. **Explore Results:**
   View the generated plots for event traces and intensity profiles. Use the **"Save Data"** button to export your quantitative results to a CSV file.

For a detailed reference, see the full [User Guide](./UserGuide.md).

## System Requirements

- Python >= 3.8
- The core dependencies are listed in the `pyproject.toml` file and include:
  - `numpy`
  - `scipy`
  - `opencv-python-headless`
  - `tifffile`
  - `scikit-image`
  - `napari[all]`
  - `shapely`
  - `ruptures`

## How to Cite

If you use TransiScope in your research, please cite it using the metadata below.

## Tutorial: An Interactive Guide

For a hands-on tutorial that walks you through a complete analysis workflow—from loading data to exporting results—please see our comprehensive Jupyter Notebook. This is the best place to start to understand the full capabilities of TransiScope.

<a href="./examples/comprehensive_analysis_guide.ipynb" target="_blank" rel="noopener noreferrer">
    <img src="https://img.shields.io/badge/Launch-Interactive%20Tutorial-blue?style=for-the-badge&logo=jupyter" alt="Launch Interactive Tutorial" />
</a>

## For Developers

We welcome contributions! To set up a development environment:

### Setting up the Environment

```bash
# Clone the repository
git clone https://github.com/InnovationLine/TransiScope.git
cd TransiScope

# Create a virtual environment
python -m venv venv
source venv/bin/activate

# Install in editable mode with developer dependencies
pip install -e .
```

### Running the GUI from source

To launch the GUI directly from the source code, run:

```bash
python -m TransiScope.gui_manager
```

For more details on the project structure and architecture, please see our [Architecture Guide](./ARCHITECTURE.md).

## License

This project is licensed under the MIT License. See the [LICENSE](./LICENSE) file for details.
This license permits free use, modification, and distribution of the software, provided the original copyright and license notice are included in any copies.

## Citation

*TransiScope* is academic software. If you use it in your research, please cite it as follows:

> Dasgupta, Rinki, & Das, Kaushik. (2026). *TransiScope* (Version 2.0.0) \[Software\]. Zenodo. https://doi.org/10.5281/zenodo.25531446
