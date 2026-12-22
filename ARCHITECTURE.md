# TransiScope v2.0 — Architecture

This document provides an overview of the modular two-stage architecture of TransiScope v2.0 (`npe2` Napari plugin + standalone CLI).

## Core Layers

1. **User Interface & Napari Plugin Layer (`napari.yaml`, `gui_manager.py`)**: Dockable Qt control widget inside Napari, interactive `TraceViewerDialog` ($F(t)$, $F_0(t)$, $\Delta F/F_0(t)$, DoG), `SummaryPlotDialog` (Garwood 95% Poisson CI & multi-ROI SEM), bidirectional Napari `Shapes` and `Tracks` layer synchronization, and `@thread_worker` background execution.
2. **Spatial 2D+T & Media Layer (`io_operations.py`, `registration.py`, `tracking.py`, `roi_handler.py`)**: Single-pass greyscale video streaming (`.avi`, `.mov`, `.mp4`, `.mkv`, `.m4v`), lazy memory-mapped TIFF stacks, subpixel phase cross-correlation drift stabilization, 2D DoG active-ROI detection, Hungarian frame-by-frame spot/ROI tracking, and vectorized ROI + local concentric annulus background trace extraction.
3. **Temporal 1D Event & Validation Layer (`analysis_processor.py`, `utilities.py`, `simulation.py`, `validation.py`)**: Rolling-percentile $F_0(t)$ and $\Delta F/F_0(t)$ detrending, dual noise-calibrated Auto-Set (Global Consensus vs. Per-ROI Adaptive), `mode='nearest'` 1D DoG, null-guarded Otsu/MAD-Z thresholding, `ruptures` PELT Scission step detection, strength-preserving temporal NMS, IEI burst statistics, synthetic trace/movie simulation, and Hungarian ground-truth benchmarking.

## Architecture & Data-Flow Diagram

```mermaid
graph TD
    subgraph UI["User Interface & Napari Plugin Layer"]
        NapariCore["Napari Viewer + npe2 Manifest (napari.yaml)"]
        GUI["TransiScopeGUI Dock Widget (gui_manager.py)"]
        ShapesTracks["Napari Shapes & Tracks Layers"]
        Dialogs["TraceViewerDialog & SummaryPlotDialog"]
    end

    subgraph Spatial["Stage 1: 2D+T Spatial Image Layer"]
        IO["Media I/O & Exports (io_operations.py)"]
        Reg["Subpixel Drift Stabilization (registration.py)"]
        Track["2D DoG Auto-ROIs & Hungarian Tracking (tracking.py)"]
        ROIMgr["Vectorized ROI + Local Annulus BG + dF/F0 (roi_handler.py)"]
    end

    subgraph Temporal["Stage 2: 1D Temporal Inference & Validation Layer"]
        Proc["DoG / Otsu-MAD / PELT Scission / NMS (analysis_processor.py)"]
        Utils["Garwood Poisson CI, Group SEM & Logging (utilities.py)"]
        Val["Synthetic 1D & 2D+T Ground-Truth Suite (simulation.py, validation.py)"]
    end

    NapariCore --> GUI
    GUI <--> ShapesTracks
    GUI --> Dialogs
    GUI --> IO
    IO --> Reg
    Reg --> Track
    Track --> ROIMgr
    ShapesTracks <--> ROIMgr
    ROIMgr --> Proc
    Proc --> Utils
    Proc --> Dialogs
    Val --> Reg
    Val --> Track
    Val --> Proc
```
