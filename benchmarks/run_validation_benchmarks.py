#!/usr/bin/env python3
"""
TransiScope v2.0 — Reproducible Ground-Truth Validation Benchmark Suite
=======================================================================

Evaluates synthetic 1D traces and simulated 2D+T microscopy movies with known ground truth:
1. Synthetic 1D SNR & Morphology Sweep (bi-exponential transients & step events):
   TP, FP, FN, Precision, Recall, F1, Temporal Localization MAE, Count Bias.
2. Negative-Control (0-event pure-noise + photobleaching) False-Positive Audit.
3. 2D (sigma1, prominence) Parameter Sensitivity Grid comparing Global Consensus
   Auto-Set and Per-ROI Adaptive Auto-Set against an exhaustive Oracle Grid.
4. 2D+T Drifting & Moving-Vesicle Microscopy Movie Benchmark comparing:
   - Static ROIs on Raw Drifting Stack
   - Static ROIs on Drift-Stabilized Stack
   - Frame-by-Frame Tracked ROIs on Drift-Stabilized Stack

Usage:
    python benchmarks/run_validation_benchmarks.py --out-dir benchmarks/results --trials 10
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Ensure repository root is importable when invoked as a script
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from TransiScope import validation


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _plot_snr_curves(rows: List[Dict[str, Any]], out_path: Path, title: str) -> None:
    methods = sorted({r["method"] for r in rows})
    snrs = sorted({r["snr"] for r in rows})

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)
    ax_f1, ax_mae = axes

    for method in methods:
        sub = {r["snr"]: r for r in rows if r["method"] == method}
        f1_vals = [sub[s]["f1_mean"] for s in snrs]
        f1_sds = [sub[s]["f1_sd"] for s in snrs]
        mae_vals = [sub[s]["temporal_mae_frames"] for s in snrs]
        ax_f1.errorbar(snrs, f1_vals, yerr=f1_sds, marker="o", capsize=3, linewidth=1.6, label=method)
        ax_mae.plot(snrs, mae_vals, marker="s", linewidth=1.6, label=method)

    ax_f1.set_title(f"{title}: F1-Score vs. SNR")
    ax_f1.set_xlabel("Peak Event SNR (A / σ)")
    ax_f1.set_ylabel("F1-Score (Mean ± SD)")
    ax_f1.set_ylim(-0.05, 1.08)
    ax_f1.grid(True, alpha=0.3)
    ax_f1.legend(fontsize=8, loc="lower right")

    ax_mae.set_title(f"{title}: Temporal Localization Error")
    ax_mae.set_xlabel("Peak Event SNR (A / σ)")
    ax_mae.set_ylabel("Temporal MAE (frames)")
    ax_mae.grid(True, alpha=0.3)
    ax_mae.legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_sensitivity_heatmap(sens: Dict[str, Any], out_path: Path) -> None:
    grid_rows = sens["grid_rows"]
    s1_vals = sorted({r["sigma1"] for r in grid_rows})
    p_vals = sorted({r["prom_mult"] for r in grid_rows})

    mat = np.zeros((len(p_vals), len(s1_vals)), dtype=np.float64)
    for r in grid_rows:
        i = p_vals.index(r["prom_mult"])
        j = s1_vals.index(r["sigma1"])
        mat[i, j] = r["f1"]

    fig, ax = plt.subplots(figsize=(6.8, 4.8), dpi=300)
    im = ax.imshow(mat, origin="lower", aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("F1-Score")

    ax.set_xticks(range(len(s1_vals)))
    ax.set_xticklabels([f"{v:.1f}" for v in s1_vals])
    ax.set_yticks(range(len(p_vals)))
    ax.set_yticklabels([f"{v:.1f}σ" for v in p_vals])
    ax.set_xlabel("DoG σ₁ (frames, with σ₂ = 3·σ₁)")
    ax.set_ylabel("Minimum Prominence (× baseline σ)")

    for i in range(len(p_vals)):
        for j in range(len(s1_vals)):
            val = mat[i, j]
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                color="black" if val > 0.65 else "white",
                fontsize=8,
                fontweight="bold",
            )

    gc = sens["global_consensus"]
    pa = sens["per_roi_adaptive"]
    ob = sens["oracle_best"]
    ax.set_title(
        f"2D Parameter Sensitivity Grid vs. Auto-Set\n"
        f"Oracle F1={ob['f1']:.3f} | Global Consensus F1={gc['f1']:.3f} | Per-ROI Adaptive F1={pa['f1']:.3f}",
        fontsize=9.5,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_motion_comparison(motion: Dict[str, Any], out_path: Path) -> None:
    labels = [
        "Static ROIs\n(Raw Drifting)",
        "Static ROIs\n(Drift-Stabilized)",
        "Tracked ROIs\n(Stabilized + Tracked)",
    ]
    keys = ["static_raw", "static_stabilized", "tracked_stabilized"]
    prec = [motion[k]["precision"] for k in keys]
    rec = [motion[k]["recall"] for k in keys]
    f1 = [motion[k]["f1"] for k in keys]

    x = np.arange(len(labels))
    w = 0.25

    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=300)
    b1 = ax.bar(x - w, prec, width=w, label="Precision", color="#4e79a7")
    b2 = ax.bar(x, rec, width=w, label="Recall", color="#f28e2b")
    b3 = ax.bar(x + w, f1, width=w, label="F1-Score", color="#59a14f")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title(
        f"2D+T Motion Validation (Stage Drift + Independent Spot Motion)\n"
        f"Registration MAE = {motion['registration_mae_px']:.3f} px | Tracking MAE = {motion['tracking_mae_px']:.3f} px",
        fontsize=9.5,
    )
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TransiScope v2.0 quantitative ground-truth validation benchmarks.")
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "benchmarks" / "results"))
    parser.add_argument("--trials", type=int, default=8, help="Monte Carlo trials per SNR level")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== 1/4: Running Bi-Exponential Transient SNR Sweep ===")
    snr_biexp = validation.run_snr_sweep(
        snrs=(2.5, 3.5, 5.0, 7.0, 10.0, 15.0),
        n_trials=args.trials,
        event_shape="biexponential",
    )
    _write_csv(out_dir / "snr_sweep_biexponential.csv", snr_biexp)
    _plot_snr_curves(snr_biexp, out_dir / "fig_snr_sweep_biexponential.png", "Bi-Exponential Transients")

    print("=== 2/4: Running Step/Plateau (Scission PELT) SNR Sweep ===")
    snr_step = validation.run_snr_sweep(
        snrs=(3.0, 5.0, 7.0, 10.0),
        n_trials=args.trials,
        event_shape="step",
    )
    _write_csv(out_dir / "snr_sweep_step.csv", snr_step)
    _plot_snr_curves(snr_step, out_dir / "fig_snr_sweep_step.png", "Step / Plateau Events")

    print("=== 3/4: Running 0-Event Negative-Control FPR Audit & 2D Sensitivity Grid ===")
    neg_rows = validation.run_negative_control_audit(n_trials=max(15, args.trials * 2))
    _write_csv(out_dir / "negative_control_fpr.csv", neg_rows)

    sens = validation.run_parameter_sensitivity_grid(snr=6.0)
    _write_csv(out_dir / "parameter_sensitivity_grid.csv", sens["grid_rows"])
    _plot_sensitivity_heatmap(sens, out_dir / "fig_parameter_sensitivity_heatmap.png")

    print("=== 4/4: Running 2D+T Drifting + Moving-Spot Motion Validation ===")
    motion = validation.run_motion_validation_benchmark(
        n_frames=140,
        stage_drift_px=(6.0, -5.0),
        independent_motion_px=4.0,
    )
    _plot_motion_comparison(motion, out_dir / "fig_motion_validation.png")

    summary = {
        "snr_biexp_at_snr7": [r for r in snr_biexp if r["snr"] == 7.0],
        "snr_step_at_snr7": [r for r in snr_step if r["snr"] == 7.0],
        "negative_control": neg_rows,
        "parameter_sensitivity_summary": {
            k: v for k, v in sens.items() if k != "grid_rows"
        },
        "motion_validation": motion,
    }
    with open(out_dir / "validation_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print("\n--- Summary @ SNR = 7.0 (Bi-Exponential Transients) ---")
    for r in summary["snr_biexp_at_snr7"]:
        print(
            f"  {r['method']:26s} | P={r['precision_mean']:.3f} R={r['recall_mean']:.3f} "
            f"F1={r['f1_mean']:.3f}±{r['f1_sd']:.3f} | MAE={r['temporal_mae_frames']:.2f} fr"
        )

    print("\n--- Summary @ SNR = 7.0 (Step / Plateau Events) ---")
    for r in summary["snr_step_at_snr7"]:
        print(
            f"  {r['method']:26s} | P={r['precision_mean']:.3f} R={r['recall_mean']:.3f} "
            f"F1={r['f1_mean']:.3f}±{r['f1_sd']:.3f} | MAE={r['temporal_mae_frames']:.2f} fr"
        )

    print("\n--- Negative-Control (0-Event Pure-Noise) Audit ---")
    for r in neg_rows:
        print(
            f"  {r['method']:30s} | 0-FP traces={r['zero_fp_fraction']*100:5.1f}% "
            f"| Mean FP/trace={r['fp_per_trace_mean']:.2f}"
        )

    print("\n--- Auto-Set vs. Oracle 2D Sensitivity Grid (SNR=6.0) ---")
    print("  Oracle Best      :", sens["oracle_best"])
    print("  Global Consensus :", sens["global_consensus"])
    print("  Per-ROI Adaptive :", sens["per_roi_adaptive"])

    print("\n--- 2D+T Motion Validation (Drift + Independent Spot Motion) ---")
    print(f"  Registration MAE : {motion['registration_mae_px']:.3f} px")
    print(f"  Tracking MAE     : {motion['tracking_mae_px']:.3f} px")
    for k in ("static_raw", "static_stabilized", "tracked_stabilized"):
        m = motion[k]
        print(f"  {k:20s} | TP={m['tp']:2d} FP={m['fp']:2d} FN={m['fn']:2d} | P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}")

    print(f"\nAll CSV tables and 300-DPI figures written to: {out_dir}")


if __name__ == "__main__":
    main()
