#!/usr/bin/env python3
"""Plot rotation-distance ablation results from two JSON files.

The script draws one stacked bar per angle bin:
1. lower segment: baseline method
2. upper segment: improvement of ours over baseline

Most visual knobs are kept in the configuration section for quick edits.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

MPLCONFIG_DIR = Path(__file__).resolve().parent / ".mplconfig"
MPLCONFIG_DIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG_DIR))

import matplotlib.pyplot as plt
import numpy as np


# Visual configuration kept together for quick edits.
BASELINE_COLOR = "#E9D389"
GAIN_COLOR = "#A7D398"
NEGATIVE_GAIN_COLOR = "#D95F5F"
EDGE_COLOR = "#2F3640"
GRID_COLOR = "#D9DEE7"
BACKGROUND_COLOR = "#FCFCFD"
OURS_MEAN_LINE_COLOR = "#5E8C55"
BASELINE_MEAN_LINE_COLOR = "#C19A2D"
HIGHLIGHT_TEXT_COLOR = "#C73E1D"

MAIN_BAR_WIDTH = 0.64
MAIN_BAR_LINEWIDTH = 0.9
FIGURE_SIZE = (5.0, 4.0)
TITLE = None
X_LABEL = "Reference Rotation Distance (°)"
Y_LABEL = "Average Recall (%)"
OURS_MEAN = 80.4
BASELINE_MEAN = 77.4


def parse_args() -> argparse.Namespace:
    default_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Plot stacked baseline/improvement bars from ablation JSON files."
    )
    parser.add_argument(
        "--ours",
        type=Path,
        default=default_dir / "ours_test_angle_bins_bop19.json",
        help="Path to the JSON file of our method.",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=default_dir / "OnlyDinov3_test_angle_bins_bop19.json",
        help="Path to the JSON file of the baseline method.",
    )
    parser.add_argument(
        "--metric",
        default="BOP19_AR",
        help="Metric key inside each row, such as BOP19_AR or AR_VSD.",
    )
    parser.add_argument(
        "--ours-label",
        default="Ours",
        help="Legend label for the stronger method.",
    )
    parser.add_argument(
        "--baseline-label",
        default="Only DINOv3",
        help="Legend label for the baseline method.",
    )
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=Path("Figures/ablation_rotation_distance"),
        help="Output path prefix without extension. The script writes .png and .pdf.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="DPI for the PNG export.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def extract_metric_series(data: dict, metric: str) -> tuple[list[str], np.ndarray]:
    rows = data["rows"]
    bins = [row["angle_bin"].split("-")[-1] for row in rows]
    values = np.array([float(row[metric]) * 100.0 for row in rows], dtype=float)
    return bins, values


def validate_inputs(
    ours_data: dict, baseline_data: dict, metric: str
) -> tuple[list[str], np.ndarray, np.ndarray]:
    missing_metric = []
    for name, data in [("ours", ours_data), ("baseline", baseline_data)]:
        if not data.get("rows"):
            raise ValueError(f"{name} JSON has no rows.")
        if metric not in data["rows"][0]:
            missing_metric.append(name)
    if missing_metric:
        raise KeyError(f"Metric '{metric}' not found in: {', '.join(missing_metric)}")

    bins_ours, ours_values = extract_metric_series(ours_data, metric)
    bins_baseline, baseline_values = extract_metric_series(baseline_data, metric)

    if bins_ours != bins_baseline:
        raise ValueError("The two JSON files do not share the same angle bins.")

    return bins_ours, ours_values, baseline_values


def compute_ylim(
    ours_values: np.ndarray, baseline_values: np.ndarray, deltas: np.ndarray
) -> tuple[float, float]:
    data_min = min(
        float(np.min(baseline_values)),
        float(np.min(ours_values)),
        BASELINE_MEAN,
        OURS_MEAN,
    )
    data_max = max(
        float(np.max(baseline_values)),
        float(np.max(ours_values)),
        BASELINE_MEAN,
        OURS_MEAN,
    )
    span = max(data_max - data_min, 1.0)
    lower = 0.0
    upper = data_max + 0.12 * span
    return lower, upper


def plot_chart(
    bins: list[str],
    ours_values: np.ndarray,
    baseline_values: np.ndarray,
    ours_label: str,
    baseline_label: str,
) -> plt.Figure:
    deltas = ours_values - baseline_values
    x = np.arange(len(bins), dtype=float)
    positive = np.clip(deltas, 0.0, None)
    negative = np.clip(deltas, None, 0.0)

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelsize": 11.5,
            "xtick.labelsize": 10.5,
            "ytick.labelsize": 10.5,
            "legend.fontsize": 9.8,
        }
    )

    fig, ax = plt.subplots(figsize=FIGURE_SIZE, constrained_layout=True)
    fig.patch.set_facecolor("white")
    ax.set_facecolor(BACKGROUND_COLOR)

    ax.bar(
        x,
        baseline_values,
        width=MAIN_BAR_WIDTH,
        color=BASELINE_COLOR,
        edgecolor=EDGE_COLOR,
        linewidth=MAIN_BAR_LINEWIDTH,
        label=baseline_label,
        zorder=3,
    )
    ax.bar(
        x,
        positive,
        width=MAIN_BAR_WIDTH,
        bottom=baseline_values,
        color=GAIN_COLOR,
        edgecolor=EDGE_COLOR,
        linewidth=MAIN_BAR_LINEWIDTH,
        label=ours_label,
        zorder=4,
    )
    if np.any(negative < 0):
        ax.bar(
            x,
            negative,
            width=MAIN_BAR_WIDTH,
            bottom=baseline_values,
            color=NEGATIVE_GAIN_COLOR,
            edgecolor=EDGE_COLOR,
            linewidth=MAIN_BAR_LINEWIDTH,
            label=f"{ours_label} drop",
            zorder=4,
        )

    ax.axhline(
        OURS_MEAN,
        color=OURS_MEAN_LINE_COLOR,
        linewidth=1.2,
        linestyle="--",
        alpha=0.95,
        zorder=2,
    )
    ax.axhline(
        BASELINE_MEAN,
        color=BASELINE_MEAN_LINE_COLOR,
        linewidth=1.2,
        linestyle="--",
        alpha=0.95,
        zorder=2,
    )

    text_x = x[-1] + 0.55
    ax.text(
        text_x,
        OURS_MEAN + 0.45,
        f"AR BOP: {OURS_MEAN:.1f}",
        ha="right",
        va="bottom",
        fontsize=8.1,
        color=OURS_MEAN_LINE_COLOR,
        zorder=6,
    )
    ax.text(
        text_x,
        BASELINE_MEAN - 0.45,
        f"AR BOP: {BASELINE_MEAN:.1f}",
        ha="right",
        va="top",
        fontsize=8.1,
        color=BASELINE_MEAN_LINE_COLOR,
        zorder=6,
    )

    for x_pos, ours_value, delta in zip(x, ours_values, deltas):
        text_color = HIGHLIGHT_TEXT_COLOR if x_pos >= 6 else EDGE_COLOR
        ax.text(
            x_pos,
            ours_value + 0.6,
            f"{delta:+.1f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            color=text_color,
            zorder=6,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(bins)
    ax.set_xlabel(X_LABEL)
    ax.set_ylabel(Y_LABEL)
    ax.set_yticks(np.arange(0, 101, 10))
    ax.set_xlim(-0.7, x[-1] + 0.75)

    if TITLE:
        ax.set_title(TITLE, pad=10)

    lower, upper = compute_ylim(ours_values, baseline_values, deltas)
    ax.set_ylim(lower, upper)
    ax.grid(False)
    ax.set_axisbelow(True)

    # Keep the legend short and paper-friendly.
    handles, labels = ax.get_legend_handles_labels()
    seen = set()
    filtered_handles = []
    filtered_labels = []
    for handle, label in zip(handles, labels):
        if label in seen:
            continue
        seen.add(label)
        filtered_handles.append(handle)
        filtered_labels.append(label)
    ax.legend(
        filtered_handles,
        filtered_labels,
        loc="upper right",
        bbox_to_anchor=(1.0, 1.02),
        frameon=True,
        fancybox=False,
        facecolor="white",
        edgecolor=EDGE_COLOR,
        framealpha=1.0,
    )

    return fig


def main() -> None:
    args = parse_args()

    ours_data = load_json(args.ours)
    baseline_data = load_json(args.baseline)
    bins, ours_values, baseline_values = validate_inputs(
        ours_data, baseline_data, args.metric
    )

    fig = plot_chart(
        bins=bins,
        ours_values=ours_values,
        baseline_values=baseline_values,
        ours_label=args.ours_label,
        baseline_label=args.baseline_label,
    )

    output_prefix = args.output_prefix
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    png_path = output_prefix.with_suffix(".png")
    pdf_path = output_prefix.with_suffix(".pdf")

    fig.savefig(png_path, dpi=args.dpi, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved plot to {png_path}")
    print(f"Saved plot to {pdf_path}")


if __name__ == "__main__":
    main()
