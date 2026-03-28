"""
Generate professional dark-theme infographics for the Autonomous ML Research Loop.

Saves all charts to assets/ directory.

Usage:
    python scripts/generate_infographics.py
"""

from __future__ import annotations

import sys
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

# ─── Dark theme colours ────────────────────────────────────────────────────────
BG       = "#0D1117"   # GitHub dark background
SURFACE  = "#161B22"   # Card / panel background
BORDER   = "#30363D"   # Grid / border
TEXT     = "#E6EDF3"   # Primary text
MUTED    = "#8B949E"   # Secondary text
PURPLE   = "#7B61FF"   # Primary accent
BLUE     = "#00C2FF"   # Secondary accent
GREEN    = "#00E5A0"   # Success / best
ORANGE   = "#FF9500"   # Warning / partial
RED      = "#FF4D6A"   # Error / refuted
YELLOW   = "#FFD700"   # Highlight

ASSETS = Path(__file__).parent.parent / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

def _apply_dark_style(fig, ax_list=None):
    """Apply consistent dark theme to figure and axes."""
    fig.patch.set_facecolor(BG)
    if ax_list is None:
        return
    for ax in (ax_list if hasattr(ax_list, '__iter__') else [ax_list]):
        ax.set_facecolor(SURFACE)
        ax.tick_params(colors=TEXT, labelsize=9)
        ax.xaxis.label.set_color(TEXT)
        ax.yaxis.label.set_color(TEXT)
        ax.title.set_color(TEXT)
        for spine in ax.spines.values():
            spine.set_edgecolor(BORDER)
        ax.grid(color=BORDER, linestyle="--", linewidth=0.5, alpha=0.7)


# ─────────────────────────────────────────────────────────────────────────────
#  Chart 1: Pipeline Architecture Flow Diagram
# ─────────────────────────────────────────────────────────────────────────────

def chart_pipeline_architecture():
    fig, ax = plt.subplots(figsize=(14, 5))
    _apply_dark_style(fig)
    ax.set_facecolor(BG)
    ax.axis("off")

    steps = [
        ("1\nProfile\nDataset",   PURPLE, "CSV → shape\nstats · types\nmissing values"),
        ("2\nGenerate\nHypotheses", BLUE,  "Claude LLM\nor mock mode\n5 hypotheses"),
        ("3\nTrain\nModels",       GREEN,  "LR · RF · XGB\nLightGBM\n5-fold CV"),
        ("4\nAnalyze\nResults",    ORANGE, "Validate each\nhypothesis vs\nCV results"),
        ("5\nWrite\nReports",      "#FF4D6A", "Markdown\nPDF · Charts\nInsights"),
    ]

    box_w, box_h = 0.14, 0.52
    gap = 0.04
    total = len(steps) * box_w + (len(steps) - 1) * gap
    start_x = (1 - total) / 2

    for i, (label, color, sub) in enumerate(steps):
        x = start_x + i * (box_w + gap)
        y = 0.24

        # Drop shadow
        shadow = FancyBboxPatch((x + 0.004, y - 0.004), box_w, box_h,
                                boxstyle="round,pad=0.01",
                                facecolor="#000000", alpha=0.4, zorder=1)
        ax.add_patch(shadow)

        # Main box
        box = FancyBboxPatch((x, y), box_w, box_h,
                             boxstyle="round,pad=0.01",
                             facecolor=SURFACE, edgecolor=color,
                             linewidth=2.5, zorder=2)
        ax.add_patch(box)

        # Top accent stripe
        stripe = FancyBboxPatch((x, y + box_h - 0.06), box_w, 0.06,
                                boxstyle="round,pad=0.005",
                                facecolor=color, alpha=0.85, zorder=3)
        ax.add_patch(stripe)

        # Step number + label
        ax.text(x + box_w / 2, y + box_h - 0.03, label,
                ha="center", va="center", fontsize=8.5, fontweight="bold",
                color=BG, zorder=4, linespacing=1.3)

        # Sub-text
        ax.text(x + box_w / 2, y + box_h / 2 - 0.04, sub,
                ha="center", va="center", fontsize=7.2, color=MUTED,
                zorder=4, linespacing=1.5)

        # Arrow between boxes
        if i < len(steps) - 1:
            ax_x = x + box_w + 0.005
            ay = y + box_h / 2
            ax.annotate("", xy=(ax_x + gap - 0.005, ay), xytext=(ax_x, ay),
                        arrowprops=dict(arrowstyle="->", color=MUTED,
                                        lw=1.5, mutation_scale=14),
                        zorder=5)

    # Input / Output labels
    ax.text(start_x - 0.02, 0.50, "CSV\nInput", ha="right", va="center",
            fontsize=8, color=MUTED, style="italic")
    ax.text(start_x + total + 0.02, 0.50, "PDF + MD\nReport", ha="left", va="center",
            fontsize=8, color=MUTED, style="italic")

    ax.text(0.5, 0.92, "Autonomous ML Research Loop — Pipeline Architecture",
            ha="center", va="center", fontsize=13, fontweight="bold",
            color=TEXT, transform=ax.transAxes)
    ax.text(0.5, 0.08, "Works without API keys (mock mode) · LLM-enhanced with ANTHROPIC_API_KEY",
            ha="center", va="center", fontsize=8, color=MUTED, transform=ax.transAxes)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    out = ASSETS / "pipeline_architecture.png"
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  ✓ {out}")
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  Chart 2: Model Performance Comparison (Iris benchmark)
# ─────────────────────────────────────────────────────────────────────────────

def chart_model_performance():
    models  = ["Logistic\nRegression", "LightGBM", "XGBoost", "Random\nForest"]
    means   = [0.9733, 0.9667, 0.9600, 0.9600]
    stds    = [0.0183, 0.0333, 0.0490, 0.0490]
    times   = [0.18,   1.42,   2.87,   1.23]
    baseline = 0.3333

    colors = [GREEN if i == 0 else PURPLE for i in range(len(models))]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5),
                                   gridspec_kw={"width_ratios": [2, 1]})
    _apply_dark_style(fig, [ax1, ax2])

    # --- Left: accuracy bar chart ---
    x = np.arange(len(models))
    bars = ax1.bar(x, means, yerr=stds, color=colors, capsize=6,
                   width=0.55, edgecolor=BORDER, linewidth=1.2,
                   error_kw={"elinewidth": 2, "ecolor": MUTED, "capthick": 2})

    ax1.axhline(baseline, color=RED, linestyle="--", linewidth=1.8, alpha=0.85,
                label=f"Majority-class baseline  {baseline:.4f}")

    ax1.set_xticks(x)
    ax1.set_xticklabels(models, color=TEXT, fontsize=9.5)
    ax1.set_ylabel("5-fold CV Accuracy", color=TEXT, fontsize=10)
    ax1.set_title("Model Performance Comparison — Iris Dataset", color=TEXT,
                  fontsize=11, fontweight="bold", pad=12)
    ax1.set_ylim(0.28, 1.04)
    ax1.yaxis.grid(True, color=BORDER, linestyle="--", linewidth=0.5, alpha=0.7)
    ax1.set_axisbelow(True)
    ax1.legend(fontsize=8, facecolor=SURFACE, edgecolor=BORDER, labelcolor=TEXT)

    # Score labels on bars
    for bar, mean, std in zip(bars, means, stds):
        ax1.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + std + 0.012,
                 f"{mean:.4f}", ha="center", va="bottom",
                 fontsize=8.5, color=TEXT, fontweight="bold")

    # Best model annotation
    ax1.annotate("★ Best", xy=(0, means[0]), xytext=(0.35, 0.97),
                 color=GREEN, fontsize=8, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.3))

    # --- Right: training time scatter ---
    scatter_colors = [GREEN if i == 0 else PURPLE for i in range(len(models))]
    ax2.barh(np.arange(len(models)), times, color=scatter_colors,
             edgecolor=BORDER, linewidth=1, height=0.5)
    ax2.set_yticks(np.arange(len(models)))
    ax2.set_yticklabels(models, color=TEXT, fontsize=9)
    ax2.set_xlabel("Training Time (seconds)", color=TEXT, fontsize=9)
    ax2.set_title("Train Time", color=TEXT, fontsize=10, fontweight="bold", pad=8)
    ax2.xaxis.grid(True, color=BORDER, linestyle="--", linewidth=0.5, alpha=0.7)
    ax2.set_axisbelow(True)
    for i, t in enumerate(times):
        ax2.text(t + 0.03, i, f"{t:.2f}s", va="center", fontsize=8, color=MUTED)

    plt.tight_layout(pad=2.0)
    out = ASSETS / "model_performance.png"
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  ✓ {out}")
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  Chart 3: Feature Importance & Hypothesis Verdict Breakdown
# ─────────────────────────────────────────────────────────────────────────────

def chart_feature_hypothesis():
    # Feature importances (Iris)
    features    = ["petal length (cm)", "petal width (cm)",
                   "sepal length (cm)", "sepal width (cm)"]
    importances = [0.4412, 0.3901, 0.0891, 0.0796]

    # Hypothesis verdicts
    verdicts       = ["Supported", "Partially\nSupported", "Refuted"]
    verdict_counts = [3, 2, 0]
    verdict_colors = [GREEN, ORANGE, RED]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5),
                                   gridspec_kw={"width_ratios": [1.6, 1]})
    _apply_dark_style(fig, [ax1, ax2])

    # --- Left: feature importance horizontal bars ---
    y = np.arange(len(features))
    gradient_colors = [PURPLE, BLUE, "#5588FF", "#8899DD"]
    bars = ax1.barh(y, importances, color=gradient_colors,
                    edgecolor=BORDER, linewidth=1.1, height=0.55)

    ax1.set_yticks(y)
    ax1.set_yticklabels(features, color=TEXT, fontsize=10)
    ax1.set_xlabel("Aggregated Feature Importance", color=TEXT, fontsize=10)
    ax1.set_title("Feature Importance — Averaged Across All Models",
                  color=TEXT, fontsize=11, fontweight="bold", pad=12)
    ax1.xaxis.grid(True, color=BORDER, linestyle="--", linewidth=0.5, alpha=0.7)
    ax1.set_axisbelow(True)
    ax1.set_xlim(0, max(importances) * 1.28)

    for bar, val in zip(bars, importances):
        ax1.text(bar.get_width() + 0.006, bar.get_y() + bar.get_height() / 2,
                 f"{val:.4f}  ({val*100:.1f}%)",
                 va="center", fontsize=9, color=TEXT)

    # Cumulative line
    cumsum = np.cumsum(importances)
    ax1_twin = ax1.twiny()
    ax1_twin.plot(cumsum, y, "o--", color=ORANGE, lw=1.5, ms=5,
                  label="Cumulative importance")
    ax1_twin.set_xlim(0, 1.28)
    ax1_twin.tick_params(colors=ORANGE, labelsize=8)
    ax1_twin.set_xlabel("Cumulative Importance", color=ORANGE, fontsize=8)

    # --- Right: hypothesis verdict donut ---
    wedges, texts, autotexts = ax2.pie(
        verdict_counts,
        labels=None,
        colors=verdict_colors,
        autopct=lambda p: f"{p:.0f}%" if p > 0 else "",
        startangle=140,
        pctdistance=0.72,
        wedgeprops={"edgecolor": BG, "linewidth": 2.5, "width": 0.55},
        textprops={"color": TEXT, "fontsize": 10},
    )
    for at in autotexts:
        at.set_color(BG)
        at.set_fontweight("bold")
        at.set_fontsize(10)

    # Centre text
    ax2.text(0, 0, "5\nHypotheses", ha="center", va="center",
             fontsize=11, color=TEXT, fontweight="bold")

    ax2.set_title("Hypothesis Validation Results", color=TEXT,
                  fontsize=11, fontweight="bold", pad=18)

    legend_patches = [mpatches.Patch(color=c, label=f"{v}  ({n})")
                      for c, v, n in zip(verdict_colors, verdicts, verdict_counts)]
    ax2.legend(handles=legend_patches, loc="lower center", fontsize=9,
               facecolor=SURFACE, edgecolor=BORDER, labelcolor=TEXT,
               bbox_to_anchor=(0.5, -0.14), ncol=3)

    plt.tight_layout(pad=2.0)
    out = ASSETS / "feature_hypothesis.png"
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  ✓ {out}")
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  Chart 4: Capability Matrix (AutoML comparison radar)
# ─────────────────────────────────────────────────────────────────────────────

def chart_capability_matrix():
    categories = [
        "Hypothesis\nGeneration", "Multi-model\nComparison",
        "Feature\nImportance", "PDF Report\nOutput",
        "Mock / No\nAPI Key", "Streaming\nWeb UI",
    ]
    n = len(categories)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    tools = {
        "Autonomous ML\nResearch Loop": ([10, 9, 10, 10, 10, 10], PURPLE),
        "AutoSklearn":                  ([2,  8,  7,  3,  9,  2], BLUE),
        "H2O AutoML":                   ([1,  9,  8,  7,  8,  6], ORANGE),
        "FLAML":                        ([1,  8,  6,  2,  9,  3], GREEN),
    }

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"polar": True})
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(SURFACE)

    # Grid rings
    for r in [2, 4, 6, 8, 10]:
        ax.plot(angles, [r] * (n + 1), color=BORDER, lw=0.7, linestyle="--")
    ax.set_yticks([])
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, color=TEXT, fontsize=9.5, fontweight="bold")
    ax.tick_params(pad=12)
    ax.spines["polar"].set_edgecolor(BORDER)

    for label, (values, color) in tools.items():
        vals = values + values[:1]
        ax.plot(angles, vals, "o-", color=color, lw=2.2, ms=5, label=label)
        ax.fill(angles, vals, color=color, alpha=0.10)

    ax.set_rlim(0, 10)

    ax.set_title("AutoML Capability Comparison", color=TEXT,
                 fontsize=13, fontweight="bold", pad=28)

    legend = ax.legend(loc="upper right", bbox_to_anchor=(1.42, 1.18),
                       facecolor=SURFACE, edgecolor=BORDER, labelcolor=TEXT,
                       fontsize=9, framealpha=0.9)

    out = ASSETS / "capability_matrix.png"
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  ✓ {out}")
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Generating infographics...")
    chart_pipeline_architecture()
    chart_model_performance()
    chart_feature_hypothesis()
    chart_capability_matrix()
    print(f"\nAll charts saved to: {ASSETS}/")
