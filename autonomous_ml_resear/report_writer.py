"""Report writer: generates Markdown and PDF reports from analysis results."""

from __future__ import annotations

import io
import os
from datetime import datetime
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from .dataset_profiler import DatasetProfile
from .results_analyzer import AnalysisReport


# ─────────────────────────────────────────────────────────────────────────────
#  Markdown report
# ─────────────────────────────────────────────────────────────────────────────

def write_markdown_report(
    report: AnalysisReport,
    profile: DatasetProfile,
    output_path: str,
) -> str:
    """Write a structured Markdown report and return its content."""
    lines = []
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines += [
        f"# Autonomous ML Research Report",
        f"",
        f"**Generated:** {ts}  ",
        f"**Dataset:** {os.path.basename(profile.path)}  ",
        f"**Problem:** {profile.problem_statement}  ",
        f"**Task type:** {profile.target_type.capitalize()}  ",
        f"**Target column:** `{profile.target_col}`  ",
        f"",
    ]

    # Dataset profile
    lines += [
        "## 1. Dataset Profile",
        "",
        f"| Property | Value |",
        f"|----------|-------|",
        f"| Rows | {profile.shape[0]:,} |",
        f"| Columns | {profile.shape[1]} |",
        f"| Features | {len(profile.feature_cols)} |",
        f"| Numeric features | {len(profile.numeric_stats)} |",
        f"| Categorical features | {len(profile.categorical_stats)} |",
        f"| Task type | {profile.target_type.capitalize()} |",
    ]
    if profile.target_type == "classification":
        lines.append(f"| Classes | {profile.n_classes} |")
        lines.append(f"| Class distribution | {profile.class_distribution} |")

    missing_total = sum(v for v in profile.missing.values() if v > 0)
    lines.append(f"| Total missing values | {missing_total} |")
    lines.append("")

    # Numeric stats table
    if profile.numeric_stats:
        lines += ["### Numeric Feature Statistics", ""]
        headers = ["Feature", "Mean", "Std", "Min", "25%", "Median", "75%", "Max"]
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for col, stats in profile.numeric_stats.items():
            row = [
                f"`{col}`",
                str(stats["mean"]),
                str(stats["std"]),
                str(stats["min"]),
                str(stats["25%"]),
                str(stats["50%"]),
                str(stats["75%"]),
                str(stats["max"]),
            ]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    # Hypotheses
    lines += [
        "## 2. Research Hypotheses",
        "",
        f"The following {len(report.hypotheses)} hypotheses were generated before model training.",
        "Each was subsequently validated against the experimental results.",
        "",
    ]
    verdict_emoji = {"SUPPORTED": "✅", "REFUTED": "❌", "PARTIALLY SUPPORTED": "⚠️"}
    for hyp in report.hypotheses:
        emoji = verdict_emoji.get(hyp.verdict, "❓")
        lines += [
            f"### Hypothesis {hyp.id}: {emoji} {hyp.verdict}",
            "",
            f"**Statement:** {hyp.statement}",
            "",
            f"**Rationale:** {hyp.rationale}",
            "",
            f"**Testable prediction:** {hyp.testable_prediction}",
            "",
            f"**Evidence:** {hyp.evidence}",
            "",
        ]

    # Model comparison
    lines += [
        "## 3. Model Comparison",
        "",
        f"All models trained using {os.getenv('CV_FOLDS', '5')}-fold cross-validation.  ",
        f"Baseline: {report.baseline_label} = **{report.baseline_score:.4f}**",
        "",
    ]
    if report.model_comparison:
        headers = list(report.model_comparison[0].keys())
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for row in report.model_comparison:
            lines.append("| " + " | ".join(str(row.get(h, "")) for h in headers) + " |")
    lines.append("")

    # Best model
    best = report.best_model
    lines += [
        "## 4. Best Model",
        "",
        f"**{best.name}** achieved the highest cross-validated {best.metric}: "
        f"**{best.cv_mean:.4f} ± {best.cv_std:.4f}**",
        "",
        f"CV fold scores: {[round(s, 4) for s in best.cv_scores]}",
        "",
    ]

    # Feature importance
    lines += [
        "## 5. Feature Importance",
        "",
        "Averaged across all models that expose importance scores.",
        "",
        "| Rank | Feature | Importance |",
        "|------|---------|-----------|",
    ]
    for rank, (feat, imp) in enumerate(report.top_features, 1):
        bar = "█" * int(imp * 30)
        lines.append(f"| {rank} | `{feat}` | {imp:.4f} {bar} |")
    lines.append("")

    # Insights
    lines += ["## 6. Key Insights", ""]
    for insight in report.insights:
        lines.append(f"- {insight}")
    lines.append("")

    # Conclusions
    lines += ["## 7. Conclusions", ""]
    supported = sum(1 for h in report.hypotheses if h.verdict == "SUPPORTED")
    refuted = sum(1 for h in report.hypotheses if h.verdict == "REFUTED")
    partial = sum(1 for h in report.hypotheses if h.verdict == "PARTIALLY SUPPORTED")
    lines += [
        f"Of {len(report.hypotheses)} pre-training hypotheses:",
        f"- **{supported}** were fully supported by the data",
        f"- **{partial}** were partially supported",
        f"- **{refuted}** were refuted",
        "",
    ]
    lines += [
        f"The recommended model for deployment is **{best.name}** with a cross-validated "
        f"{best.metric} of **{best.cv_mean:.4f}**.",
        "",
        "_Report generated by the Autonomous ML Research Loop._",
    ]

    content = "\n".join(lines)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(content, encoding="utf-8")
    return content


# ─────────────────────────────────────────────────────────────────────────────
#  Charts
# ─────────────────────────────────────────────────────────────────────────────

def create_model_comparison_chart(report: AnalysisReport, output_path: str) -> str:
    """Bar chart of model CV scores. Returns path."""
    names = [m.name for m in report.all_models]
    means = [m.cv_mean for m in report.all_models]
    stds = [m.cv_std for m in report.all_models]
    colors = ["#2ecc71" if m.is_best else "#3498db" for m in report.all_models]

    fig, ax = plt.subplots(figsize=(max(6, len(names) * 1.5), 5))
    bars = ax.bar(names, means, yerr=stds, color=colors, capsize=5, edgecolor="white", linewidth=1.2)
    ax.axhline(report.baseline_score, color="#e74c3c", linestyle="--", linewidth=1.5,
               label=f"Baseline: {report.baseline_score:.4f}")
    ax.set_ylabel(report.all_models[0].metric if report.all_models else "Score")
    ax.set_title("Model Comparison (CV Score ± Std)")
    ax.legend()
    ax.set_ylim(bottom=max(0, min(means) - 0.1))
    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{mean:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    return output_path


def create_feature_importance_chart(report: AnalysisReport, output_path: str, top_n: int = 10) -> str:
    """Horizontal bar chart of feature importances. Returns path."""
    features = report.top_features[:top_n]
    if not features:
        return ""

    names = [f for f, _ in reversed(features)]
    values = [v for _, v in reversed(features)]

    cmap = plt.cm.RdYlGn
    colors = [cmap(v / max(values)) for v in values]

    fig, ax = plt.subplots(figsize=(8, max(4, len(names) * 0.5)))
    bars = ax.barh(names, values, color=colors, edgecolor="white")
    ax.set_xlabel("Importance (normalized)")
    ax.set_title(f"Top-{min(top_n, len(features))} Feature Importance")
    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=9)
    ax.set_xlim(right=max(values) * 1.2)
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    return output_path


# ─────────────────────────────────────────────────────────────────────────────
#  PDF report
# ─────────────────────────────────────────────────────────────────────────────

def write_pdf_report(
    report: AnalysisReport,
    profile: DatasetProfile,
    md_content: str,
    output_path: str,
    chart_model_path: str = "",
    chart_feat_path: str = "",
) -> str:
    """Generate a PDF report using ReportLab. Returns output path."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        BaseDocTemplate, Frame, Image, PageBreak, PageTemplate,
        Paragraph, Spacer, Table, TableStyle,
    )
    from reportlab.lib.enums import TA_CENTER, TA_LEFT

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    doc = BaseDocTemplate(
        output_path,
        pagesize=A4,
        rightMargin=2 * cm,
        leftMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin,
                  doc.width, doc.height, id="main")
    doc.addPageTemplates([PageTemplate(id="main", frames=[frame])])

    styles = getSampleStyleSheet()
    style_title = ParagraphStyle("CustomTitle", parent=styles["Title"], fontSize=20, spaceAfter=12)
    style_h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=14, spaceBefore=18, spaceAfter=6)
    style_h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=12, spaceBefore=12, spaceAfter=4)
    style_body = ParagraphStyle("Body", parent=styles["Normal"], fontSize=9, spaceAfter=4, leading=14)
    style_meta = ParagraphStyle("Meta", parent=styles["Normal"], fontSize=8, textColor=colors.grey)
    style_code = ParagraphStyle("Code", parent=styles["Code"], fontSize=8, backColor=colors.HexColor("#f8f8f8"))

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    story = []

    # Title page header
    story += [
        Paragraph("Autonomous ML Research Report", style_title),
        Paragraph(f"Generated: {ts}", style_meta),
        Paragraph(f"Dataset: {os.path.basename(profile.path)}", style_meta),
        Paragraph(f"Problem: {profile.problem_statement}", style_meta),
        Spacer(1, 0.4 * cm),
    ]

    # 1. Dataset profile
    story.append(Paragraph("1. Dataset Profile", style_h1))
    profile_data = [
        ["Property", "Value"],
        ["Rows", f"{profile.shape[0]:,}"],
        ["Columns", str(profile.shape[1])],
        ["Features", str(len(profile.feature_cols))],
        ["Task type", profile.target_type.capitalize()],
        ["Target column", profile.target_col],
    ]
    if profile.target_type == "classification":
        profile_data.append(["Classes", str(profile.n_classes)])
    missing_total = sum(v for v in profile.missing.values() if v > 0)
    profile_data.append(["Missing values", str(missing_total)])

    t = Table(profile_data, colWidths=[5 * cm, 10 * cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#ecf0f1"), colors.white]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#bdc3c7")),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story += [t, Spacer(1, 0.3 * cm)]

    # 2. Hypotheses
    story.append(Paragraph("2. Research Hypotheses", style_h1))
    story.append(Paragraph(
        f"The following {len(report.hypotheses)} hypotheses were generated <i>before</i> model training "
        "and subsequently validated against experimental results.",
        style_body,
    ))
    story.append(Spacer(1, 0.2 * cm))

    verdict_colors = {
        "SUPPORTED": colors.HexColor("#27ae60"),
        "REFUTED": colors.HexColor("#e74c3c"),
        "PARTIALLY SUPPORTED": colors.HexColor("#f39c12"),
    }

    for hyp in report.hypotheses:
        vc = verdict_colors.get(hyp.verdict, colors.grey)
        story += [
            Paragraph(f"Hypothesis {hyp.id}", style_h2),
            Paragraph(f"<b>Statement:</b> {hyp.statement}", style_body),
            Paragraph(f"<b>Rationale:</b> {hyp.rationale}", style_body),
            Paragraph(f"<b>Prediction:</b> {hyp.testable_prediction}", style_body),
        ]
        verdict_para = ParagraphStyle(
            f"verdict_{hyp.id}", parent=style_body,
            textColor=vc, fontName="Helvetica-Bold",
        )
        story.append(Paragraph(f"Verdict: {hyp.verdict}", verdict_para))
        story.append(Paragraph(f"<b>Evidence:</b> {hyp.evidence}", style_body))
        story.append(Spacer(1, 0.2 * cm))

    # 3. Model comparison
    story.append(Paragraph("3. Model Comparison", style_h1))
    story.append(Paragraph(
        f"Baseline ({report.baseline_label}): {report.baseline_score:.4f}",
        style_body,
    ))
    story.append(Spacer(1, 0.2 * cm))

    if report.model_comparison:
        headers = list(report.model_comparison[0].keys())
        table_data = [headers] + [[row.get(h, "") for h in headers] for row in report.model_comparison]
        col_widths = [4 * cm] + [3 * cm] * (len(headers) - 1)
        t2 = Table(table_data, colWidths=col_widths)
        t2.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#ecf0f1"), colors.white]),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#bdc3c7")),
            ("PADDING", (0, 0), (-1, -1), 5),
        ]))
        story += [t2, Spacer(1, 0.3 * cm)]

    # Charts
    if chart_model_path and Path(chart_model_path).exists():
        story.append(Paragraph("Model Performance Chart", style_h2))
        img_w = doc.width * 0.85
        story.append(Image(chart_model_path, width=img_w, height=img_w * 0.55))
        story.append(Spacer(1, 0.3 * cm))

    # 4. Best model
    best = report.best_model
    story.append(Paragraph("4. Best Model", style_h1))
    story.append(Paragraph(
        f"<b>{best.name}</b> achieved the highest cross-validated {best.metric}: "
        f"<b>{best.cv_mean:.4f} ± {best.cv_std:.4f}</b>",
        style_body,
    ))
    story.append(Paragraph(
        f"CV fold scores: {[round(s, 4) for s in best.cv_scores]}",
        style_code,
    ))
    story.append(Spacer(1, 0.2 * cm))

    # 5. Feature importance
    story.append(Paragraph("5. Feature Importance", style_h1))
    if chart_feat_path and Path(chart_feat_path).exists():
        img_w = doc.width * 0.80
        story.append(Image(chart_feat_path, width=img_w, height=img_w * 0.65))
        story.append(Spacer(1, 0.2 * cm))

    if report.top_features:
        feat_data = [["Rank", "Feature", "Importance"]]
        for rank, (feat, imp) in enumerate(report.top_features, 1):
            feat_data.append([str(rank), feat, f"{imp:.4f}"])
        ft = Table(feat_data, colWidths=[1.5 * cm, 9 * cm, 3 * cm])
        ft.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#ecf0f1"), colors.white]),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#bdc3c7")),
            ("PADDING", (0, 0), (-1, -1), 5),
        ]))
        story += [ft, Spacer(1, 0.3 * cm)]

    # 6. Insights
    story.append(Paragraph("6. Key Insights", style_h1))
    for insight in report.insights:
        story.append(Paragraph(f"• {insight}", style_body))
    story.append(Spacer(1, 0.2 * cm))

    # 7. Conclusions
    story.append(Paragraph("7. Conclusions", style_h1))
    supported = sum(1 for h in report.hypotheses if h.verdict == "SUPPORTED")
    partial = sum(1 for h in report.hypotheses if h.verdict == "PARTIALLY SUPPORTED")
    refuted = sum(1 for h in report.hypotheses if h.verdict == "REFUTED")
    story += [
        Paragraph(
            f"Of {len(report.hypotheses)} pre-training hypotheses: "
            f"<b>{supported}</b> supported, <b>{partial}</b> partially supported, "
            f"<b>{refuted}</b> refuted.",
            style_body,
        ),
        Paragraph(
            f"Recommended model: <b>{best.name}</b> (CV {best.metric}: {best.cv_mean:.4f}).",
            style_body,
        ),
        Spacer(1, 0.5 * cm),
        Paragraph(
            "<i>Report generated by the Autonomous ML Research Loop.</i>",
            style_meta,
        ),
    ]

    doc.build(story)
    return output_path
