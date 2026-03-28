"""Autonomous ML Research Loop — public API."""

from .dataset_profiler import DatasetProfile, profile_dataset, format_profile_summary
from .hypothesis_generator import Hypothesis, generate_hypotheses
from .model_trainer import ModelResult, train_models
from .results_analyzer import AnalysisReport, analyze_results
from .report_writer import (
    write_markdown_report,
    write_pdf_report,
    create_model_comparison_chart,
    create_feature_importance_chart,
)

__all__ = [
    "DatasetProfile",
    "profile_dataset",
    "format_profile_summary",
    "Hypothesis",
    "generate_hypotheses",
    "ModelResult",
    "train_models",
    "AnalysisReport",
    "analyze_results",
    "write_markdown_report",
    "write_pdf_report",
    "create_model_comparison_chart",
    "create_feature_importance_chart",
]
