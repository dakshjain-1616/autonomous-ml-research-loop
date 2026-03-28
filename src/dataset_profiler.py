"""Dataset profiler: computes statistics, detects types, identifies target column."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class DatasetProfile:
    path: str
    shape: tuple[int, int]
    columns: list[str]
    target_col: str
    feature_cols: list[str]
    dtypes: dict[str, str]
    missing: dict[str, int]
    missing_pct: dict[str, float]
    numeric_stats: dict[str, dict[str, float]]
    categorical_stats: dict[str, dict[str, Any]]
    target_type: str  # "classification" or "regression"
    n_classes: int
    class_distribution: dict[str, int]
    problem_statement: str
    df: pd.DataFrame = field(repr=False)


def profile_dataset(csv_path: str, target_col: str, problem_statement: str) -> DatasetProfile:
    """Load and profile a CSV dataset."""
    df = pd.read_csv(csv_path)

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found. Available: {list(df.columns)}")

    feature_cols = [c for c in df.columns if c != target_col]
    dtypes = {col: str(df[col].dtype) for col in df.columns}

    missing = {col: int(df[col].isna().sum()) for col in df.columns}
    missing_pct = {col: round(v / len(df) * 100, 2) for col, v in missing.items()}

    numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df[feature_cols].select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_stats: dict[str, dict[str, float]] = {}
    for col in numeric_cols:
        s = df[col].dropna()
        numeric_stats[col] = {
            "mean": round(float(s.mean()), 4),
            "std": round(float(s.std()), 4),
            "min": round(float(s.min()), 4),
            "25%": round(float(s.quantile(0.25)), 4),
            "50%": round(float(s.median()), 4),
            "75%": round(float(s.quantile(0.75)), 4),
            "max": round(float(s.max()), 4),
        }

    categorical_stats: dict[str, dict[str, Any]] = {}
    for col in categorical_cols:
        vc = df[col].value_counts()
        categorical_stats[col] = {
            "n_unique": int(df[col].nunique()),
            "top_values": vc.head(5).to_dict(),
        }

    # Detect target type
    target_series = df[target_col].dropna()
    n_unique_target = target_series.nunique()
    is_numeric_target = pd.api.types.is_numeric_dtype(target_series)

    if not is_numeric_target or n_unique_target <= 20:
        target_type = "classification"
    else:
        target_type = "regression"

    class_distribution: dict[str, int] = {}
    n_classes = 0
    if target_type == "classification":
        vc = target_series.value_counts()
        class_distribution = {str(k): int(v) for k, v in vc.items()}
        n_classes = len(class_distribution)

    return DatasetProfile(
        path=csv_path,
        shape=df.shape,
        columns=list(df.columns),
        target_col=target_col,
        feature_cols=feature_cols,
        dtypes=dtypes,
        missing=missing,
        missing_pct=missing_pct,
        numeric_stats=numeric_stats,
        categorical_stats=categorical_stats,
        target_type=target_type,
        n_classes=n_classes,
        class_distribution=class_distribution,
        problem_statement=problem_statement,
        df=df,
    )


def format_profile_summary(profile: DatasetProfile) -> str:
    """Return a human-readable summary of the dataset profile."""
    lines = [
        f"Dataset: {os.path.basename(profile.path)}",
        f"Shape: {profile.shape[0]} rows × {profile.shape[1]} columns",
        f"Target: '{profile.target_col}' ({profile.target_type})",
        f"Features: {len(profile.feature_cols)} ({len(profile.numeric_stats)} numeric, "
        f"{len(profile.categorical_stats)} categorical)",
    ]
    if profile.missing:
        high_missing = {k: v for k, v in profile.missing_pct.items() if v > 0}
        if high_missing:
            lines.append(f"Missing values in: {', '.join(high_missing.keys())}")
    if profile.target_type == "classification":
        lines.append(f"Classes ({profile.n_classes}): {list(profile.class_distribution.keys())}")
    return "\n".join(lines)
