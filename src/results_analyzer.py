"""Results analyzer: validates/refutes hypotheses, extracts insights, computes baseline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .dataset_profiler import DatasetProfile
from .hypothesis_generator import Hypothesis
from .model_trainer import ModelResult


@dataclass
class AnalysisReport:
    best_model: ModelResult
    all_models: list[ModelResult]
    hypotheses: list[Hypothesis]
    baseline_score: float
    baseline_label: str
    top_features: list[tuple[str, float]]   # (feature_name, importance)
    insights: list[str]
    model_comparison: list[dict[str, Any]]


def analyze_results(
    models: list[ModelResult],
    hypotheses: list[Hypothesis],
    profile: DatasetProfile,
) -> AnalysisReport:
    """Validate hypotheses and produce structured analysis."""
    best = next((m for m in models if m.is_best), models[0])

    baseline_score, baseline_label = _compute_baseline(profile)

    # Build model comparison table rows
    comparison = []
    for m in models:
        comparison.append({
            "Model": m.name,
            m.metric: f"{m.cv_mean:.4f}",
            "Std": f"±{m.cv_std:.4f}",
            "Train Time": f"{m.train_time_s}s",
            "Best": "✓" if m.is_best else "",
        })

    # Aggregate feature importances across all models
    top_features = _aggregate_feature_importances(models, profile)

    # Evaluate each hypothesis against training results
    for hyp in hypotheses:
        verdict, evidence = _evaluate_hypothesis(hyp, models, top_features, profile, baseline_score)
        hyp.verdict = verdict
        hyp.evidence = evidence

    insights = _generate_insights(models, best, top_features, profile, baseline_score)

    return AnalysisReport(
        best_model=best,
        all_models=models,
        hypotheses=hypotheses,
        baseline_score=baseline_score,
        baseline_label=baseline_label,
        top_features=top_features,
        insights=insights,
        model_comparison=comparison,
    )


def _compute_baseline(profile: DatasetProfile) -> tuple[float, str]:
    """Return (score, label) for the naive baseline (majority class or zero R²)."""
    if profile.target_type == "classification":
        if profile.class_distribution:
            majority = max(profile.class_distribution.values())
            total = sum(profile.class_distribution.values())
            return round(majority / total, 4), "Majority-class baseline accuracy"
        return 0.5, "50% random baseline"
    return 0.0, "Zero R² baseline (predict mean)"


def _aggregate_feature_importances(
    models: list[ModelResult],
    profile: DatasetProfile,
) -> list[tuple[str, float]]:
    """Average feature importances across all models and return sorted (feature, score) pairs."""
    accum: dict[str, list[float]] = {col: [] for col in profile.feature_cols}
    for m in models:
        if m.feature_importances:
            for col, imp in m.feature_importances.items():
                if col in accum:
                    accum[col].append(imp)

    avg: dict[str, float] = {}
    for col, vals in accum.items():
        avg[col] = float(np.mean(vals)) if vals else 0.0

    total = sum(avg.values())
    if total > 0:
        avg = {k: round(v / total, 4) for k, v in avg.items()}

    return sorted(avg.items(), key=lambda x: x[1], reverse=True)


def _evaluate_hypothesis(
    hyp: Hypothesis,
    models: list[ModelResult],
    top_features: list[tuple[str, float]],
    profile: DatasetProfile,
    baseline_score: float,
) -> tuple[str, str]:
    """Return (verdict, evidence) for one hypothesis based on training results."""
    stmt = hyp.statement.lower()
    best = next((m for m in models if m.is_best), models[0])
    scores = {m.name: m.cv_mean for m in models}

    # Ensemble vs linear comparison
    if any(kw in stmt for kw in ["ensemble", "random forest", "xgboost", "lgbm", "boosting", "gradient"]):
        tree_scores = [s for name, s in scores.items()
                       if name not in ("Logistic Regression", "Ridge Regression")]
        linear_scores = [s for name, s in scores.items()
                         if name in ("Logistic Regression", "Ridge Regression")]
        if tree_scores and linear_scores:
            delta = max(tree_scores) - max(linear_scores)
            if delta >= 0.05:
                return "SUPPORTED", (
                    f"Best ensemble ({max(tree_scores):.4f}) exceeds best linear "
                    f"({max(linear_scores):.4f}) by {delta:.4f} (≥0.05 threshold met)."
                )
            elif delta > 0:
                return "PARTIALLY SUPPORTED", (
                    f"Ensemble outperforms linear by {delta:.4f} (<0.05 threshold). "
                    "The difference exists but is modest."
                )
            else:
                return "REFUTED", (
                    f"Linear ({max(linear_scores):.4f}) matches or exceeds ensemble "
                    f"({max(tree_scores):.4f}). Decision boundary appears approximately linear."
                )

    # Accuracy threshold checks
    for threshold_str, threshold_val in [("≥80%", 0.80), (">80%", 0.80), ("80%", 0.80),
                                          ("≥90%", 0.90), (">90%", 0.90), ("90%", 0.90)]:
        if threshold_str in hyp.statement:
            if best.cv_mean >= threshold_val:
                return "SUPPORTED", f"{best.name} achieved {best.cv_mean:.4f} ≥ {threshold_val}."
            else:
                return "REFUTED", f"{best.name} achieved {best.cv_mean:.4f} < {threshold_val}."

    # Top-N features dominate importance
    if any(kw in stmt for kw in ["top-3", "top 3", "top-5", "top 5", "≥60%", "60%", "≥70%", "70%"]):
        n = 5 if "top-5" in stmt or "top 5" in stmt else 3
        threshold = 0.70 if any(k in stmt for k in ["≥70%", "70%"]) else 0.60
        top_n_sum = sum(imp for _, imp in top_features[:n])
        top_n_names = [name for name, _ in top_features[:n]]
        if top_n_sum >= threshold:
            return "SUPPORTED", (
                f"Top-{n} features ({', '.join(top_n_names)}) account for "
                f"{top_n_sum:.2%} ≥ {threshold:.0%} threshold."
            )
        else:
            return "REFUTED", (
                f"Top-{n} features account for only {top_n_sum:.2%}, below {threshold:.0%} threshold."
            )

    # Numeric vs categorical feature importance
    if "numeric" in stmt and "categorical" in stmt:
        numeric_cols = set(profile.numeric_stats.keys())
        cat_cols = set(profile.categorical_stats.keys())
        num_imp = sum(imp for feat, imp in top_features if feat in numeric_cols)
        cat_imp = sum(imp for feat, imp in top_features if feat in cat_cols)
        if num_imp > cat_imp * 1.2:
            return "SUPPORTED", f"Numeric ({num_imp:.2%}) substantially outweighs categorical ({cat_imp:.2%})."
        elif num_imp >= cat_imp:
            return "PARTIALLY SUPPORTED", f"Numeric ({num_imp:.2%}) slightly exceeds categorical ({cat_imp:.2%})."
        else:
            return "REFUTED", f"Categorical ({cat_imp:.2%}) outweighs numeric ({num_imp:.2%})."

    # CV stability
    if any(kw in stmt for kw in ["cv", "variance", "stable", "stability"]):
        cv_ratio = best.cv_std / best.cv_mean if best.cv_mean > 0 else 1.0
        if cv_ratio < 0.05:
            return "SUPPORTED", f"CV std/mean = {cv_ratio:.3f} < 0.05. Stable across folds."
        else:
            return "PARTIALLY SUPPORTED", (
                f"CV std/mean = {cv_ratio:.3f}. Some variance present but training completed."
            )

    # Generic: does best model beat baseline?
    improvement = best.cv_mean - baseline_score
    if improvement >= 0.05:
        return "SUPPORTED", (
            f"{best.name} ({best.cv_mean:.4f}) substantially exceeds baseline "
            f"({baseline_score:.4f}) by {improvement:.4f}."
        )
    elif improvement > 0:
        return "PARTIALLY SUPPORTED", (
            f"{best.name} ({best.cv_mean:.4f}) marginally exceeds baseline ({baseline_score:.4f})."
        )
    else:
        return "REFUTED", (
            f"Models failed to exceed baseline ({baseline_score:.4f}). Best: {best.cv_mean:.4f}."
        )


def _generate_insights(
    models: list[ModelResult],
    best: ModelResult,
    top_features: list[tuple[str, float]],
    profile: DatasetProfile,
    baseline_score: float,
) -> list[str]:
    """Derive human-readable insight bullet points from training results."""
    insights = []
    improvement = best.cv_mean - baseline_score
    insights.append(
        f"Best model ({best.name}) achieves {best.cv_mean:.4f} {best.metric}, "
        f"a {improvement:+.4f} improvement over the {baseline_score:.4f} naive baseline."
    )
    if top_features:
        top_feat_name, top_feat_imp = top_features[0]
        insights.append(
            f"Most informative feature: '{top_feat_name}' ({top_feat_imp:.2%} importance)."
        )
        top3_sum = sum(imp for _, imp in top_features[:3])
        top3_names = [n for n, _ in top_features[:3]]
        insights.append(
            f"Top-3 features ({', '.join(top3_names)}) jointly account for "
            f"{top3_sum:.2%} of predictive signal."
        )
    if len(models) >= 2:
        sorted_scores = sorted([m.cv_mean for m in models], reverse=True)
        gap = sorted_scores[0] - sorted_scores[1]
        insights.append(
            f"Performance gap between #1 and #2: {gap:.4f}. "
            + ("Clear winner." if gap > 0.02 else "Models perform comparably.")
        )
    insights.append(
        f"CV stability: {best.name} std = {best.cv_std:.4f} "
        f"({'stable' if best.cv_std < 0.03 else 'moderate variance'} across folds)."
    )
    return insights
