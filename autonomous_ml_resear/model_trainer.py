"""Model trainer: trains multiple ML models with sklearn Pipelines and cross-validation."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from .dataset_profiler import DatasetProfile


@dataclass
class ModelResult:
    name: str
    task: str
    cv_scores: list[float]
    cv_mean: float
    cv_std: float
    metric: str
    train_time_s: float
    pipeline: object = field(repr=False)
    feature_names: list[str] = field(default_factory=list)
    feature_importances: dict[str, float] = field(default_factory=dict)
    is_best: bool = False


def train_models(
    profile: DatasetProfile,
    log_fn: Callable[[str], None] | None = None,
) -> list[ModelResult]:
    """Train all model types and return results sorted by CV score (desc)."""
    if log_fn is None:
        log_fn = print

    df = profile.df.copy()
    target_col = profile.target_col
    task = profile.target_type
    cv_folds = int(os.getenv("CV_FOLDS", "5"))
    random_state = int(os.getenv("RANDOM_STATE", "42"))
    n_estimators = int(os.getenv("N_ESTIMATORS", "100"))

    X, y, feature_names = _prepare_data(df, target_col, task, profile)

    preprocessor = _build_preprocessor(df, profile.feature_cols)

    models_cfg = _get_model_configs(task, random_state=random_state, n_estimators=n_estimators)

    results: list[ModelResult] = []
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state) if task == "classification" \
        else KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    scoring = "accuracy" if task == "classification" else "r2"
    metric_name = "Accuracy" if task == "classification" else "R²"

    for model_name, estimator in models_cfg:
        log_fn(f"  Training {model_name}...")
        pipe = Pipeline([
            ("preprocessor", preprocessor),
            ("model", estimator),
        ])
        t0 = time.time()
        try:
            scores = cross_val_score(pipe, X, y, cv=cv, scoring=scoring, n_jobs=-1)
            elapsed = time.time() - t0

            # Fit on full data to extract feature importances
            pipe.fit(X, y)
            importances = _extract_importances(pipe, feature_names, profile)

            result = ModelResult(
                name=model_name,
                task=task,
                cv_scores=scores.tolist(),
                cv_mean=float(np.mean(scores)),
                cv_std=float(np.std(scores)),
                metric=metric_name,
                train_time_s=round(elapsed, 2),
                pipeline=pipe,
                feature_names=feature_names,
                feature_importances=importances,
            )
            results.append(result)
            log_fn(
                f"    {model_name}: {metric_name} = {result.cv_mean:.4f} ± {result.cv_std:.4f} "
                f"(trained in {elapsed:.1f}s)"
            )
        except Exception as exc:
            log_fn(f"    {model_name} failed: {exc}")

    # Sort by CV mean score descending; mark best
    results.sort(key=lambda r: r.cv_mean, reverse=True)
    if results:
        results[0].is_best = True

    return results


def _prepare_data(
    df: pd.DataFrame,
    target_col: str,
    task: str,
    profile: DatasetProfile,
) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Split dataframe into feature matrix X and encoded target array y."""
    df = df.dropna(subset=[target_col])
    X = df[profile.feature_cols].copy()
    y_raw = df[target_col].values

    if task == "classification":
        le = LabelEncoder()
        y = le.fit_transform(y_raw.astype(str))
    else:
        y = y_raw.astype(float)

    feature_names = profile.feature_cols
    return X, y, feature_names


def _build_preprocessor(df: pd.DataFrame, feature_cols: list[str]) -> ColumnTransformer:
    """Build a ColumnTransformer that scales numeric and one-hot-encodes categorical features."""
    numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df[feature_cols].select_dtypes(exclude=[np.number]).columns.tolist()

    transformers = []
    if numeric_cols:
        numeric_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("num", numeric_pipe, numeric_cols))
    if categorical_cols:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("cat", cat_pipe, categorical_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def _get_model_configs(
    task: str,
    random_state: int = 42,
    n_estimators: int = 100,
) -> list[tuple[str, object]]:
    """Return list of (name, estimator) pairs for the given task."""
    if task == "classification":
        models = [
            ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=random_state, C=1.0)),
            ("Random Forest", RandomForestClassifier(n_estimators=n_estimators, random_state=random_state, n_jobs=-1)),
        ]
        try:
            from xgboost import XGBClassifier
            models.append(
                ("XGBoost", XGBClassifier(
                    n_estimators=n_estimators, random_state=random_state,
                    eval_metric="logloss", verbosity=0,
                ))
            )
        except ImportError:
            pass
        try:
            from lightgbm import LGBMClassifier
            models.append(
                ("LightGBM", LGBMClassifier(n_estimators=n_estimators, random_state=random_state, verbose=-1))
            )
        except ImportError:
            pass
    else:
        models = [
            ("Ridge Regression", Ridge(alpha=1.0)),
            ("Random Forest", RandomForestRegressor(n_estimators=n_estimators, random_state=random_state, n_jobs=-1)),
        ]
        try:
            from xgboost import XGBRegressor
            models.append(
                ("XGBoost", XGBRegressor(n_estimators=n_estimators, random_state=random_state, verbosity=0))
            )
        except ImportError:
            pass
        try:
            from lightgbm import LGBMRegressor
            models.append(
                ("LightGBM", LGBMRegressor(n_estimators=n_estimators, random_state=random_state, verbose=-1))
            )
        except ImportError:
            pass
    return models


def _extract_importances(
    pipe: Pipeline,
    feature_names: list[str],
    profile: DatasetProfile,
) -> dict[str, float]:
    """Extract and normalise feature importances from a fitted sklearn Pipeline."""
    model = pipe.named_steps["model"]
    preprocessor = pipe.named_steps["preprocessor"]

    # Get transformed feature names
    try:
        transformed_names = _get_transformed_feature_names(preprocessor, profile)
    except Exception:
        transformed_names = feature_names

    importances_raw: np.ndarray | None = None
    if hasattr(model, "feature_importances_"):
        importances_raw = model.feature_importances_
    elif hasattr(model, "coef_"):
        coef = model.coef_
        if coef.ndim > 1:
            importances_raw = np.abs(coef).mean(axis=0)
        else:
            importances_raw = np.abs(coef)

    if importances_raw is None or len(importances_raw) == 0:
        return {}

    # Map back to original feature names (sum contributions)
    orig_importance: dict[str, float] = {col: 0.0 for col in feature_names}
    for i, tname in enumerate(transformed_names):
        if i >= len(importances_raw):
            break
        matched = False
        for orig in feature_names:
            if tname == orig or tname.startswith(f"{orig}_") or tname.startswith(f"num__{orig}"):
                orig_importance[orig] += float(importances_raw[i])
                matched = True
                break
        if not matched:
            # assign to closest original feature
            orig_importance[feature_names[0]] += float(importances_raw[i])

    # Normalize
    total = sum(orig_importance.values())
    if total > 0:
        orig_importance = {k: round(v / total, 4) for k, v in orig_importance.items()}

    # Sort descending
    return dict(sorted(orig_importance.items(), key=lambda x: x[1], reverse=True))


def _get_transformed_feature_names(preprocessor: ColumnTransformer, profile: DatasetProfile) -> list[str]:
    """Return the post-transform feature name list from a fitted ColumnTransformer."""
    names = []
    for name, transformer, cols in preprocessor.transformers_:
        if name == "remainder":
            continue
        if hasattr(transformer, "get_feature_names_out"):
            try:
                out_names = transformer.get_feature_names_out(cols)
                names.extend(out_names.tolist())
            except Exception:
                names.extend(cols if isinstance(cols, list) else [cols])
        else:
            names.extend(cols if isinstance(cols, list) else [cols])
    return names
