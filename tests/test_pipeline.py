"""
Pytest suite for the Autonomous ML Research Loop.

Tests cover:
  - CSV file path acceptance
  - Hypothesis generation (≥3)
  - Model training (≥3 types including LogReg, RF, XGBoost)
  - Report content (hypothesis section, comparison table, best model, feature importance, conclusions)
  - Output files existence after demo run
  - Gradio UI import and structure
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).parent.parent))


# ─────────────────────────────────────────────────────────────────────────────
#  Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def iris_csv(tmp_path_factory) -> str:
    """Create a temporary Iris CSV file."""
    from sklearn.datasets import load_iris

    tmp = tmp_path_factory.mktemp("data")
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    df["species"] = df["target"].map(dict(enumerate(iris.target_names)))
    df = df.drop(columns=["target"])
    path = str(tmp / "iris.csv")
    df.to_csv(path, index=False)
    return path


@pytest.fixture(scope="session")
def regression_csv(tmp_path_factory) -> str:
    """Create a temporary regression CSV (Boston-style synthetic data)."""
    from sklearn.datasets import make_regression

    tmp = tmp_path_factory.mktemp("data")
    X, y = make_regression(n_samples=200, n_features=8, noise=10.0, random_state=42)
    cols = [f"feature_{i}" for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=cols)
    df["target"] = y
    path = str(tmp / "regression.csv")
    df.to_csv(path, index=False)
    return path


@pytest.fixture(scope="session")
def iris_profile(iris_csv):
    from autonomous_ml_resear import profile_dataset
    return profile_dataset(iris_csv, "species", "Classify iris flower species.")


@pytest.fixture(scope="session")
def iris_hypotheses(iris_profile):
    from autonomous_ml_resear import generate_hypotheses
    # Always use mock mode in tests (no API key)
    orig = os.environ.pop("ANTHROPIC_API_KEY", None)
    try:
        return generate_hypotheses(iris_profile, max_hypotheses=5)
    finally:
        if orig:
            os.environ["ANTHROPIC_API_KEY"] = orig


@pytest.fixture(scope="session")
def iris_models(iris_profile):
    from autonomous_ml_resear import train_models
    return train_models(iris_profile, log_fn=lambda m: None)


@pytest.fixture(scope="session")
def iris_analysis(iris_models, iris_hypotheses, iris_profile):
    from autonomous_ml_resear import analyze_results
    return analyze_results(iris_models, iris_hypotheses, iris_profile)


@pytest.fixture(scope="session")
def full_pipeline_output(tmp_path_factory, iris_csv):
    """Run the full pipeline end-to-end and return artifact paths."""
    tmp = tmp_path_factory.mktemp("outputs")
    from pipeline import MLResearchPipeline

    pipe = MLResearchPipeline(
        csv_path=iris_csv,
        target_col="species",
        problem_statement="Classify iris flower species.",
        output_dir=str(tmp),
    )
    return pipe.run(log_fn=lambda m: None)


# ─────────────────────────────────────────────────────────────────────────────
#  1. CSV acceptance tests
# ─────────────────────────────────────────────────────────────────────────────

class TestCSVAcceptance:
    def test_profile_from_file_path(self, iris_csv):
        """Pipeline accepts a file path string."""
        from autonomous_ml_resear import profile_dataset
        profile = profile_dataset(iris_csv, "species", "Test problem")
        assert profile is not None

    def test_profile_shape(self, iris_profile):
        assert iris_profile.shape[0] == 150
        assert iris_profile.shape[1] == 5  # 4 features + species

    def test_target_column_detected(self, iris_profile):
        assert iris_profile.target_col == "species"

    def test_feature_cols_excludes_target(self, iris_profile):
        assert "species" not in iris_profile.feature_cols
        assert len(iris_profile.feature_cols) == 4

    def test_invalid_target_raises(self, iris_csv):
        from autonomous_ml_resear import profile_dataset
        with pytest.raises(ValueError, match="not found"):
            profile_dataset(iris_csv, "nonexistent_column", "Test")

    def test_regression_csv_accepted(self, regression_csv):
        from autonomous_ml_resear import profile_dataset
        profile = profile_dataset(regression_csv, "target", "Predict target value.")
        assert profile.target_type == "regression"

    def test_dataset_profile_summary_string(self, iris_profile):
        from autonomous_ml_resear import format_profile_summary
        summary = format_profile_summary(iris_profile)
        assert "150" in summary
        assert "species" in summary


# ─────────────────────────────────────────────────────────────────────────────
#  2. Hypothesis generation tests
# ─────────────────────────────────────────────────────────────────────────────

class TestHypothesisGeneration:
    def test_generates_at_least_three(self, iris_hypotheses):
        assert len(iris_hypotheses) >= 3

    def test_all_have_statements(self, iris_hypotheses):
        for h in iris_hypotheses:
            assert h.statement, f"Hypothesis {h.id} missing statement"

    def test_all_have_rationale(self, iris_hypotheses):
        for h in iris_hypotheses:
            assert h.rationale, f"Hypothesis {h.id} missing rationale"

    def test_all_have_predictions(self, iris_hypotheses):
        for h in iris_hypotheses:
            assert h.testable_prediction, f"Hypothesis {h.id} missing prediction"

    def test_hypotheses_have_unique_ids(self, iris_hypotheses):
        ids = [h.id for h in iris_hypotheses]
        assert len(ids) == len(set(ids))

    def test_max_hypotheses_respected(self, iris_profile):
        from autonomous_ml_resear import generate_hypotheses
        hyps = generate_hypotheses(iris_profile, max_hypotheses=3)
        assert len(hyps) <= 3

    def test_mock_mode_no_api_key(self, iris_profile):
        """Mock mode works without API key."""
        from autonomous_ml_resear import generate_hypotheses
        orig = os.environ.pop("ANTHROPIC_API_KEY", None)
        try:
            hyps = generate_hypotheses(iris_profile, max_hypotheses=5)
            assert len(hyps) >= 3
        finally:
            if orig:
                os.environ["ANTHROPIC_API_KEY"] = orig


# ─────────────────────────────────────────────────────────────────────────────
#  3. Model training tests
# ─────────────────────────────────────────────────────────────────────────────

class TestModelTraining:
    def test_trains_at_least_three_models(self, iris_models):
        assert len(iris_models) >= 3

    def test_logistic_regression_included(self, iris_models):
        names = [m.name for m in iris_models]
        assert "Logistic Regression" in names

    def test_random_forest_included(self, iris_models):
        names = [m.name for m in iris_models]
        assert "Random Forest" in names

    def test_xgboost_included(self, iris_models):
        names = [m.name for m in iris_models]
        assert "XGBoost" in names

    def test_all_models_have_cv_scores(self, iris_models):
        for m in iris_models:
            assert len(m.cv_scores) >= 3
            assert 0.0 <= m.cv_mean <= 1.0

    def test_all_models_have_train_time(self, iris_models):
        for m in iris_models:
            assert m.train_time_s >= 0

    def test_best_model_marked(self, iris_models):
        best_count = sum(1 for m in iris_models if m.is_best)
        assert best_count == 1

    def test_models_sorted_by_score_desc(self, iris_models):
        scores = [m.cv_mean for m in iris_models]
        assert scores == sorted(scores, reverse=True)

    def test_iris_accuracy_above_baseline(self, iris_models):
        """Iris is easy — best model should beat >80% accuracy."""
        best = next(m for m in iris_models if m.is_best)
        assert best.cv_mean >= 0.80, f"Expected ≥0.80, got {best.cv_mean}"

    def test_feature_importances_present(self, iris_models):
        """At least one model should provide feature importances."""
        models_with_imp = [m for m in iris_models if m.feature_importances]
        assert len(models_with_imp) >= 1

    def test_regression_training(self, regression_csv):
        from autonomous_ml_resear import profile_dataset, train_models

        profile = profile_dataset(regression_csv, "target", "Predict target.")
        assert profile.target_type == "regression"
        models = train_models(profile, log_fn=lambda m: None)
        assert len(models) >= 3
        best = next(m for m in models if m.is_best)
        assert best.cv_mean > 0, "R² should be positive for synthetic regression"


# ─────────────────────────────────────────────────────────────────────────────
#  4. Report content tests
# ─────────────────────────────────────────────────────────────────────────────

class TestReportContent:
    def test_hypotheses_section_present(self, iris_analysis):
        assert len(iris_analysis.hypotheses) >= 3

    def test_model_comparison_table_present(self, iris_analysis):
        assert len(iris_analysis.model_comparison) >= 3

    def test_best_model_identified(self, iris_analysis):
        assert iris_analysis.best_model is not None
        assert iris_analysis.best_model.is_best

    def test_feature_importance_present(self, iris_analysis):
        assert len(iris_analysis.top_features) > 0

    def test_feature_importance_sums_to_one(self, iris_analysis):
        total = sum(v for _, v in iris_analysis.top_features)
        assert abs(total - 1.0) < 0.05, f"Importance sum should be ~1.0, got {total}"

    def test_insights_present(self, iris_analysis):
        assert len(iris_analysis.insights) >= 3

    def test_all_hypotheses_have_verdicts(self, iris_analysis):
        valid_verdicts = {"SUPPORTED", "REFUTED", "PARTIALLY SUPPORTED"}
        for h in iris_analysis.hypotheses:
            assert h.verdict in valid_verdicts, f"H{h.id} has invalid verdict: {h.verdict}"
            assert h.evidence, f"H{h.id} missing evidence"

    def test_baseline_score_computed(self, iris_analysis):
        assert 0.0 < iris_analysis.baseline_score <= 1.0

    def test_markdown_report_has_sections(self, iris_analysis, iris_profile, tmp_path):
        from autonomous_ml_resear import write_markdown_report
        md_path = str(tmp_path / "test_report.md")
        content = write_markdown_report(iris_analysis, iris_profile, md_path)

        assert "## 1. Dataset Profile" in content
        assert "## 2. Research Hypotheses" in content
        assert "## 3. Model Comparison" in content
        assert "## 4. Best Model" in content
        assert "## 5. Feature Importance" in content
        assert "## 6. Key Insights" in content
        assert "## 7. Conclusions" in content

    def test_markdown_has_hypothesis_verdicts(self, iris_analysis, iris_profile, tmp_path):
        from autonomous_ml_resear import write_markdown_report
        md_path = str(tmp_path / "test_report_v.md")
        content = write_markdown_report(iris_analysis, iris_profile, md_path)
        assert "SUPPORTED" in content or "REFUTED" in content or "PARTIALLY SUPPORTED" in content


# ─────────────────────────────────────────────────────────────────────────────
#  5. Output file existence tests
# ─────────────────────────────────────────────────────────────────────────────

class TestOutputFiles:
    def test_report_md_exists(self, full_pipeline_output):
        path = full_pipeline_output["report_md"]
        assert Path(path).exists(), f"MD report not found: {path}"

    def test_report_md_nonempty(self, full_pipeline_output):
        path = full_pipeline_output["report_md"]
        assert Path(path).stat().st_size > 500

    def test_report_pdf_exists(self, full_pipeline_output):
        path = full_pipeline_output["report_pdf"]
        assert Path(path).exists(), f"PDF report not found: {path}"

    def test_report_pdf_nonempty(self, full_pipeline_output):
        path = full_pipeline_output["report_pdf"]
        assert Path(path).stat().st_size > 1000

    def test_model_chart_exists(self, full_pipeline_output):
        path = full_pipeline_output["chart_models"]
        assert Path(path).exists(), f"Model chart not found: {path}"

    def test_feature_chart_exists(self, full_pipeline_output):
        path = full_pipeline_output["chart_features"]
        assert Path(path).exists(), f"Feature chart not found: {path}"

    def test_pdf_is_valid_pdf(self, full_pipeline_output):
        path = full_pipeline_output["report_pdf"]
        with open(path, "rb") as f:
            header = f.read(5)
        assert header == b"%PDF-", "File does not start with PDF header"


# ─────────────────────────────────────────────────────────────────────────────
#  6. Gradio UI tests
# ─────────────────────────────────────────────────────────────────────────────

class TestGradioUI:
    def test_app_imports(self):
        """Gradio app module imports without error."""
        import app as app_module
        assert hasattr(app_module, "build_ui")

    def test_build_ui_returns_blocks(self):
        """build_ui() returns a gr.Blocks instance."""
        import gradio as gr
        from app import build_ui
        ui = build_ui()
        assert isinstance(ui, gr.Blocks)

    def test_pipeline_runner_function_exists(self):
        from app import run_pipeline_streaming
        assert callable(run_pipeline_streaming)

    def test_helper_functions_exist(self):
        from app import _get_csv_columns, _get_example_problem
        assert callable(_get_csv_columns)
        assert callable(_get_example_problem)

    def test_get_example_problem(self):
        from app import _get_example_problem
        result = _get_example_problem("species")
        assert "species" in result
        assert len(result) > 0

    def test_get_csv_columns(self, iris_csv):
        """_get_csv_columns reads columns from CSV file."""

        class FakeFile:
            name = iris_csv

        from app import _get_csv_columns
        cols = _get_csv_columns(FakeFile())
        assert "species" in cols
        assert len(cols) == 5
