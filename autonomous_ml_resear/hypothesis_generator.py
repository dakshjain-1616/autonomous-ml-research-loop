"""Hypothesis generator: uses Anthropic Claude (or mock) to produce research hypotheses."""

from __future__ import annotations

import os
from dataclasses import dataclass

from .dataset_profiler import DatasetProfile, format_profile_summary


@dataclass
class Hypothesis:
    id: int
    statement: str
    rationale: str
    testable_prediction: str
    # Filled in by results_analyzer after training
    verdict: str = ""       # "SUPPORTED", "REFUTED", "PARTIALLY SUPPORTED"
    evidence: str = ""


def generate_hypotheses(profile: DatasetProfile, max_hypotheses: int = 5) -> list[Hypothesis]:
    """Generate research hypotheses using Claude or mock mode."""
    api_key = os.getenv("ANTHROPIC_API_KEY", "")
    if not api_key:
        return _mock_hypotheses(profile, max_hypotheses)
    return _llm_hypotheses(profile, max_hypotheses, api_key)


def _llm_hypotheses(profile: DatasetProfile, max_hypotheses: int, api_key: str) -> list[Hypothesis]:
    import anthropic

    model = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-6")
    max_tokens = int(os.getenv("MAX_TOKENS", "2048"))
    client = anthropic.Anthropic(api_key=api_key)

    summary = format_profile_summary(profile)
    features_desc = []
    for col, stats in profile.numeric_stats.items():
        features_desc.append(
            f"  - {col}: mean={stats['mean']}, std={stats['std']}, range=[{stats['min']}, {stats['max']}]"
        )
    for col, stats in profile.categorical_stats.items():
        features_desc.append(f"  - {col}: {stats['n_unique']} unique values")
    features_str = "\n".join(features_desc)

    class_info = ""
    if profile.target_type == "classification":
        class_info = f"Class distribution: {profile.class_distribution}"

    prompt = f"""You are an expert data scientist analyzing a dataset to generate testable ML research hypotheses.

Dataset Profile:
{summary}

Feature details:
{features_str}
{class_info}

Problem Statement: {profile.problem_statement}

Generate exactly {max_hypotheses} distinct, testable hypotheses about this dataset and the prediction problem.
Each hypothesis should be grounded in the data characteristics and make a specific, verifiable prediction.

Format your response as a numbered list. For each hypothesis use EXACTLY this structure:

HYPOTHESIS N:
Statement: [clear, specific claim about the data or model behavior]
Rationale: [why this is plausible based on the data]
Testable Prediction: [what metric/outcome would confirm or refute this]

---"""

    message = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    text = message.content[0].text
    return _parse_hypotheses(text, max_hypotheses)


def _parse_hypotheses(text: str, max_hypotheses: int) -> list[Hypothesis]:
    """Parse structured LLM output text into a list of Hypothesis objects."""
    hypotheses = []
    blocks = text.split("HYPOTHESIS")
    for block in blocks[1:]:  # skip preamble
        lines = block.strip().splitlines()
        statement = rationale = prediction = ""
        for line in lines:
            line = line.strip()
            if line.lower().startswith("statement:"):
                statement = line.split(":", 1)[1].strip()
            elif line.lower().startswith("rationale:"):
                rationale = line.split(":", 1)[1].strip()
            elif line.lower().startswith("testable prediction:"):
                prediction = line.split(":", 1)[1].strip()
        if statement:
            hypotheses.append(
                Hypothesis(
                    id=len(hypotheses) + 1,
                    statement=statement,
                    rationale=rationale,
                    testable_prediction=prediction,
                )
            )
        if len(hypotheses) >= max_hypotheses:
            break

    # Fallback if parsing fails
    if not hypotheses:
        hypotheses = _mock_hypotheses_list(max_hypotheses)
    return hypotheses


def _mock_hypotheses(profile: DatasetProfile, max_hypotheses: int) -> list[Hypothesis]:
    """Generate dataset-aware mock hypotheses without calling any external API."""
    target = profile.target_col
    features = profile.feature_cols
    task = profile.target_type

    candidates = []

    if task == "classification":
        candidates = [
            Hypothesis(
                id=1,
                statement=f"Numeric features will be the strongest predictors of {target}, "
                          f"outperforming categorical features in discriminating between classes.",
                rationale="Numeric features carry continuous information that decision boundaries "
                          "can exploit more directly than one-hot-encoded categoricals.",
                testable_prediction="Feature importance scores for numeric features will collectively "
                                    "exceed those of categorical features by ≥20%.",
            ),
            Hypothesis(
                id=2,
                statement=f"Ensemble methods (Random Forest, XGBoost, LightGBM) will achieve "
                          f"significantly higher accuracy than linear models (Logistic Regression) on {target}.",
                rationale="If the decision boundary between classes is non-linear, tree ensembles "
                          "capture interactions automatically while logistic regression cannot.",
                testable_prediction="Best ensemble CV accuracy exceeds Logistic Regression CV accuracy by ≥5%.",
            ),
            Hypothesis(
                id=3,
                statement=f"The dataset is separable enough that a well-tuned model achieves >80% accuracy "
                          f"on {target} without feature engineering.",
                rationale="Standard benchmark datasets typically exhibit strong signal-to-noise ratios "
                          "in their raw features.",
                testable_prediction="At least one model achieves cross-validated accuracy ≥80%.",
            ),
            Hypothesis(
                id=4,
                statement=f"Missing value imputation strategy will not meaningfully impact model performance "
                          f"if missingness is <10% of any feature.",
                rationale="Small amounts of missingness rarely carry predictive signal and median/mean "
                          "imputation introduces minimal bias.",
                testable_prediction="Accuracy difference between mean-imputed and median-imputed pipelines "
                                    "is <2% absolute.",
            ),
            Hypothesis(
                id=5,
                statement=f"The top-3 features by importance will account for ≥60% of cumulative "
                          f"feature importance in tree-based models predicting {target}.",
                rationale="Many real-world classification problems exhibit sparse feature relevance — "
                          "a few features drive most of the predictive signal.",
                testable_prediction="Sum of top-3 feature importances ≥0.60 in Random Forest or XGBoost.",
            ),
        ]
    else:
        candidates = [
            Hypothesis(
                id=1,
                statement=f"Gradient boosting models will outperform linear regression on {target} "
                          f"due to non-linear feature interactions.",
                rationale="Regression targets in real datasets often have complex, non-linear relationships "
                          "with predictors that boosting algorithms can capture.",
                testable_prediction="XGBoost or LightGBM RMSE is ≥10% lower than Ridge Regression RMSE.",
            ),
            Hypothesis(
                id=2,
                statement=f"Feature scaling will improve linear model performance but have negligible "
                          f"effect on tree-based models for predicting {target}.",
                rationale="Linear models are sensitive to feature scale; tree-based models are invariant "
                          "to monotone transformations.",
                testable_prediction="Linear model score with StandardScaler ≥5% better than without; "
                                    "Random Forest score changes <1%.",
            ),
            Hypothesis(
                id=3,
                statement=f"Removing features with >20% missing values will not degrade model performance "
                          f"on {target}.",
                rationale="Highly incomplete features add noise during imputation and often carry "
                          "redundant information.",
                testable_prediction="Model trained without high-missingness features achieves ≥95% "
                                    "of full-feature model R².",
            ),
            Hypothesis(
                id=4,
                statement=f"Cross-validation variance will be low (<5% std/mean ratio) indicating "
                          f"the dataset has sufficient samples for stable generalization.",
                rationale="With adequate sample size relative to feature count, CV fold results "
                          "should be consistent.",
                testable_prediction="CV score std / CV score mean < 0.05 for best model.",
            ),
            Hypothesis(
                id=5,
                statement=f"A small subset of features (top-5 by importance) will explain "
                          f"≥70% of model predictions for {target}.",
                rationale="Real-world regression problems often have dominant features; identifying "
                          "them enables simpler, more interpretable models.",
                testable_prediction="Retrained model using only top-5 features achieves ≥90% of "
                                    "full-feature model performance.",
            ),
        ]

    return candidates[:max_hypotheses]


def _mock_hypotheses_list(n: int) -> list[Hypothesis]:
    """Return a minimal fallback hypothesis list when LLM parsing fails entirely."""
    return [
        Hypothesis(
            id=i + 1,
            statement=f"Hypothesis {i + 1}: The model will demonstrate meaningful predictive performance.",
            rationale="Based on standard ML benchmarks.",
            testable_prediction="CV accuracy or R² exceeds naive baseline.",
        )
        for i in range(n)
    ]
