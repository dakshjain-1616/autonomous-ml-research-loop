"""04_full_pipeline.py — End-to-end workflow showcasing every stage of the pipeline.

Demonstrates:
  - Dataset profiling with format_profile_summary
  - Hypothesis generation (mock mode, no API key required)
  - Model training across classification and regression tasks
  - Hypothesis validation and insight generation
  - Markdown + PDF report generation with embedded charts
  - Streaming log via run_streaming() generator

Run from any directory:
    python examples/04_full_pipeline.py
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from pathlib import Path
import pandas as pd
from sklearn.datasets import load_iris, make_regression

from autonomous_ml_resear import (
    profile_dataset,
    format_profile_summary,
    generate_hypotheses,
    train_models,
    analyze_results,
    write_markdown_report,
    write_pdf_report,
    create_model_comparison_chart,
    create_feature_importance_chart,
)

DIVIDER = "─" * 60


def run_classification_demo(csv_path: str, out_dir: str) -> None:
    print(f"\n{DIVIDER}")
    print("PART 1: Classification — Iris species prediction")
    print(DIVIDER)

    profile = profile_dataset(csv_path, "species", "Classify iris flower species.")
    print(format_profile_summary(profile))

    hypotheses = generate_hypotheses(profile, max_hypotheses=5)
    print(f"\nGenerated {len(hypotheses)} hypotheses:")
    for h in hypotheses:
        print(f"  H{h.id}: {h.statement[:75]}...")

    print("\nTraining models...")
    models = train_models(profile, log_fn=lambda m: print(f"  {m}"))
    analysis = analyze_results(models, hypotheses, profile)

    out = Path(out_dir) / "classification"
    out.mkdir(parents=True, exist_ok=True)
    md_path = str(out / "report.md")
    pdf_path = str(out / "report.pdf")
    chart_m = str(out / "chart_models.png")
    chart_f = str(out / "chart_features.png")

    md_content = write_markdown_report(analysis, profile, md_path)
    create_model_comparison_chart(analysis, chart_m)
    create_feature_importance_chart(analysis, chart_f)
    write_pdf_report(analysis, profile, md_content, pdf_path,
                     chart_model_path=chart_m, chart_feat_path=chart_f)

    _print_summary(analysis)
    print(f"\nOutputs → {out}/")


def run_regression_demo(out_dir: str) -> None:
    print(f"\n{DIVIDER}")
    print("PART 2: Regression — synthetic numeric target")
    print(DIVIDER)

    X, y = make_regression(n_samples=300, n_features=8, noise=15.0, random_state=42)
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(8)])
    df["value"] = y

    out = Path(out_dir) / "regression"
    out.mkdir(parents=True, exist_ok=True)
    csv_path = str(out / "synthetic.csv")
    df.to_csv(csv_path, index=False)

    profile = profile_dataset(csv_path, "value", "Predict a continuous target from 8 numeric features.")
    print(format_profile_summary(profile))

    hypotheses = generate_hypotheses(profile, max_hypotheses=3)
    print(f"\nGenerated {len(hypotheses)} hypotheses.")

    models = train_models(profile, log_fn=lambda m: print(f"  {m}"))
    analysis = analyze_results(models, hypotheses, profile)

    md_path = str(out / "report.md")
    write_markdown_report(analysis, profile, md_path)
    create_model_comparison_chart(analysis, str(out / "chart_models.png"))

    _print_summary(analysis)
    print(f"\nOutputs → {out}/")


def run_streaming_demo(csv_path: str, out_dir: str) -> None:
    print(f"\n{DIVIDER}")
    print("PART 3: Streaming generator (real-time progress)")
    print(DIVIDER)

    from pipeline import MLResearchPipeline

    pipe = MLResearchPipeline(
        csv_path=csv_path,
        target_col="species",
        problem_statement="Iris classification via streaming pipeline.",
        output_dir=str(Path(out_dir) / "streaming"),
    )

    for chunk in pipe.run_streaming():
        last_line = chunk.strip().splitlines()[-1] if chunk.strip() else ""
        if last_line:
            print(f"  >> {last_line}")


def _print_summary(analysis) -> None:
    best = analysis.best_model
    print(f"\n  Best model : {best.name}  ({best.metric} = {best.cv_mean:.4f} ± {best.cv_std:.4f})")
    supported = sum(1 for h in analysis.hypotheses if h.verdict == "SUPPORTED")
    partial = sum(1 for h in analysis.hypotheses if h.verdict == "PARTIALLY SUPPORTED")
    refuted = sum(1 for h in analysis.hypotheses if h.verdict == "REFUTED")
    print(f"  Hypotheses : {supported} supported / {partial} partial / {refuted} refuted")
    if analysis.top_features:
        top = analysis.top_features[0]
        print(f"  Top feature: '{top[0]}' ({top[1]:.2%})")


if __name__ == "__main__":
    from sklearn.datasets import load_iris
    import pandas as pd

    Path("outputs").mkdir(exist_ok=True)
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    df["species"] = df["target"].map(dict(enumerate(iris.target_names)))
    df = df.drop(columns=["target"])
    iris_csv = "outputs/iris_full_pipeline.csv"
    df.to_csv(iris_csv, index=False)

    out_dir = "outputs/full_pipeline"

    run_classification_demo(iris_csv, out_dir)
    run_regression_demo(out_dir)
    run_streaming_demo(iris_csv, out_dir)

    print(f"\n{'═' * 60}")
    print("All pipeline demos complete.")
    print(f"{'═' * 60}")
