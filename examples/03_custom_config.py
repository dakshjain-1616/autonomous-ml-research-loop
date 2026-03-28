"""03_custom_config.py — Shows how to customise pipeline behaviour via environment
variables and direct constructor arguments.

Demonstrates:
  - Overriding CV_FOLDS, N_ESTIMATORS, RANDOM_STATE via os.environ
  - Controlling hypothesis count via MAX_HYPOTHESES
  - Pointing OUTPUT_DIR to a custom location
  - Reading settings back to confirm they are applied

Run from any directory:
    python examples/03_custom_config.py
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

# ── Apply custom config via environment variables BEFORE importing pipeline ──
os.environ.setdefault("CV_FOLDS", "3")          # faster: 3-fold instead of 5
os.environ.setdefault("N_ESTIMATORS", "50")      # smaller forests for speed
os.environ.setdefault("RANDOM_STATE", "0")       # different seed
os.environ.setdefault("MAX_HYPOTHESES", "3")     # fewer hypotheses
os.environ.setdefault("OUTPUT_DIR", "outputs/custom_config")

from sklearn.datasets import load_iris
import pandas as pd
from pathlib import Path
from pipeline import MLResearchPipeline

# Prepare dataset
iris = load_iris(as_frame=True)
df = iris.frame.copy()
df["species"] = df["target"].map(dict(enumerate(iris.target_names)))
df = df.drop(columns=["target"])
Path("outputs").mkdir(exist_ok=True)
csv_path = "outputs/iris_config_demo.csv"
df.to_csv(csv_path, index=False)

print("Active configuration:")
for key in ("CV_FOLDS", "N_ESTIMATORS", "RANDOM_STATE", "MAX_HYPOTHESES", "OUTPUT_DIR"):
    print(f"  {key} = {os.environ.get(key)}")

print("\nRunning pipeline with custom config...")
pipe = MLResearchPipeline(
    csv_path=csv_path,
    target_col="species",
    problem_statement="Classify iris species with a custom configuration.",
    output_dir=os.environ["OUTPUT_DIR"],
)
results = pipe.run()

best = results["analysis"].best_model
print(f"\nBest model : {best.name}")
print(f"CV folds   : {len(best.cv_scores)}  (configured: {os.environ['CV_FOLDS']})")
print(f"CV accuracy: {best.cv_mean:.4f} ± {best.cv_std:.4f}")
print(f"Report     : {results['report_md']}")
