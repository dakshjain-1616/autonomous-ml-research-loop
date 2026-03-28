"""01_quick_start.py — Minimal working example using the bundled Iris dataset.

Run from any directory:
    python examples/01_quick_start.py
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from sklearn.datasets import load_iris
import pandas as pd
from pathlib import Path

# Export Iris dataset to a temp CSV
iris = load_iris(as_frame=True)
df = iris.frame.copy()
df["species"] = df["target"].map(dict(enumerate(iris.target_names)))
df = df.drop(columns=["target"])
Path("outputs").mkdir(exist_ok=True)
csv_path = "outputs/iris_quickstart.csv"
df.to_csv(csv_path, index=False)

# Run the pipeline
from pipeline import MLResearchPipeline

pipe = MLResearchPipeline(
    csv_path=csv_path,
    target_col="species",
    problem_statement="Classify iris flower species based on petal and sepal measurements.",
    output_dir="outputs/quickstart",
)
results = pipe.run()

print(f"\nBest model : {results['analysis'].best_model.name}")
print(f"CV accuracy: {results['analysis'].best_model.cv_mean:.4f}")
print(f"Report     : {results['report_md']}")
