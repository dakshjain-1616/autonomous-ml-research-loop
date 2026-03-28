"""One-shot script to generate demo outputs — called by demo.py internally."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

os.chdir(os.path.dirname(os.path.abspath(__file__)))

from sklearn.datasets import load_iris
import pandas as pd
from pathlib import Path

Path("outputs").mkdir(exist_ok=True)
iris = load_iris(as_frame=True)
df = iris.frame.copy()
df["species"] = df["target"].map(dict(enumerate(iris.target_names)))
df = df.drop(columns=["target"])
df.to_csv("outputs/iris.csv", index=False)
print("Saved outputs/iris.csv")

from pipeline import MLResearchPipeline

pipe = MLResearchPipeline(
    csv_path="outputs/iris.csv",
    target_col="species",
    problem_statement="Classify iris flower species (setosa, versicolor, virginica) based on sepal and petal measurements.",
    output_dir="outputs",
)
pipe.run(log_fn=print)
print("DONE")
