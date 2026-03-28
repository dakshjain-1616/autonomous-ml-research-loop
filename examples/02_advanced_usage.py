"""02_advanced_usage.py — Advanced usage: custom dataset, selective model inspection,
feature importance analysis, and hypothesis verdict summary.

Run from any directory:
    python examples/02_advanced_usage.py
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from sklearn.datasets import load_iris, make_classification
import pandas as pd
import numpy as np
from pathlib import Path

from autonomous_ml_resear import (
    profile_dataset,
    format_profile_summary,
    generate_hypotheses,
    train_models,
    analyze_results,
    write_markdown_report,
    create_model_comparison_chart,
    create_feature_importance_chart,
)

# Generate a synthetic multi-class classification dataset
X, y = make_classification(
    n_samples=500, n_features=10, n_informative=6,
    n_classes=3, n_clusters_per_class=1, random_state=42,
)
feature_names = [f"feature_{i:02d}" for i in range(10)]
df = pd.DataFrame(X, columns=feature_names)
df["target"] = ["class_A" if v == 0 else "class_B" if v == 1 else "class_C" for v in y]

Path("outputs").mkdir(exist_ok=True)
csv_path = "outputs/synthetic_advanced.csv"
df.to_csv(csv_path, index=False)

# --- Step 1: Profile ---
print("Profiling dataset...")
profile = profile_dataset(csv_path, "target", "Classify synthetic 3-class data.")
print(format_profile_summary(profile))

# --- Step 2: Hypotheses ---
print("\nGenerating hypotheses (mock mode)...")
hypotheses = generate_hypotheses(profile, max_hypotheses=5)
for h in hypotheses:
    print(f"  H{h.id}: {h.statement[:80]}...")

# --- Step 3: Train ---
print("\nTraining models...")
models = train_models(profile, log_fn=print)

# --- Step 4: Analyze ---
analysis = analyze_results(models, hypotheses, profile)

# --- Step 5: Report ---
out = Path("outputs/advanced")
out.mkdir(parents=True, exist_ok=True)
md_path = str(out / "report.md")
write_markdown_report(analysis, profile, md_path)
create_model_comparison_chart(analysis, str(out / "chart_models.png"))
create_feature_importance_chart(analysis, str(out / "chart_features.png"))

# Show hypothesis verdicts
print("\n── Hypothesis Verdicts ──")
for h in analysis.hypotheses:
    icon = {"SUPPORTED": "✓", "REFUTED": "✗", "PARTIALLY SUPPORTED": "~"}.get(h.verdict, "?")
    print(f"  {icon} H{h.id} [{h.verdict}]: {h.evidence[:80]}")

# Show top features
print("\n── Top Features ──")
for rank, (feat, imp) in enumerate(analysis.top_features[:5], 1):
    bar = "█" * int(imp * 40)
    print(f"  {rank}. {feat:<15} {imp:.4f}  {bar}")

print(f"\nReports saved to: {out}/")
