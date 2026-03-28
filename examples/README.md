# Examples

Runnable scripts demonstrating different features of the Autonomous ML Research Loop.
Each script can be run from any directory — the `sys.path.insert` at the top resolves the project root automatically.

## Quick start

```bash
# From the project root
python examples/01_quick_start.py
```

No API key or extra setup needed — all examples run in mock mode by default.

## Scripts

| Script | What it demonstrates |
|--------|----------------------|
| [`01_quick_start.py`](01_quick_start.py) | Minimal end-to-end run on the bundled Iris dataset in ~15 lines; prints best model and report path |
| [`02_advanced_usage.py`](02_advanced_usage.py) | Calls each pipeline stage individually; inspects hypothesis verdicts and feature importance ranks on a synthetic dataset |
| [`03_custom_config.py`](03_custom_config.py) | Configures `CV_FOLDS`, `N_ESTIMATORS`, `RANDOM_STATE`, `MAX_HYPOTHESES`, and `OUTPUT_DIR` via environment variables before running |
| [`04_full_pipeline.py`](04_full_pipeline.py) | Full showcase: classification run, regression run, and streaming-generator demo side by side |

## Using your own dataset

Pass any CSV file path and target column to `MLResearchPipeline`:

```python
from pipeline import MLResearchPipeline

pipe = MLResearchPipeline(
    csv_path="path/to/your.csv",
    target_col="my_target",
    problem_statement="Predict customer churn from account features.",
)
results = pipe.run()
```

Set `ANTHROPIC_API_KEY` in your environment (or `.env` file) to switch from mock hypotheses to LLM-generated ones via Claude.
