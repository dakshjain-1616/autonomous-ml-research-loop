"""
Demo script: runs the full ML Research Pipeline on the Iris dataset.

Works without any API keys (mock mode auto-detected).
Saves real outputs to the outputs/ directory.

Usage:
    python demo.py
    python demo.py --dataset path/to/your.csv --target column_name
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def get_iris_csv(path: str = "outputs/iris.csv") -> str:
    """Export sklearn Iris dataset to CSV and return path."""
    from sklearn.datasets import load_iris
    import pandas as pd

    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    # Rename target to human-readable labels
    df["species"] = df["target"].map(dict(enumerate(iris.target_names)))
    df = df.drop(columns=["target"])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Autonomous ML Research Loop Demo")
    parser.add_argument("--dataset", default="", help="Path to CSV file (default: bundled Iris)")
    parser.add_argument("--target", default="", help="Target column name (default: 'species')")
    parser.add_argument("--problem", default="", help="Problem statement")
    parser.add_argument("--output-dir", default=os.getenv("OUTPUT_DIR", "outputs"))
    args = parser.parse_args()

    from rich.console import Console
    from rich.panel import Panel
    from rich.text import Text

    console = Console()

    console.print(Panel(
        Text("Autonomous ML Research Loop", style="bold cyan", justify="center"),
        subtitle="NEO — Autonomous AI Software Engineer",
        border_style="cyan",
    ))

    api_key = os.getenv("ANTHROPIC_API_KEY", "")
    mode = "[yellow]MOCK MODE[/yellow] (no ANTHROPIC_API_KEY — using pre-generated hypotheses)"
    if api_key:
        model = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-6")
        mode = f"[green]LLM MODE[/green] (Claude: {model})"
    console.print(f"Mode: {mode}\n")

    # Resolve dataset
    if args.dataset:
        csv_path = args.dataset
        target_col = args.target or _guess_target(csv_path)
        problem = args.problem or f"Predict '{target_col}' from the provided features."
    else:
        console.print("[dim]No dataset specified — using bundled Iris dataset[/dim]")
        csv_path = get_iris_csv(str(Path(args.output_dir) / "iris.csv"))
        target_col = args.target or "species"
        problem = args.problem or (
            "Classify iris flower species (setosa, versicolor, virginica) "
            "based on sepal and petal measurements."
        )

    console.print(f"Dataset: [bold]{csv_path}[/bold]")
    console.print(f"Target:  [bold]{target_col}[/bold]")
    console.print(f"Problem: [italic]{problem}[/italic]\n")

    # Run pipeline
    from pipeline import MLResearchPipeline

    pipe = MLResearchPipeline(
        csv_path=csv_path,
        target_col=target_col,
        problem_statement=problem,
        output_dir=args.output_dir,
    )

    def rich_log(msg: str) -> None:
        style = "bold green" if msg.startswith("✓") else "dim" if msg.startswith("  ") else "white"
        console.print(msg, style=style)

    artifacts = pipe.run(log_fn=rich_log)

    console.print(Panel(
        "\n".join([
            f"[green]✓[/green] Markdown report: {artifacts['report_md']}",
            f"[green]✓[/green] PDF report:      {artifacts['report_pdf']}",
            f"[green]✓[/green] Model chart:     {artifacts['chart_models']}",
            f"[green]✓[/green] Feature chart:   {artifacts['chart_features']}",
        ]),
        title="[bold green]Output Files[/bold green]",
        border_style="green",
    ))

    analysis = artifacts["analysis"]
    best = analysis.best_model
    console.print(f"\n[bold]Best model:[/bold] {best.name} "
                  f"({best.metric} = [cyan]{best.cv_mean:.4f}[/cyan] ± {best.cv_std:.4f})")

    supported = sum(1 for h in analysis.hypotheses if h.verdict == "SUPPORTED")
    console.print(
        f"[bold]Hypotheses:[/bold] {supported}/{len(analysis.hypotheses)} supported\n"
    )


def _guess_target(csv_path: str) -> str:
    """Guess target column as last column."""
    import pandas as pd
    df = pd.read_csv(csv_path, nrows=1)
    return df.columns[-1]


if __name__ == "__main__":
    main()
