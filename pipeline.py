"""Main pipeline orchestrator: dataset → hypotheses → train → analyze → report."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Generator

from dotenv import load_dotenv

load_dotenv()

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


class MLResearchPipeline:
    """End-to-end ML research pipeline."""

    def __init__(
        self,
        csv_path: str,
        target_col: str,
        problem_statement: str,
        output_dir: str | None = None,
    ):
        self.csv_path = csv_path
        self.target_col = target_col
        self.problem_statement = problem_statement
        self.output_dir = output_dir or os.getenv("OUTPUT_DIR", "outputs")
        self.max_hypotheses = int(os.getenv("MAX_HYPOTHESES", "5"))

    def run(
        self, log_fn: Callable[[str], None] | None = None
    ) -> dict:
        """Run the full pipeline. Returns paths to generated artifacts."""
        if log_fn is None:
            log_fn = print

        out = Path(self.output_dir)
        out.mkdir(parents=True, exist_ok=True)

        # Step 1: Profile dataset
        log_fn("── Step 1/5: Profiling dataset...")
        profile = profile_dataset(self.csv_path, self.target_col, self.problem_statement)
        log_fn(format_profile_summary(profile))

        # Step 2: Generate hypotheses
        log_fn(f"\n── Step 2/5: Generating hypotheses (mock={not os.getenv('ANTHROPIC_API_KEY')})...")
        api_mode = "Claude LLM" if os.getenv("ANTHROPIC_API_KEY") else "mock (no API key)"
        log_fn(f"  Using: {api_mode}")
        hypotheses = generate_hypotheses(profile, max_hypotheses=self.max_hypotheses)
        log_fn(f"  Generated {len(hypotheses)} hypotheses:")
        for h in hypotheses:
            log_fn(f"    H{h.id}: {h.statement[:80]}...")

        # Step 3: Train models
        log_fn(f"\n── Step 3/5: Training {profile.target_type} models...")
        models = train_models(profile, log_fn=log_fn)
        log_fn(f"  Trained {len(models)} models.")

        # Step 4: Analyze results
        log_fn("\n── Step 4/5: Analyzing results and validating hypotheses...")
        analysis = analyze_results(models, hypotheses, profile)
        log_fn(f"  Best model: {analysis.best_model.name} "
               f"({analysis.best_model.metric}={analysis.best_model.cv_mean:.4f})")
        for h in analysis.hypotheses:
            log_fn(f"  H{h.id} → {h.verdict}")

        # Step 5: Write reports
        log_fn("\n── Step 5/5: Writing reports...")
        md_path = str(out / "report.md")
        pdf_path = str(out / "report.pdf")
        chart_model_path = str(out / "chart_models.png")
        chart_feat_path = str(out / "chart_features.png")

        md_content = write_markdown_report(analysis, profile, md_path)
        log_fn(f"  Markdown report: {md_path}")

        create_model_comparison_chart(analysis, chart_model_path)
        log_fn(f"  Model chart: {chart_model_path}")

        create_feature_importance_chart(analysis, chart_feat_path)
        log_fn(f"  Feature chart: {chart_feat_path}")

        write_pdf_report(
            analysis, profile, md_content, pdf_path,
            chart_model_path=chart_model_path,
            chart_feat_path=chart_feat_path,
        )
        log_fn(f"  PDF report: {pdf_path}")

        log_fn(f"\n✓ Pipeline complete. Outputs in: {self.output_dir}/")
        return {
            "report_md": md_path,
            "report_pdf": pdf_path,
            "chart_models": chart_model_path,
            "chart_features": chart_feat_path,
            "analysis": analysis,
            "profile": profile,
        }

    def run_streaming(self) -> Generator[str, None, dict]:
        """Generator variant for Gradio streaming.

        Yields accumulated log text after each pipeline step so callers can
        display real-time progress. Returns a dict of artifact paths on
        completion (same schema as :meth:`run`).
        """
        log_lines: list[str] = []

        def log_fn(msg: str) -> None:
            log_lines.append(msg)

        # We run the pipeline step by step, yielding after each step
        out = Path(self.output_dir)
        out.mkdir(parents=True, exist_ok=True)

        log_fn("── Step 1/5: Profiling dataset...")
        yield "\n".join(log_lines)
        profile = profile_dataset(self.csv_path, self.target_col, self.problem_statement)
        log_fn(format_profile_summary(profile))
        yield "\n".join(log_lines)

        log_fn(f"\n── Step 2/5: Generating hypotheses...")
        api_mode = "Claude LLM" if os.getenv("ANTHROPIC_API_KEY") else "mock (no API key)"
        log_fn(f"  Using: {api_mode}")
        yield "\n".join(log_lines)
        hypotheses = generate_hypotheses(profile, max_hypotheses=self.max_hypotheses)
        log_fn(f"  Generated {len(hypotheses)} hypotheses:")
        for h in hypotheses:
            log_fn(f"    H{h.id}: {h.statement[:80]}...")
        yield "\n".join(log_lines)

        log_fn(f"\n── Step 3/5: Training models...")
        yield "\n".join(log_lines)

        def streaming_log(msg: str) -> None:
            log_fn(msg)

        models = train_models(profile, log_fn=streaming_log)
        log_fn(f"  Trained {len(models)} models.")
        yield "\n".join(log_lines)

        log_fn("\n── Step 4/5: Analyzing results...")
        yield "\n".join(log_lines)
        analysis = analyze_results(models, hypotheses, profile)
        log_fn(f"  Best: {analysis.best_model.name} ({analysis.best_model.cv_mean:.4f})")
        for h in analysis.hypotheses:
            log_fn(f"  H{h.id} → {h.verdict}")
        yield "\n".join(log_lines)

        log_fn("\n── Step 5/5: Writing reports...")
        yield "\n".join(log_lines)

        md_path = str(out / "report.md")
        pdf_path = str(out / "report.pdf")
        chart_model_path = str(out / "chart_models.png")
        chart_feat_path = str(out / "chart_features.png")

        md_content = write_markdown_report(analysis, profile, md_path)
        create_model_comparison_chart(analysis, chart_model_path)
        create_feature_importance_chart(analysis, chart_feat_path)
        write_pdf_report(analysis, profile, md_content, pdf_path,
                         chart_model_path=chart_model_path,
                         chart_feat_path=chart_feat_path)

        log_fn(f"  Reports saved to: {self.output_dir}/")
        log_fn("\n✓ Pipeline complete!")
        yield "\n".join(log_lines)

        return {
            "report_md": md_path,
            "report_pdf": pdf_path,
            "chart_models": chart_model_path,
            "chart_features": chart_feat_path,
        }
