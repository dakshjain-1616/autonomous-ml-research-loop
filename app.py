"""
Gradio UI for the Autonomous ML Research Loop.

Tabs:
  1. Dataset & Config — mode selector (Quick Demo / Custom), upload CSV, target column, problem statement
  2. Live Training Log — streaming progress updates with live stats panel
  3. Report & Downloads — Markdown report, PDF download, model + feature charts

Usage:
    python app.py
"""

from __future__ import annotations

import os
import time
import tempfile
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

import gradio as gr

from pipeline import MLResearchPipeline


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

OUTPUT_DIR = os.getenv("OUTPUT_DIR", "outputs")


def _get_csv_columns(file_obj) -> list[str]:
    """Return column names from an uploaded CSV file object."""
    if file_obj is None:
        return []
    try:
        import pandas as pd
        df = pd.read_csv(file_obj.name, nrows=1)
        return list(df.columns)
    except Exception:
        return []


def _get_example_problem(target: str) -> str:
    """Return a template problem statement for the given target column name."""
    if not target:
        return ""
    return f"Predict '{target}' from the remaining features in the dataset."


def _get_iris_csv() -> str:
    """Export the bundled sklearn Iris dataset to outputs/iris.csv and return the path."""
    from sklearn.datasets import load_iris
    import pandas as pd

    path = str(Path(OUTPUT_DIR) / "iris.csv")
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    df["species"] = df["target"].map(dict(enumerate(iris.target_names)))
    df = df.drop(columns=["target"])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


# ─────────────────────────────────────────────────────────────────────────────
#  Core pipeline runner (generator for streaming)
# ─────────────────────────────────────────────────────────────────────────────

def run_pipeline_streaming(mode: str, file_obj, target_col: str, problem_statement: str):
    """
    Generator that yields UI update tuples for Gradio streaming.

    Yields 9-tuples:
        (log_text, report_md, pdf_path, chart_model, chart_feat,
         elapsed_str, step_str, hyp_count_str, api_mode_str)
    """
    start_time = time.time()

    def elapsed() -> str:
        return f"{time.time() - start_time:.1f}s"

    api_mode_str = "Claude API" if os.getenv("ANTHROPIC_API_KEY") else "Mock mode"

    def _blank_yield(log: str, step: str = "—", hyp: str = "—"):
        return log, "", None, None, None, elapsed(), step, hyp, api_mode_str

    # ── Resolve dataset source ────────────────────────────────────────────────
    if mode == "Quick Demo (Iris dataset)":
        csv_path = _get_iris_csv()
        target_col = "species"
        if not problem_statement.strip():
            problem_statement = (
                "Classify iris flower species (setosa, versicolor, virginica) "
                "based on sepal and petal measurements."
            )
    else:
        if file_obj is None:
            yield _blank_yield("❌ No file uploaded. Please upload a CSV or choose Quick Demo.")
            return
        if not target_col:
            yield _blank_yield("❌ Please select a target column.")
            return
        csv_path = file_obj.name
        if not problem_statement.strip():
            problem_statement = f"Predict '{target_col}' from the remaining features."

    log_lines: list[str] = []

    def log_fn(msg: str) -> None:
        log_lines.append(msg)

    yield _blank_yield("Starting pipeline...\n", "Starting…")

    out = Path(OUTPUT_DIR)
    out.mkdir(parents=True, exist_ok=True)

    try:
        from autonomous_ml_resear import (
            profile_dataset, format_profile_summary,
            generate_hypotheses,
            train_models,
            analyze_results,
            write_markdown_report, write_pdf_report,
            create_model_comparison_chart, create_feature_importance_chart,
        )

        # Step 1: Profile dataset
        log_fn("── Step 1/5: Profiling dataset...")
        yield _blank_yield("\n".join(log_lines), "Step 1/5: Profiling")
        profile = profile_dataset(csv_path, target_col, problem_statement)
        log_fn(format_profile_summary(profile))
        yield _blank_yield("\n".join(log_lines), "Step 1/5: ✓ Profiled")

        # Step 2: Generate hypotheses
        log_fn(f"\n── Step 2/5: Generating hypotheses [{api_mode_str}]...")
        yield _blank_yield("\n".join(log_lines), "Step 2/5: Hypotheses")
        hypotheses = generate_hypotheses(profile)
        hyp_str = str(len(hypotheses))
        log_fn(f"  ✓ {len(hypotheses)} hypotheses generated")
        for h in hypotheses:
            log_fn(f"    H{h.id}: {h.statement[:90]}...")
        yield _blank_yield("\n".join(log_lines), "Step 2/5: ✓ Hypotheses", hyp_str)

        # Step 3: Train models
        log_fn(f"\n── Step 3/5: Training models...")
        yield _blank_yield("\n".join(log_lines), "Step 3/5: Training", hyp_str)
        models = train_models(profile, log_fn=log_fn)
        log_fn(f"  ✓ {len(models)} models trained")
        yield _blank_yield("\n".join(log_lines), "Step 3/5: ✓ Trained", hyp_str)

        # Step 4: Analyze results
        log_fn("\n── Step 4/5: Analyzing results & validating hypotheses...")
        yield _blank_yield("\n".join(log_lines), "Step 4/5: Analyzing", hyp_str)
        analysis = analyze_results(models, hypotheses, profile)
        best = analysis.best_model
        log_fn(f"  ✓ Best model: {best.name} ({best.metric}={best.cv_mean:.4f})")
        for h in analysis.hypotheses:
            log_fn(f"  H{h.id} → {h.verdict}")
        yield _blank_yield("\n".join(log_lines), "Step 4/5: ✓ Analyzed", hyp_str)

        # Step 5: Write reports
        log_fn("\n── Step 5/5: Writing reports...")
        yield _blank_yield("\n".join(log_lines), "Step 5/5: Writing", hyp_str)

        md_path = str(out / "report.md")
        pdf_path = str(out / "report.pdf")
        chart_model_path = str(out / "chart_models.png")
        chart_feat_path = str(out / "chart_features.png")

        md_content = write_markdown_report(analysis, profile, md_path)
        create_model_comparison_chart(analysis, chart_model_path)
        create_feature_importance_chart(analysis, chart_feat_path)
        write_pdf_report(
            analysis, profile, md_content, pdf_path,
            chart_model_path=chart_model_path,
            chart_feat_path=chart_feat_path,
        )
        log_fn(f"  ✓ Reports saved to {OUTPUT_DIR}/")
        log_fn("\n✅ Pipeline complete!")

        yield (
            "\n".join(log_lines),
            md_content,
            pdf_path,
            chart_model_path if Path(chart_model_path).exists() else None,
            chart_feat_path if Path(chart_feat_path).exists() else None,
            elapsed(),
            "✅ Complete",
            hyp_str,
            api_mode_str,
        )

    except Exception as exc:
        log_fn(f"\n❌ Error: {exc}")
        import traceback
        log_fn(traceback.format_exc())
        yield _blank_yield("\n".join(log_lines), "❌ Error")


# ─────────────────────────────────────────────────────────────────────────────
#  Gradio UI
# ─────────────────────────────────────────────────────────────────────────────

def build_ui() -> gr.Blocks:
    """Build and return the Gradio Blocks UI."""
    with gr.Blocks(
        title="Autonomous ML Research Loop",
        theme=gr.themes.Soft(),
        css="""
        .gradio-container { max-width: 1100px !important; margin: 0 auto; }
        @media (max-width: 768px) { .gradio-container { max-width: 100% !important; padding: 0 8px; } }
        .stat-box { text-align: center; }
        """,
    ) as demo:

        # ── Header ───────────────────────────────────────────────────────────
        gr.Markdown(
            """
# 🔬 Autonomous ML Research Loop
**Upload a CSV → auto-generate hypotheses → train 4 ML models → validate findings → export PDF report**

> Built autonomously by [NEO](https://heyneo.so) — your autonomous AI software engineer ·
> [![Install NEO](https://img.shields.io/badge/VS%20Code-Install%20NEO-7B61FF?logo=visual-studio-code)](https://marketplace.visualstudio.com/items?itemName=NeoResearchInc.heyneo)
"""
        )

        # ── Live Stats Panel ─────────────────────────────────────────────────
        with gr.Row():
            stat_elapsed = gr.Textbox(
                label="⏱ Elapsed", value="—", interactive=False, elem_classes=["stat-box"]
            )
            stat_step = gr.Textbox(
                label="📍 Current Step", value="—", interactive=False, elem_classes=["stat-box"]
            )
            stat_hyp = gr.Textbox(
                label="💡 Hypotheses", value="—", interactive=False, elem_classes=["stat-box"]
            )
            stat_mode = gr.Textbox(
                label="🤖 API Mode", value="Mock mode" if not os.getenv("ANTHROPIC_API_KEY") else "Claude API",
                interactive=False, elem_classes=["stat-box"]
            )

        with gr.Tabs():
            # ── Tab 1: Dataset & Config ───────────────────────────────────────
            with gr.TabItem("📁 1. Dataset & Config"):
                gr.Markdown("### Configure your experiment")

                mode_radio = gr.Radio(
                    choices=[
                        "Quick Demo (Iris dataset)",
                        "Custom Dataset — upload your own CSV",
                    ],
                    value="Quick Demo (Iris dataset)",
                    label="Dataset source",
                    info="Choose Quick Demo to run instantly with the bundled Iris dataset, or upload your own CSV.",
                )

                with gr.Column(visible=False) as custom_col:
                    file_input = gr.File(
                        label="Upload CSV file",
                        file_types=[".csv"],
                    )
                    target_dropdown = gr.Dropdown(
                        label="Target column",
                        choices=[],
                        interactive=True,
                    )
                    problem_text = gr.Textbox(
                        label="Problem statement",
                        placeholder="Describe what you want to predict and why...",
                        lines=3,
                    )

                with gr.Column(visible=True) as demo_col:
                    gr.Markdown(
                        """
**Quick Demo** will run the full pipeline on the bundled **Iris dataset** (150 rows, 4 features, 3 classes).

- No file upload needed
- No API key needed — runs in mock mode
- Completes in ~10 seconds
- Produces a full PDF report in `outputs/`

Set `ANTHROPIC_API_KEY` in your `.env` to get LLM-generated hypotheses via Claude.
"""
                    )
                    problem_demo = gr.Textbox(
                        label="Problem statement (optional override)",
                        placeholder="Leave blank to use default Iris problem statement…",
                        lines=2,
                    )

                run_btn = gr.Button("🚀 Run Research Pipeline", variant="primary", size="lg")

            # ── Tab 2: Live Log ───────────────────────────────────────────────
            with gr.TabItem("📊 2. Live Training Log"):
                gr.Markdown("### Real-time pipeline progress")
                log_output = gr.Textbox(
                    label="Training log",
                    lines=30,
                    max_lines=60,
                    interactive=False,
                    show_copy_button=True,
                )

            # ── Tab 3: Report & Downloads ─────────────────────────────────────
            with gr.TabItem("📄 3. Report & Downloads"):
                gr.Markdown("### Generated research report")
                with gr.Row():
                    with gr.Column():
                        report_md = gr.Textbox(
                            label="Report (Markdown)",
                            lines=30,
                            max_lines=80,
                            interactive=False,
                            show_copy_button=True,
                        )
                    with gr.Column():
                        pdf_download = gr.File(label="Download PDF Report", visible=False)
                        with gr.Accordion("Charts", open=True):
                            chart_model_img = gr.Image(label="Model Comparison", visible=False)
                            chart_feat_img = gr.Image(label="Feature Importance", visible=False)

        # ── Mode toggle logic ────────────────────────────────────────────────
        def on_mode_change(mode: str):
            """Show/hide upload controls based on selected mode."""
            is_custom = mode == "Custom Dataset — upload your own CSV"
            return gr.update(visible=is_custom), gr.update(visible=not is_custom)

        mode_radio.change(
            on_mode_change,
            inputs=[mode_radio],
            outputs=[custom_col, demo_col],
        )

        # Update column dropdown when file changes
        def update_columns(file_obj):
            """Refresh target column dropdown after file upload."""
            cols = _get_csv_columns(file_obj)
            return gr.Dropdown(choices=cols, value=cols[-1] if cols else None)

        file_input.change(update_columns, inputs=[file_input], outputs=[target_dropdown])
        target_dropdown.change(
            lambda t: _get_example_problem(t),
            inputs=[target_dropdown],
            outputs=[problem_text],
        )

        # ── Run button ────────────────────────────────────────────────────────
        def on_run(mode, file_obj, target_col, problem, demo_problem):
            """Handle Run button click; merge problem statement from active tab."""
            effective_problem = demo_problem if mode == "Quick Demo (Iris dataset)" else problem
            for result in run_pipeline_streaming(mode, file_obj, target_col, effective_problem):
                log_text, md_content, pdf_path, chart_m, chart_f, elap, step, hyp, api = result
                pdf_visible = pdf_path is not None and Path(pdf_path).exists()
                yield (
                    log_text,
                    md_content,
                    gr.update(value=pdf_path, visible=pdf_visible),
                    gr.update(value=chart_m, visible=chart_m is not None),
                    gr.update(value=chart_f, visible=chart_f is not None),
                    elap,
                    step,
                    hyp,
                    api,
                )

        run_btn.click(
            on_run,
            inputs=[mode_radio, file_input, target_dropdown, problem_text, problem_demo],
            outputs=[
                log_output, report_md, pdf_download,
                chart_model_img, chart_feat_img,
                stat_elapsed, stat_step, stat_hyp, stat_mode,
            ],
        )

    return demo


# ─────────────────────────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    host = os.getenv("GRADIO_HOST", "0.0.0.0")
    port = int(os.getenv("GRADIO_PORT", "7860"))
    share = os.getenv("GRADIO_SHARE", "false").lower() == "true"

    ui = build_ui()
    ui.launch(server_name=host, server_port=port, share=share)
