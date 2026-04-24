"""Generate a standalone HTML report for the current FL repository analysis."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import pandas as pd


ANALYSIS_DIR = Path("artifacts/analysis_v1")
DATA_DIR = Path("data")
OUTPUT_HTML = ANALYSIS_DIR / "final_analysis_report.html"


def _load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return pd.read_csv(path)


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _as_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.astype(str).str.strip().str.lower().map({"true": True, "false": False}).fillna(False)


def _fmt(value: object, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def _fmt_signed(value: object, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    if isinstance(value, (int, float)):
        return f"{value:+.{digits}f}"
    return str(value)


def _render_table(
    df: pd.DataFrame,
    columns: list[str],
    labels: dict[str, str],
    numeric_cols: set[str] | None = None,
    signed_cols: set[str] | None = None,
) -> str:
    numeric_cols = numeric_cols or set()
    signed_cols = signed_cols or set()
    subset = df.loc[:, [c for c in columns if c in df.columns]].copy()

    headers = "".join(f"<th>{html.escape(labels.get(col, col))}</th>" for col in subset.columns)
    rows: list[str] = []
    for _, row in subset.iterrows():
        cells: list[str] = []
        for col in subset.columns:
            value = row[col]
            if col in signed_cols:
                text = _fmt_signed(value)
            elif col in numeric_cols:
                text = _fmt(value)
            else:
                text = "" if pd.isna(value) else str(value)
            cells.append(f"<td>{html.escape(text)}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f"""
    <div class="table-wrap">
      <table>
        <thead><tr>{headers}</tr></thead>
        <tbody>
          {''.join(rows)}
        </tbody>
      </table>
    </div>
    """


def _plot_card(title: str, img_src: str, what_it_shows: str, why_it_matters: str) -> str:
    return f"""
    <section class="plot-card">
      <div class="plot-text">
        <h3>{html.escape(title)}</h3>
        <p><strong>What this plot shows:</strong> {html.escape(what_it_shows)}</p>
        <p><strong>Why it matters:</strong> {html.escape(why_it_matters)}</p>
      </div>
      <div class="plot-image">
        <img src="{html.escape(img_src)}" alt="{html.escape(title)}" />
      </div>
    </section>
    """


def _learning_curve_card(title: str, img_src: str, explanation: str) -> str:
    return f"""
    <section class="plot-card">
      <div class="plot-text">
        <h3>{html.escape(title)}</h3>
        <p>{html.escape(explanation)}</p>
      </div>
      <div class="plot-image">
        <img src="{html.escape(img_src)}" alt="{html.escape(title)}" />
      </div>
    </section>
    """


def _step_card(number: int, title: str, what_happens: str, why_we_do_it: str) -> str:
    return f"""
    <div class="step-card">
      <div class="step-number">{number}</div>
      <div>
        <h3>{html.escape(title)}</h3>
        <p><strong>What happens:</strong> {html.escape(what_happens)}</p>
        <p><strong>Why we do it:</strong> {html.escape(why_we_do_it)}</p>
      </div>
    </div>
    """


def _build_html(analysis_dir: Path, data_dir: Path) -> str:
    iid = _load_csv(analysis_dir / "table_iid_node_comparison.csv")
    dirichlet = _load_csv(analysis_dir / "table_dirichlet_node_comparison.csv")
    cadt_ablation = _load_csv(analysis_dir / "table_cadt_ablation.csv")
    final_runs = _load_csv(analysis_dir / "table_final_recommended_runs.csv")
    learning_index = _load_csv(analysis_dir / "learning_curve_index.csv")
    cadt_diag = _load_csv(analysis_dir / "cadt_parameter_diagnostics.csv")
    agency_summary = _load_json(data_dir / "agency_split_summary.json")

    final_runs["comparison_group"] = final_runs["comparison_group"].astype(str)

    best_iid = final_runs.loc[final_runs["comparison_group"] == "best iid"].iloc[0]
    best_dirichlet = final_runs.loc[final_runs["comparison_group"] == "best dirichlet"].iloc[0]
    best_human = final_runs.loc[final_runs["comparison_group"] == "best human-only agency"].iloc[0]
    best_raw_cadt = final_runs.loc[final_runs["comparison_group"] == "best human + raw CADT"].iloc[0]
    best_cadt_lite = final_runs.loc[final_runs["comparison_group"] == "best human + CADT-lite"].iloc[0]
    best_refine = final_runs.loc[final_runs["comparison_group"] == "best human + CADT-lite refinement"].iloc[0]
    recommended = final_runs.loc[final_runs["comparison_group"] == "recommended overall"].iloc[0]

    reliability_stats = agency_summary.get("cadt_reliability_score", {})
    weighting_stats = agency_summary.get("weighting", {})
    counts = agency_summary.get("counts", {})

    improvement_raw_to_refine = float(best_refine["final_test_f1_macro"]) - float(best_raw_cadt["final_test_f1_macro"])
    improvement_human_to_refine = float(best_refine["final_test_f1_macro"]) - float(best_human["final_test_f1_macro"])

    corr_notes: list[tuple[str, float]] = []
    for col in [
        "cadt_participation_rate",
        "cadt_weight",
        "min_domain_score",
        "max_cadt_rows",
        "domain_weight_floor",
    ]:
        if col not in cadt_diag.columns:
            continue
        pair = cadt_diag[[col, "final_test_f1_macro"]].dropna()
        if pair.empty or pair[col].nunique() < 2:
            continue
        corr = pair[col].corr(pair["final_test_f1_macro"], method="spearman")
        if pd.notna(corr):
            corr_notes.append((col, float(corr)))
    corr_notes.sort(key=lambda item: abs(item[1]), reverse=True)
    corr_summary = ", ".join(f"{name} ({corr:+.3f})" for name, corr in corr_notes[:3]) or "not enough variation"

    hero_cards = f"""
    <div class="hero-grid">
      <div class="hero-card">
        <h3>Best Stable Baseline</h3>
        <p class="big">{html.escape(best_iid['run_name'])}</p>
        <p>Final test F1-macro: <strong>{_fmt(best_iid['final_test_f1_macro'])}</strong></p>
        <p>Gap: <strong>{_fmt(best_iid['val_test_gap_f1_macro'])}</strong></p>
      </div>
      <div class="hero-card">
        <h3>Best CADT-Aware Setup</h3>
        <p class="big">{html.escape(best_refine['run_name'])}</p>
        <p>Final test F1-macro: <strong>{_fmt(best_refine['final_test_f1_macro'])}</strong></p>
        <p>Gap: <strong>{_fmt(best_refine['val_test_gap_f1_macro'])}</strong></p>
      </div>
      <div class="hero-card">
        <h3>CADT-lite Refinement Gain</h3>
        <p class="big">{_fmt(improvement_human_to_refine)}</p>
        <p>Improvement over human-only agency in final test F1-macro</p>
        <p>Improvement over raw CADT: <strong>{_fmt(improvement_raw_to_refine)}</strong></p>
      </div>
    </div>
    """

    step_cards = "".join(
        [
            _step_card(
                1,
                "Start From Cleaned Project Tables",
                "The repository starts from the cleaned project-level data prepared in the sibling Full_process repository.",
                "We do this so the FL pipeline starts from one consistent and already cleaned feature design.",
            ),
            _step_card(
                2,
                "Split Human Data First",
                "Human-rated agency rows are split into training, validation, and final test sets.",
                "This keeps the evaluation honest because validation and final test stay based on real human ratings.",
            ),
            _step_card(
                3,
                "Add CADT Only To Training",
                "CADT rows are allowed to support training, but they are never allowed into validation or final test.",
                "This lets the model learn from more examples while still judging it only on human-rated data.",
            ),
            _step_card(
                4,
                "Build Federated Artifacts",
                "The repository creates FL-ready CSV files, preprocessors, label mappings, and client manifests.",
                "These files are what Flower and XGBoost actually consume during training.",
            ),
            _step_card(
                5,
                "Run Fair Fixed Trial Plans",
                "The same saved 50-trial parameter plan is replayed across node counts and run families.",
                "This makes the comparison fair because the search space does not change when the node count changes.",
            ),
            _step_card(
                6,
                "Save Metrics And Final Test Results",
                "Each trial writes round-by-round validation metrics and one final human-only test result.",
                "This lets us study both performance and generalization, not just one score.",
            ),
            _step_card(
                7,
                "Analyze The Results",
                "The analysis scripts build tables, plots, diagnostics, learning curves, and the final report.",
                "This step turns raw trial outputs into evidence that can be explained clearly to a reader.",
            ),
        ]
    )

    tables_labels = {
        "comparison_group": "Comparison Group",
        "run_name": "Run Name",
        "mode": "Mode",
        "node_count": "Node Count",
        "active_agencies": "Active Sources",
        "best_val_accuracy": "Best Validation Accuracy",
        "best_val_f1_macro": "Best Validation F1-Macro",
        "final_test_accuracy": "Final Test Accuracy",
        "final_test_f1_macro": "Final Test F1-Macro",
        "val_test_gap_accuracy": "Accuracy Gap",
        "val_test_gap_f1_macro": "F1 Gap",
    }

    final_table_html = _render_table(
        final_runs,
        [
            "comparison_group",
            "run_name",
            "mode",
            "node_count",
            "best_val_f1_macro",
            "final_test_f1_macro",
            "val_test_gap_f1_macro",
        ],
        tables_labels,
        numeric_cols={"best_val_f1_macro", "final_test_f1_macro"},
        signed_cols={"val_test_gap_f1_macro"},
    )
    cadt_table_html = _render_table(
        cadt_ablation,
        [
            "comparison_group",
            "run_name",
            "node_count",
            "best_val_f1_macro",
            "final_test_f1_macro",
            "val_test_gap_f1_macro",
        ],
        tables_labels,
        numeric_cols={"best_val_f1_macro", "final_test_f1_macro"},
        signed_cols={"val_test_gap_f1_macro"},
    )
    iid_table_html = _render_table(
        iid.head(5),
        ["run_name", "node_count", "best_val_f1_macro", "final_test_f1_macro", "val_test_gap_f1_macro"],
        tables_labels,
        numeric_cols={"best_val_f1_macro", "final_test_f1_macro"},
        signed_cols={"val_test_gap_f1_macro"},
    )
    dir_table_html = _render_table(
        dirichlet.head(5),
        ["run_name", "node_count", "best_val_f1_macro", "final_test_f1_macro", "val_test_gap_f1_macro"],
        tables_labels,
        numeric_cols={"best_val_f1_macro", "final_test_f1_macro"},
        signed_cols={"val_test_gap_f1_macro"},
    )

    learning_lookup = {
        row["comparison_group"]: row["plot_relative"] for _, row in learning_index.iterrows()
    }

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Federated XGBoost CADT-Aware Repository Report</title>
  <style>
    :root {{
      --bg: #f4f7fb;
      --panel: #ffffff;
      --text: #14213d;
      --muted: #4f5d75;
      --line: #d9e2ec;
      --accent: #1d4ed8;
      --accent-soft: #dbeafe;
      --good: #0f766e;
      --warn: #b45309;
      --danger: #be123c;
      --shadow: 0 18px 40px rgba(15, 23, 42, 0.08);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
      background: linear-gradient(180deg, #eef4ff 0%, #f7fafc 24%, #f4f7fb 100%);
      color: var(--text);
      line-height: 1.65;
    }}
    .page {{
      max-width: 1180px;
      margin: 0 auto;
      padding: 36px 20px 72px;
    }}
    .hero {{
      background: radial-gradient(circle at top right, rgba(29, 78, 216, 0.12), transparent 28%), var(--panel);
      border: 1px solid var(--line);
      box-shadow: var(--shadow);
      border-radius: 24px;
      padding: 36px;
      margin-bottom: 28px;
    }}
    h1, h2, h3, h4 {{ line-height: 1.2; margin: 0 0 12px; }}
    h1 {{ font-size: 2.5rem; letter-spacing: -0.03em; }}
    h2 {{
      font-size: 1.65rem;
      margin-top: 0;
      color: #0f172a;
    }}
    h3 {{ font-size: 1.15rem; }}
    p {{ margin: 0 0 14px; color: var(--muted); }}
    strong {{ color: var(--text); }}
    .hero p.lead {{
      font-size: 1.08rem;
      max-width: 900px;
    }}
    .badge-row {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-top: 18px;
    }}
    .badge {{
      display: inline-flex;
      align-items: center;
      gap: 8px;
      background: var(--accent-soft);
      color: var(--accent);
      border-radius: 999px;
      padding: 8px 14px;
      font-size: 0.93rem;
      font-weight: 600;
    }}
    .hero-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 16px;
      margin-top: 24px;
    }}
    .hero-card {{
      background: #f8fbff;
      border: 1px solid #dce7f6;
      border-radius: 18px;
      padding: 18px;
    }}
    .hero-card .big {{
      font-size: 1.1rem;
      font-weight: 700;
      color: var(--text);
    }}
    .section {{
      background: var(--panel);
      border: 1px solid var(--line);
      box-shadow: var(--shadow);
      border-radius: 24px;
      padding: 28px;
      margin-top: 24px;
    }}
    .two-col {{
      display: grid;
      grid-template-columns: 1.15fr 0.85fr;
      gap: 24px;
      align-items: start;
    }}
    .info-card {{
      background: #f8fafc;
      border: 1px solid var(--line);
      border-radius: 18px;
      padding: 18px;
      margin-bottom: 14px;
    }}
    .step-grid {{
      display: grid;
      gap: 16px;
      margin-top: 18px;
    }}
    .step-card {{
      display: grid;
      grid-template-columns: 58px 1fr;
      gap: 16px;
      background: #fbfdff;
      border: 1px solid var(--line);
      border-radius: 18px;
      padding: 18px;
    }}
    .step-number {{
      width: 58px;
      height: 58px;
      border-radius: 16px;
      display: grid;
      place-items: center;
      background: linear-gradient(135deg, #dbeafe 0%, #bfdbfe 100%);
      color: var(--accent);
      font-size: 1.3rem;
      font-weight: 800;
    }}
    .file-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
      gap: 14px;
      margin-top: 18px;
    }}
    .file-card {{
      background: #fbfdff;
      border: 1px solid var(--line);
      border-radius: 16px;
      padding: 16px;
    }}
    .file-card code {{
      display: block;
      font-size: 0.92rem;
      color: #0f172a;
      margin-bottom: 8px;
      word-break: break-word;
    }}
    ul {{
      margin: 0 0 14px 20px;
      color: var(--muted);
    }}
    li {{ margin-bottom: 8px; }}
    .callout {{
      border-left: 4px solid var(--accent);
      background: #f8fbff;
      border-radius: 12px;
      padding: 16px 18px;
      margin: 16px 0;
    }}
    .callout.warn {{ border-left-color: var(--warn); }}
    .callout.good {{ border-left-color: var(--good); }}
    .callout.danger {{ border-left-color: var(--danger); }}
    .table-wrap {{
      width: 100%;
      overflow-x: auto;
      border: 1px solid var(--line);
      border-radius: 16px;
      background: #fcfdff;
      margin-top: 14px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      min-width: 720px;
    }}
    th, td {{
      padding: 12px 14px;
      border-bottom: 1px solid var(--line);
      text-align: left;
      vertical-align: top;
      font-size: 0.95rem;
    }}
    th {{
      background: #eff6ff;
      color: #0f172a;
      font-weight: 700;
      position: sticky;
      top: 0;
    }}
    tr:last-child td {{ border-bottom: none; }}
    .plot-card {{
      display: grid;
      grid-template-columns: 0.95fr 1.05fr;
      gap: 20px;
      align-items: start;
      background: #fbfdff;
      border: 1px solid var(--line);
      border-radius: 18px;
      padding: 18px;
      margin-top: 18px;
    }}
    .plot-image img {{
      width: 100%;
      border-radius: 14px;
      border: 1px solid var(--line);
      background: white;
    }}
    .mini-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 14px;
      margin-top: 16px;
    }}
    .metric-card {{
      background: #fbfdff;
      border: 1px solid var(--line);
      border-radius: 16px;
      padding: 16px;
    }}
    .metric-card .metric {{
      font-size: 1.35rem;
      font-weight: 800;
      color: var(--text);
    }}
    pre {{
      background: #0f172a;
      color: #e2e8f0;
      padding: 16px;
      border-radius: 16px;
      overflow-x: auto;
      font-size: 0.92rem;
    }}
    .footer {{
      margin-top: 26px;
      padding: 18px 0 0;
      border-top: 1px solid var(--line);
      color: var(--muted);
      font-size: 0.95rem;
    }}
    @media (max-width: 900px) {{
      .two-col, .plot-card {{
        grid-template-columns: 1fr;
      }}
    }}
  </style>
</head>
<body>
  <main class="page">
    <section class="hero">
      <h1>Federated XGBoost CADT-Aware Repository Report</h1>
      <p class="lead">
        This document explains the current federated learning repository from the beginning in simple English.
        It explains what the repository is for, how the pipeline works, why each design choice was made,
        what the results show, and which setup is the best fit for the current use case.
      </p>
      <div class="badge-row">
        <span class="badge">Flower + XGBoost</span>
        <span class="badge">Human-only validation</span>
        <span class="badge">Human-only final test</span>
        <span class="badge">CADT training support only</span>
        <span class="badge">Fixed fair trial plans</span>
      </div>
      {hero_cards}
    </section>

    <section class="section">
      <h2>1. What This Repository Is</h2>
      <div class="two-col">
        <div>
          <p>
            This repository trains and evaluates a federated XGBoost model for carbon credit tier prediction.
            In simple words, it tries to predict the project tier while the data is kept split across different clients or sources.
          </p>
          <p>
            The repository is the federated learning version of the centralized CADT-aware pipeline.
            The main idea is not only to train a model, but also to test whether federated learning can work well in a fair and realistic setting.
          </p>
          <p>
            The current repository supports three modes:
          </p>
          <ul>
            <li><strong>IID mode:</strong> data is split more evenly across clients.</li>
            <li><strong>Dirichlet mode:</strong> data is split in a more non-IID way, which is harder and more realistic.</li>
            <li><strong>Agency mode:</strong> each client represents a real source group such as <code>calyx</code>, <code>bezero</code>, <code>sylvera</code>, and optionally <code>cadt</code>.</li>
          </ul>
          <div class="callout good">
            <strong>Main goal:</strong> learn from more data when possible, but still judge the model only on human-rated data.
          </div>
        </div>
        <div>
          <div class="info-card">
            <h3>Why we built it this way</h3>
            <p>Because the research question is not only “can the model fit the data?”</p>
            <p>It is also “can the model stay strong when data is distributed across clients, and can CADT help without harming the quality of the final decision?”</p>
          </div>
          <div class="info-card">
            <h3>Why Flower + XGBoost</h3>
            <p>Flower gives the federated training framework. XGBoost gives a strong tree-based classifier that works well on structured tabular data.</p>
          </div>
          <div class="info-card">
            <h3>Why simple evaluation rules matter</h3>
            <p>If validation or test included CADT pseudo-labels, the model could look better than it really is. Keeping them human-only avoids that problem.</p>
          </div>
        </div>
      </div>
    </section>

    <section class="section">
      <h2>2. The Main Rules We Follow</h2>
      <div class="mini-grid">
        <div class="metric-card">
          <h3>Rule 1</h3>
          <p class="metric">Train with humans first</p>
          <p>Human-rated agency rows are the most trusted part of the data.</p>
        </div>
        <div class="metric-card">
          <h3>Rule 2</h3>
          <p class="metric">CADT is training-only</p>
          <p>CADT can support learning, but it does not enter validation or final test.</p>
        </div>
        <div class="metric-card">
          <h3>Rule 3</h3>
          <p class="metric">Comparison must be fair</p>
          <p>Saved fixed trial plans are reused so different node counts see the same trials.</p>
        </div>
        <div class="metric-card">
          <h3>Rule 4</h3>
          <p class="metric">Gap matters</p>
          <p>We do not look only at validation score. We also look at how close validation and final test stay.</p>
        </div>
      </div>
      <div class="callout warn">
        <strong>Important:</strong> this report does not claim the model is perfect. It makes a more careful claim: the current pipeline is fair, technically sound, and the best selected runs generalize well enough to support the current use case.
      </div>
    </section>

    <section class="section">
      <h2>3. What The Pipeline Does Step By Step</h2>
      <p>
        The repository is easier to understand if we read it as a sequence of steps. Each step has a job, and each step exists for a reason.
      </p>
      <div class="step-grid">
        {step_cards}
      </div>
    </section>

    <section class="section">
      <h2>4. What The Repository Contains</h2>
      <p>
        These are the main files and why they matter.
      </p>
      <div class="file-grid">
        <div class="file-card">
          <code>pyproject.toml</code>
          <p>Stores the default Flower and XGBoost configuration.</p>
        </div>
        <div class="file-card">
          <code>carbon_fl_xgboost/server_app.py</code>
          <p>Runs the federated server, validation logic, final test, and output saving.</p>
        </div>
        <div class="file-card">
          <code>carbon_fl_xgboost/client_app.py</code>
          <p>Runs local client training and client-side evaluation.</p>
        </div>
        <div class="file-card">
          <code>carbon_fl_xgboost/task.py</code>
          <p>Loads data artifacts, partitions, matrices, and evaluation helpers.</p>
        </div>
        <div class="file-card">
          <code>carbon_fl_xgboost/cadt_fl_data.py</code>
          <p>Implements the CADT-aware data logic, weighting, and reliability scoring.</p>
        </div>
        <div class="file-card">
          <code>scripts/generate_trial_plan.py</code>
          <p>Creates fair saved parameter plans.</p>
        </div>
        <div class="file-card">
          <code>scripts/run_trial_plan.py</code>
          <p>Runs one saved plan and writes trial-level outputs.</p>
        </div>
        <div class="file-card">
          <code>scripts/analyze_trial_plan_runs.py</code>
          <p>Builds reusable run-level summary tables.</p>
        </div>
        <div class="file-card">
          <code>scripts/build_comparison_tables.py</code>
          <p>Creates the main comparison tables used by the report.</p>
        </div>
        <div class="file-card">
          <code>scripts/plot_analysis_v1.py</code>
          <p>Creates the core comparison plots.</p>
        </div>
        <div class="file-card">
          <code>scripts/plot_cadt_diagnostics_v1.py</code>
          <p>Creates the deeper CADT-lite diagnostic plots.</p>
        </div>
        <div class="file-card">
          <code>scripts/plot_learning_curves_v1.py</code>
          <p>Creates learning curves for the representative best runs.</p>
        </div>
      </div>
    </section>

    <section class="section">
      <h2>5. How We Build And Run The Repository</h2>
      <p>
        The repository has two main operational phases:
      </p>
      <ul>
        <li><strong>Build the FL-ready artifacts</strong> from the cleaned project tables.</li>
        <li><strong>Run federated training and analysis</strong> using direct runs or, more importantly, fixed trial plans.</li>
      </ul>
      <p>
        A typical current workflow looks like this:
      </p>
      <pre>python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e . "flwr[simulation]"

.\.venv\Scripts\python.exe .\scripts\make_agency_partitions.py
.\.venv\Scripts\python.exe .\scripts\generate_trial_plan.py ...
.\.venv\Scripts\python.exe .\scripts\run_trial_plan.py ...
.\.venv\Scripts\python.exe .\scripts\analyze_trial_plan_runs.py
.\.venv\Scripts\python.exe .\scripts\build_comparison_tables.py
.\.venv\Scripts\python.exe .\scripts\plot_analysis_v1.py
.\.venv\Scripts\python.exe .\scripts\plot_cadt_diagnostics_v1.py
.\.venv\Scripts\python.exe .\scripts\plot_learning_curves_v1.py</pre>
      <div class="callout">
        <strong>Why this matters:</strong> the repository does not stop at training. It also includes a full analysis layer so the final choice is based on evidence, not guesswork.
      </div>
    </section>

    <section class="section">
      <h2>6. What We Compared</h2>
      <p>
        The current report compares several different questions, not just one final model.
      </p>
      <ul>
        <li><strong>IID by node count:</strong> to see how the pipeline behaves in a more balanced federated setting.</li>
        <li><strong>Dirichlet by node count:</strong> to see how the pipeline behaves in a harder non-IID setting.</li>
        <li><strong>Human-only agency mode:</strong> to measure the real agency baseline.</li>
        <li><strong>Human + raw CADT:</strong> to see whether adding CADT without enough control helps or hurts.</li>
        <li><strong>Human + CADT-lite:</strong> to see whether controlled CADT helps.</li>
        <li><strong>Human + CADT-lite refinement:</strong> to test whether a second-stage refined search gives the strongest agency result.</li>
      </ul>

      <div class="callout good">
        <strong>Most important comparison:</strong> human-only agency vs raw CADT vs CADT-lite vs CADT-lite refinement.
        This is the comparison that answers whether CADT really helps.
      </div>
    </section>

    <section class="section">
      <h2>7. The Most Important Result Tables</h2>
      <p>
        The tables below are the smallest set that explains the main results clearly.
      </p>

      <h3>7.1 Final Recommended Runs</h3>
      <p>
        This table is the high-level summary table. It shows the strongest run in each important family, plus the final recommended overall setup.
      </p>
      {final_table_html}
      <p>
        The main message here is simple. The most stable general federated baseline is <strong>{html.escape(best_iid['run_name'])}</strong>,
        while the best realistic CADT-aware agency setup is <strong>{html.escape(best_refine['run_name'])}</strong>.
      </p>

      <h3>7.2 CADT Ablation Table</h3>
      <p>
        This is the most important table for understanding whether CADT helps or not.
      </p>
      {cadt_table_html}
      <p>
        The table shows a clear story:
        raw CADT hurts, but controlled CADT helps.
        The human-only agency baseline reaches <strong>{_fmt(best_human['final_test_f1_macro'])}</strong> final test F1-macro.
        Raw CADT drops to <strong>{_fmt(best_raw_cadt['final_test_f1_macro'])}</strong>.
        CADT-lite rises to <strong>{_fmt(best_cadt_lite['final_test_f1_macro'])}</strong>.
        CADT-lite refinement reaches <strong>{_fmt(best_refine['final_test_f1_macro'])}</strong>.
      </p>

      <h3>7.3 Best IID Runs By Node Count</h3>
      <p>
        This table shows the best IID result for each node count. It helps answer whether adding more nodes makes the model better or more unstable.
      </p>
      {iid_table_html}
      <p>
        One important detail is that the highest validation score is not always the best real result.
        For example, the 4-node IID run has a strong validation F1-macro, but its final test F1-macro drops more, which means the gap becomes larger.
      </p>

      <h3>7.4 Best Dirichlet Runs By Node Count</h3>
      <p>
        This table plays the same role for the harder non-IID setting.
      </p>
      {dir_table_html}
      <p>
        The best Dirichlet result is <strong>{html.escape(best_dirichlet['run_name'])}</strong>,
        and its validation-test F1 gap is only <strong>{_fmt(best_dirichlet['val_test_gap_f1_macro'])}</strong>.
        That is a strong sign of stable generalization.
      </p>
    </section>

    <section class="section">
      <h2>8. Core Plots And What They Mean</h2>
      <p>
        A table gives exact numbers, but plots make the behavior easier to see.
        The following plots are the most important ones to understand this repository.
      </p>

      {_plot_card(
          "IID: Node Count vs Final Test F1-Macro",
          "plots/iid_node_count_vs_final_test_f1_macro.png",
          "This plot shows the best final human-only test F1-macro reached by IID runs at different node counts.",
          f"The strongest IID final test result is {best_iid['run_name']} with final test F1-macro {_fmt(best_iid['final_test_f1_macro'])}. This tells us the IID pipeline works well and remains competitive even as the node count changes."
      )}

      {_plot_card(
          "IID: Node Count vs Validation-Test Gap",
          "plots/iid_node_count_vs_validation_test_gap_f1_macro.png",
          "This plot shows how far the best validation F1-macro is from the final test F1-macro for the IID runs.",
          "A smaller gap is better because it usually means the model is not overfitting heavily. In the current results, the 8-node IID run stays very close between validation and test, which is why it is the most stable IID baseline."
      )}

      {_plot_card(
          "Dirichlet: Node Count vs Final Test F1-Macro",
          "plots/dirichlet_node_count_vs_final_test_f1_macro.png",
          "This plot shows the best final human-only test F1-macro for each Dirichlet node count.",
          f"The best Dirichlet run is {best_dirichlet['run_name']} with final test F1-macro {_fmt(best_dirichlet['final_test_f1_macro'])}. This matters because Dirichlet is a harder and more realistic non-IID setting."
      )}

      {_plot_card(
          "Dirichlet: Node Count vs Validation-Test Gap",
          "plots/dirichlet_node_count_vs_validation_test_gap_f1_macro.png",
          "This plot shows the validation-test gap for the best Dirichlet runs.",
          "The best Dirichlet gap is very small. That means the winning non-IID configuration is not only strong, but also stable."
      )}

      {_plot_card(
          "Trial Distribution By Family",
          "plots/trial_distribution_by_family.png",
          "This boxplot compares the distribution of trial-level final test F1-macro across the main run families.",
          "It helps answer whether a good result is only one lucky trial or whether the whole family tends to be stronger. In the current repository, raw CADT sits lower, while CADT-lite and CADT-lite refinement shift the distribution upward."
      )}

      {_plot_card(
          "Validation vs Final Test Scatter",
          "plots/validation_vs_test_f1_macro_scatter.png",
          "Each point is one trial. The x-axis is validation F1-macro and the y-axis is final test F1-macro.",
          "Points close to the diagonal are better because they mean validation and test agree more closely. This is a visual way to see whether strong validation results are really turning into strong final test results."
      )}

      {_plot_card(
          "Agency Scenario Comparison",
          "plots/agency_scenario_comparison.png",
          "This plot compares the best agency runs across human-only, partial-human, raw CADT, and CADT-lite families.",
          "It shows that agency mode is not just one single number. Different source combinations behave very differently. It also shows that the strongest agency result comes from controlled CADT use, not raw CADT."
      )}

      {_plot_card(
          "CADT Ablation Comparison",
          "plots/cadt_ablation_comparison.png",
          "This plot compares the four most important agency cases: human-only agency, human + raw CADT, human + CADT-lite, and human + CADT-lite refinement.",
          f"This is the clearest proof in the report. Raw CADT falls below the human-only baseline, while CADT-lite refinement improves the final test F1-macro by {_fmt(improvement_human_to_refine)} over the human-only agency baseline."
      )}
    </section>

    <section class="section">
      <h2>9. CADT-Lite Diagnostics And What They Mean</h2>
      <p>
        The CADT diagnostics tell us <strong>why</strong> controlled CADT works better than raw CADT.
      </p>

      <div class="mini-grid">
        <div class="metric-card">
          <h3>CADT Training Rows</h3>
          <p class="metric">{counts.get("cadt_train_rows", "n/a")}</p>
          <p>Current CADT rows in the materialized agency training split.</p>
        </div>
        <div class="metric-card">
          <h3>Reliability Mean</h3>
          <p class="metric">{_fmt(reliability_stats.get("mean", float("nan")))}</p>
          <p>Average CADT reliability score in the current split.</p>
        </div>
        <div class="metric-card">
          <h3>Current Participation Rate</h3>
          <p class="metric">{_fmt(weighting_stats.get("cadt_participation_rate", float("nan")))}</p>
          <p>The current materialized split keeps this fraction of selected CADT rows.</p>
        </div>
        <div class="metric-card">
          <h3>Strongest Correlation Notes</h3>
          <p class="metric">Top 3</p>
          <p>{html.escape(corr_summary)}</p>
        </div>
      </div>

      {_plot_card(
          "CADT Reliability Score Distribution",
          "plots/cadt_diagnostics/cadt_reliability_score_distribution.png",
          "This plot shows the distribution of row-level CADT reliability scores for the current materialized agency training split.",
          f"The mean reliability is about {_fmt(reliability_stats.get('mean', float('nan')))}. This tells us the CADT rows are not all equally strong. That is why the repository should not treat raw CADT as fully trusted data."
      )}

      {_plot_card(
          "CADT Participation Rate vs Final Test F1-Macro",
          "plots/cadt_diagnostics/cadt_participation_rate_vs_final_test_f1_macro.png",
          "This plot compares how much CADT is kept in training against the final human-only test F1-macro.",
          "The current diagnostics show that lower participation usually works better than letting too much CADT enter training. In simple words: some CADT helps, but too much CADT can start to hurt."
      )}

      {_plot_card(
          "CADT Weight vs Final Test F1-Macro",
          "plots/cadt_diagnostics/cadt_weight_vs_final_test_f1_macro.png",
          "This plot compares the CADT sample-weight strength against final human-only test F1-macro.",
          "The current relationship is clearly negative. Heavier CADT weighting tends to lower final test quality. This is one of the strongest signs that CADT must stay lower-trust than human rows."
      )}

      {_plot_card(
          "Min Domain Score vs Final Test F1-Macro",
          "plots/cadt_diagnostics/min_domain_score_vs_final_test_f1_macro.png",
          "This plot compares the minimum allowed domain similarity threshold against final human-only test F1-macro.",
          "This plot helps us see whether stronger filtering helps. If stronger filtering sits higher on the graph, that means keeping only more relevant CADT rows is helping the model generalize better."
      )}

      {_plot_card(
          "Max CADT Rows vs Final Test F1-Macro",
          "plots/cadt_diagnostics/max_cadt_rows_vs_final_test_f1_macro.png",
          "This plot compares the allowed CADT row cap against final human-only test F1-macro.",
          "This matters because the model is sensitive not only to CADT quality, but also to CADT volume. The row limit helps stop CADT from dominating the human signal."
      )}
    </section>

    <section class="section">
      <h2>10. Learning Curves</h2>
      <p>
        The learning curves show what happens round by round during federated training.
        Each plot contains three validation metrics: validation accuracy, validation F1-macro, and validation F1-weighted.
      </p>

      {_learning_curve_card(
          "Best Stable Baseline Learning Curve",
          learning_lookup["best iid"],
          "This curve belongs to the best stable IID baseline. It climbs smoothly and reaches its best point early, then stays close without a large later collapse. That is one reason this run is considered the most stable distributed baseline."
      )}

      {_learning_curve_card(
          "Best CADT-Aware Agency Learning Curve",
          learning_lookup["best human + CADT-lite refinement"],
          "This curve belongs to the recommended final CADT-aware agency setup. It climbs strongly and reaches the highest agency-side validation region among the final candidates. The final test gap is larger than the best IID baseline, but the final human-only test result is still the best among the agency CADT-aware cases."
      )}

      {_learning_curve_card(
          "Human-Only Agency Baseline Learning Curve",
          learning_lookup["best human-only agency"],
          "This curve is important because it is the clean human-only reference. It tells us what the agency mode can do without CADT support. We then compare raw CADT and CADT-lite against this baseline."
      )}
    </section>

    <section class="section">
      <h2>11. What The Results Mean In Simple English</h2>
      <div class="callout good">
        <strong>Finding 1:</strong> the FL pipeline works correctly and fairly. The saved trial-plan design and human-only validation/test policy make the comparisons credible.
      </div>
      <div class="callout good">
        <strong>Finding 2:</strong> IID and Dirichlet both give strong results, and their best runs have very small validation-test gaps. That means the best distributed baselines generalize well.
      </div>
      <div class="callout danger">
        <strong>Finding 3:</strong> raw CADT does not help by itself. In the current results, raw CADT makes the final human-only test result worse than the human-only agency baseline.
      </div>
      <div class="callout good">
        <strong>Finding 4:</strong> CADT helps only when it is controlled carefully. CADT-lite and CADT-lite refinement both improve over the human-only agency baseline, and the refined version is the strongest agency result.
      </div>
      <div class="callout">
        <strong>Finding 5:</strong> the final choice depends on the use case. If the goal is maximum stability, the best IID run is the safest baseline. If the goal is the best realistic CADT-aware agency setup, the refined CADT-lite run is the best fit.
      </div>
    </section>

    <section class="section">
      <h2>12. Final Conclusion</h2>
      <p>
        The repository shows a clear and careful result.
      </p>
      <p>
        Federated XGBoost works well in this project when the evaluation is fair and the search process is controlled.
        The best IID and Dirichlet runs show that the distributed pipeline can be stable and competitive.
      </p>
      <p>
        The agency results show something even more important:
        CADT is not automatically useful.
        Raw CADT can lower final human-only test quality.
        But when CADT is filtered, weighted, limited, and refined through CADT-lite, it becomes helpful.
      </p>
      <p>
        That is the main practical lesson from this repository.
        CADT should be used as controlled training support, not as a fully trusted replacement for human agency labels.
      </p>
    </section>

    <section class="section">
      <h2>13. Recommended Final FL Setup</h2>
      <p>
        The recommended final setup for the current realistic use case is:
      </p>
      <div class="mini-grid">
        <div class="metric-card">
          <h3>Run</h3>
          <p class="metric">{html.escape(recommended['run_name'])}</p>
          <p>The final recommended overall run.</p>
        </div>
        <div class="metric-card">
          <h3>Mode</h3>
          <p class="metric">{html.escape(recommended['mode'])}</p>
          <p>Agency mode with real source groups.</p>
        </div>
        <div class="metric-card">
          <h3>Nodes</h3>
          <p class="metric">{int(recommended['node_count'])}</p>
          <p>Four nodes: calyx, bezero, sylvera, and cadt.</p>
        </div>
        <div class="metric-card">
          <h3>Final Test F1</h3>
          <p class="metric">{_fmt(recommended['final_test_f1_macro'])}</p>
          <p>The strongest agency-side human-only final test F1-macro.</p>
        </div>
        <div class="metric-card">
          <h3>Validation F1</h3>
          <p class="metric">{_fmt(recommended['best_val_f1_macro'])}</p>
          <p>Strong validation result before final test.</p>
        </div>
        <div class="metric-card">
          <h3>F1 Gap</h3>
          <p class="metric">{_fmt(recommended['val_test_gap_f1_macro'])}</p>
          <p>Not the smallest gap overall, but acceptable for the strongest agency result.</p>
        </div>
      </div>

      <div class="callout good">
        <strong>Final recommendation:</strong> use the CADT-lite refinement agency setup when the goal is the best realistic agency + CADT workflow.
      </div>
      <div class="callout">
        <strong>Stability note:</strong> if the goal is the most stable distributed baseline regardless of the agency scenario, keep <code>{html.escape(best_iid['run_name'])}</code> as the reference baseline because its validation-test gap is much smaller.
      </div>
    </section>

    <section class="section footer">
      <p>
        Generated from the current repository analysis outputs in <code>artifacts/analysis_v1/</code>.
        The main reference tables and plots used in this HTML document are the same ones used in the Markdown analysis report.
      </p>
    </section>
  </main>
</body>
</html>
"""
    return html_doc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-dir", type=Path, default=ANALYSIS_DIR)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=OUTPUT_HTML)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    html_text = _build_html(args.analysis_dir, args.data_dir)
    args.out.write_text(html_text, encoding="utf-8")
    print(args.out.as_posix())


if __name__ == "__main__":
    main()
