"""CardioGuard AI — Heart Health Prediction System (Kaggle Cardiovascular Edition)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

APP_ROOT = Path(__file__).resolve().parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from src.data_loader import (
    FEATURE_COLUMNS,
    FEATURE_METADATA,
    PROCESSED_DATA_DIR,
    TARGET_COLUMN,
    inspect_raw_dataset,
    load_cleaned_dataset,
    load_raw_dataset,
)
from src.explainability import explain_single_patient
from src.model_training import MODELS_DIR, RESULTS_DIR
from src.prediction import load_best_pipeline, predict_patient_risk

st.set_page_config(
    page_title="CardioGuard AI — Heart Health Prediction System",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

BRAND_NAVY = "#0B2545"
BRAND_BLUE = "#1D4ED8"
BRAND_SKY = "#0284C7"
BRAND_TEAL = "#0D9488"
BRAND_AMBER = "#D97706"
BRAND_ROSE = "#E11D48"
CHART_PALETTE = [BRAND_NAVY, BRAND_BLUE, BRAND_SKY, BRAND_TEAL, BRAND_AMBER]
BLUE_BAR_SCALE = [[0.0, "#60A5FA"], [0.5, "#1D4ED8"], [1.0, "#0B2545"]]
TEAL_BAR_SCALE = [[0.0, "#2DD4BF"], [0.5, "#0D9488"], [1.0, "#115E59"]]
SKY_BAR_SCALE = [[0.0, "#38BDF8"], [0.5, "#0284C7"], [1.0, "#0C4A6E"]]

SVG_ICONS: Dict[str, str] = {
    "pulse": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 12h-4l-3 9L9 3l-3 9H2"/></svg>',
    "database": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/><path d="M3 12c0 1.66 4 3 9 3s9-1.34 9-3"/></svg>',
    "sliders": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/></svg>',
    "cpu": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/><line x1="20" y1="9" x2="23" y2="9"/><line x1="20" y1="14" x2="23" y2="14"/><line x1="1" y1="9" x2="4" y2="9"/><line x1="1" y1="14" x2="4" y2="14"/></svg>',
    "award": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="8" r="7"/><polyline points="8.21 13.89 7 23 12 20 17 23 15.79 13.88"/></svg>',
    "activity": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>',
    "shield": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>',
}


@st.cache_data
def load_css_text() -> str:
    css_path = APP_ROOT / "assets" / "custom_styles.css"
    return css_path.read_text(encoding="utf-8") if css_path.exists() else ""


def inject_custom_css() -> None:
    css_text = load_css_text()
    if css_text:
        st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)


@st.cache_data
def get_datasets():
    df_raw = load_raw_dataset()
    raw_info = inspect_raw_dataset(df_raw)
    df_clean = load_cleaned_dataset()
    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train_split.csv")
    test_df = pd.read_csv(PROCESSED_DATA_DIR / "test_split.csv")
    return df_raw, raw_info, df_clean, train_df, test_df


@st.cache_data
def get_eda_sample(df_clean: pd.DataFrame, n: int = 12000) -> pd.DataFrame:
    return df_clean.sample(n=min(n, len(df_clean)), random_state=42)


@st.cache_data
def get_evaluation_artifacts():
    comp_df = pd.read_csv(RESULTS_DIR / "model_comparison.csv")
    cv_df = pd.read_csv(RESULTS_DIR / "cv_results.csv")
    with open(RESULTS_DIR / "training_metadata.json", "r", encoding="utf-8") as f:
        train_meta = json.load(f)
    with open(RESULTS_DIR / "evaluation_details.json", "r", encoding="utf-8") as f:
        eval_details = json.load(f)
    rf_imp = pd.read_csv(RESULTS_DIR / "rf_feature_importance.csv")
    perm_imp = pd.read_csv(RESULTS_DIR / "permutation_importance.csv")
    shap_clin = pd.read_csv(RESULTS_DIR / "shap_clinical_importance.csv")
    shap_enc = pd.read_csv(RESULTS_DIR / "shap_encoded_importance.csv")
    with open(RESULTS_DIR / "explainability_meta.json", "r", encoding="utf-8") as f:
        explain_meta = json.load(f)
    return {
        "comp_df": comp_df,
        "cv_df": cv_df,
        "train_meta": train_meta,
        "eval_details": eval_details,
        "rf_imp": rf_imp,
        "perm_imp": perm_imp,
        "shap_clin": shap_clin,
        "shap_enc": shap_enc,
        "explain_meta": explain_meta,
    }


@st.cache_resource
def get_best_model():
    return load_best_pipeline(MODELS_DIR / "best_model.pkl")


@st.cache_data
def get_cohort_medians(df_clean: pd.DataFrame) -> Dict[str, list]:
    df_m = df_clean[["age_years", "height", "weight", "ap_hi", "ap_lo", TARGET_COLUMN]].copy()
    df_m["bmi"] = df_m["weight"] / ((df_m["height"] / 100.0) ** 2)
    cols = ["age_years", "bmi", "ap_hi", "ap_lo"]
    healthy_med = [float(df_m.loc[df_m[TARGET_COLUMN] == 0, c].median()) for c in cols]
    disease_med = [float(df_m.loc[df_m[TARGET_COLUMN] == 1, c].median()) for c in cols]
    return {"healthy": healthy_med, "disease": disease_med}


@st.cache_data
def get_test_patient_explanation(idx: int):
    _, _, _, train_df, test_df = get_datasets()
    X_train = train_df.drop(columns=[TARGET_COLUMN])
    X_test = test_df.drop(columns=[TARGET_COLUMN])
    y_test = test_df[TARGET_COLUMN]
    patient_row = X_test.iloc[[idx]]
    true_label = int(y_test.iloc[idx])
    pipeline = get_best_model()
    pred_prob = float(pipeline.predict_proba(patient_row)[0, 1])
    pred_cls = int(pipeline.predict(patient_row)[0])
    contrib_df, exp_type, _ = explain_single_patient(pipeline, X_train, patient_row)
    return true_label, pred_cls, pred_prob, contrib_df, exp_type


def render_page_header(eyebrow: str, title: str, subtitle: str, pill_text: str) -> None:
    st.markdown(
        f"""
        <div class="cg-page-header">
            <div>
                <div class="cg-eyebrow">{eyebrow}</div>
                <div class="cg-page-title">{title}</div>
                <div class="cg-page-subtitle">{subtitle}</div>
            </div>
            <div class="cg-header-pill">
                <span class="cg-status-dot"></span>{pill_text}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, subtitle: str = "") -> None:
    sub_html = f'<div class="cg-section-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f'<div class="cg-section-head"><h3>{title}</h3>{sub_html}</div>',
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, delta: str = "", icon_key: str = "activity") -> str:
    icon_svg = SVG_ICONS.get(icon_key, SVG_ICONS["activity"])
    delta_html = f'<div class="cg-kpi-delta">{delta}</div>' if delta else ""
    return (
        f'<div class="cg-kpi-card">'
        f'<div class="cg-kpi-top">'
        f'<span class="cg-kpi-label">{label}</span>'
        f'<span class="cg-kpi-icon">{icon_svg}</span>'
        f"</div>"
        f'<div class="cg-kpi-value">{value}</div>'
        f"{delta_html}"
        f"</div>"
    )


def render_medical_disclaimer() -> None:
    st.markdown(
        """
        <div class="cg-disclaimer">
            <strong>Medical Disclaimer:</strong> CardioGuard AI is developed strictly for educational
            and academic demonstration on the public Kaggle Cardiovascular Disease dataset
            (<em>n</em> = 70,000 raw; 68,597 cleaned). Predictions reflect statistical patterns in that
            cohort, are <strong>not</strong> clinically validated, and must never replace professional
            medical diagnosis or clinical judgment.
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_chart_theme(fig: go.Figure, height: int = 400) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=20, r=24, t=72, b=32),
        font=dict(family="Segoe UI, -apple-system, BlinkMacSystemFont, sans-serif", color=BRAND_NAVY, size=12),
        title=dict(
            x=0.01,
            y=0.96,
            xanchor="left",
            yanchor="top",
            font=dict(family="Segoe UI, -apple-system, BlinkMacSystemFont, sans-serif", size=15, color=BRAND_NAVY),
        ),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FBFF",
        hoverlabel=dict(bgcolor="#0B2545", font_size=12, font_color="#FFFFFF"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1,
            font=dict(color=BRAND_NAVY, size=11.5),
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor="#94A3B8",
        tickfont=dict(color="#1E324B", size=11.5),
        title_font=dict(color=BRAND_NAVY, size=12.5),
    )
    fig.update_yaxes(
        gridcolor="#E2E8F0",
        linecolor="#94A3B8",
        tickfont=dict(color="#1E324B", size=11.5),
        title_font=dict(color=BRAND_NAVY, size=12.5),
    )
    return fig


def render_chart(fig: go.Figure, height: int = 400) -> None:
    """Render Plotly chart with explicit light-theme styling."""
    st.plotly_chart(
        apply_chart_theme(fig, height=height),
        theme=None,
        width="stretch",
        config={"displayModeBar": "hover", "displaylogo": False},
    )


def render_home_page(raw_info: Dict[str, Any], df_clean: pd.DataFrame, artifacts: Dict[str, Any]) -> None:
    comp_df = artifacts["comp_df"]
    train_meta = artifacts["train_meta"]
    shap_clin = artifacts["shap_clin"]

    best_name = train_meta["best_model_name"]
    best_row = comp_df.loc[comp_df["Model"] == best_name].iloc[0]

    st.markdown(
        f"""
        <div class="cg-hero">
            <div class="cg-hero-badge">{SVG_ICONS['pulse']} &nbsp; CardioGuard AI • Large-Scale Clinical ML</div>
            <h1 class="cg-hero-title">Cardiovascular Disease Prediction & Explainable Analytics</h1>
            <p class="cg-hero-subtitle">
                End-to-end Machine Learning platform trained on the <strong>{raw_info['rows']:,}-record</strong>
                Kaggle Cardiovascular Disease dataset (<strong>{len(df_clean):,}</strong> cleaned medical examination records,
                <strong>{len(FEATURE_COLUMNS)}</strong> clinical & lifestyle features) across five tuned algorithms with SHAP explainability.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.markdown(
        render_kpi_card("Patient Cohort", f"{len(df_clean):,}", f"From {raw_info['rows']:,} raw records", "database"),
        unsafe_allow_html=True,
    )
    c2.markdown(
        render_kpi_card("Clinical Features", f"{len(FEATURE_COLUMNS)}", "Vitals, Labs & Lifestyle", "sliders"),
        unsafe_allow_html=True,
    )
    c3.markdown(
        render_kpi_card("Models Evaluated", f"{len(comp_df)}", "5-Fold Stratified CV", "cpu"),
        unsafe_allow_html=True,
    )
    c4.markdown(
        render_kpi_card("Best Model (CV)", best_name, f"CV AUC {best_row['CV_ROC_AUC_Mean']:.3f}", "award"),
        unsafe_allow_html=True,
    )
    c5.markdown(
        render_kpi_card(
            "Test ROC-AUC",
            f"{best_row['ROC-AUC']:.3f}",
            f"Acc {best_row['Accuracy']*100:.1f}% • F1 {best_row['F1-Score']:.3f}",
            "activity",
        ),
        unsafe_allow_html=True,
    )

    render_section_header(
        "Cohort Balance & Primary Clinical Drivers",
        f"Class balance across {len(df_clean):,} cleaned patient records and top global SHAP predictors.",
    )

    col_left, col_right = st.columns([1, 1.35])
    with col_left:
        target_counts = df_clean[TARGET_COLUMN].value_counts().sort_index()
        dist_df = pd.DataFrame(
            {
                "Status": ["No CVD (0)", "Cardiovascular Disease (1)"],
                "Patients": [int(target_counts.get(0, 0)), int(target_counts.get(1, 0))],
            }
        )
        fig_pie = px.pie(
            dist_df,
            names="Status",
            values="Patients",
            hole=0.60,
            color="Status",
            color_discrete_map={
                "No CVD (0)": BRAND_BLUE,
                "Cardiovascular Disease (1)": BRAND_ROSE,
            },
            title=f"Target Class Distribution (n = {len(df_clean):,})",
        )
        fig_pie.update_traces(
            textinfo="percent+value",
            textfont_size=13,
            marker=dict(line=dict(color="#FFFFFF", width=2)),
        )
        fig_pie.add_annotation(
            text=f"<b>{len(df_clean):,}</b><br>Patients",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=14, color=BRAND_NAVY),
        )
        render_chart(fig_pie, height=390)

    with col_right:
        top_shap = shap_clin.head(11).sort_values("Mean_Abs_SHAP", ascending=True)
        fig_imp = px.bar(
            top_shap,
            x="Mean_Abs_SHAP",
            y="Label",
            orientation="h",
            color="Mean_Abs_SHAP",
            color_continuous_scale=BLUE_BAR_SCALE,
            title=f"Clinical Indicators Driving {best_name} (Global SHAP)",
            labels={"Mean_Abs_SHAP": "Mean |SHAP Impact|", "Label": ""},
        )
        fig_imp.update_layout(coloraxis_showscale=False)
        render_chart(fig_imp, height=390)

    render_section_header(
        "Cross-Model Benchmark Snapshot",
        f"Untouched 20% test set (n = {train_meta['test_samples']:,}) performance across all five tuned algorithms.",
    )
    melt_df = comp_df.melt(
        id_vars="Model",
        value_vars=["Accuracy", "Recall (Sensitivity)", "F1-Score", "ROC-AUC"],
        var_name="Metric",
        value_name="Score",
    )
    fig_snap = px.bar(
        melt_df,
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        color_discrete_sequence=[BRAND_NAVY, BRAND_BLUE, BRAND_SKY, BRAND_TEAL],
        title="Test Set Performance Comparison Across Five Algorithms",
    )
    fig_snap.update_yaxes(range=[0, 1.05])
    render_chart(fig_snap, height=390)

    p1, p2, p3 = st.columns(3)
    with p1:
        st.markdown(
            f"""
            <div class="cg-card cg-card-accent-blue">
                <div class="cg-card-title">1. Outlier Audit & Zero Leakage</div>
                <p style="margin:0; font-size:0.9rem; color:#475569;">
                    Removed {raw_info['rows'] - len(df_clean):,} duplicate and implausible BP/body entries from
                    70,000 raw records, then fitted scaling & encoding strictly on {train_meta['train_samples']:,} training rows.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with p2:
        st.markdown(
            """
            <div class="cg-card cg-card-accent-sky">
                <div class="cg-card-title">2. Fair 5-Fold Selection</div>
                <p style="margin:0; font-size:0.9rem; color:#475569;">
                    All five algorithms are tuned on identical partitions and ranked by a 5-fold CV
                    composite of F1-Score, Sensitivity (Recall), and ROC-AUC.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with p3:
        st.markdown(
            """
            <div class="cg-card cg-card-accent-teal">
                <div class="cg-card-title">3. Transparent Clinical XAI</div>
                <p style="margin:0; font-size:0.9rem; color:#475569;">
                    Every individual risk prediction includes per-feature SHAP contributions and cohort
                    vital-sign benchmarks understandable to non-technical users.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_medical_disclaimer()


@st.fragment
def _record_browser_fragment(df_clean: pd.DataFrame) -> None:
    f1, f2, f3, f4 = st.columns(4)
    target_filter = f1.selectbox("Diagnosis Class", ["All", "No CVD (0)", "Cardiovascular Disease (1)"])
    gender_filter = f2.selectbox("Gender", ["All", "Female (1)", "Male (2)"])
    chol_filter = f3.selectbox(
        "Cholesterol Tier",
        ["All", "Normal (1)", "Above Normal (2)", "Well Above Normal (3)"],
    )
    age_range = f4.slider("Age Bracket (years)", int(df_clean["age_years"].min()), int(df_clean["age_years"].max()), (29, 65))
    search_query = st.text_input("Quick Search Across Filtered Records", "", placeholder="Filter by BP, weight, height, age (e.g. 140, 82, 58)...")

    filtered = df_clean
    mask = pd.Series(True, index=filtered.index)

    if target_filter == "No CVD (0)":
        mask &= filtered[TARGET_COLUMN] == 0
    elif target_filter == "Cardiovascular Disease (1)":
        mask &= filtered[TARGET_COLUMN] == 1

    if gender_filter == "Female (1)":
        mask &= filtered["gender"] == 1.0
    elif gender_filter == "Male (2)":
        mask &= filtered["gender"] == 2.0

    chol_lookup = {"Normal (1)": 1.0, "Above Normal (2)": 2.0, "Well Above Normal (3)": 3.0}
    if chol_filter in chol_lookup:
        mask &= filtered["cholesterol"] == chol_lookup[chol_filter]

    mask &= (filtered["age_years"] >= age_range[0]) & (filtered["age_years"] <= age_range[1])
    filtered = filtered.loc[mask]

    if search_query.strip():
        q = search_query.strip()
        sub = filtered.head(5000)
        str_mask = sub.astype(str).apply(lambda r: r.str.contains(q, case=False, na=False).any(), axis=1)
        filtered = sub.loc[str_mask]

    st.caption(f"Matched **{len(filtered):,}** of **{len(df_clean):,}** records (showing top 500 rows for fast rendering)")
    st.dataframe(filtered.head(500), width="stretch", height=390)


@st.fragment
def _feature_dist_fragment(df_sample: pd.DataFrame) -> None:
    selected_feat = st.selectbox(
        "Select Clinical Feature",
        FEATURE_COLUMNS,
        format_func=lambda c: f"{FEATURE_METADATA[c]['label']} ({c})",
    )
    df_viz = df_sample[[selected_feat, TARGET_COLUMN]].copy()
    df_viz["Diagnosis"] = df_viz[TARGET_COLUMN].map({0: "No CVD (0)", 1: "CVD Present (1)"})
    if FEATURE_METADATA[selected_feat]["kind"] == "numerical":
        fig_dist = px.histogram(
            df_viz,
            x=selected_feat,
            color="Diagnosis",
            marginal="box",
            barmode="overlay",
            opacity=0.72,
            color_discrete_map={"No CVD (0)": BRAND_BLUE, "CVD Present (1)": BRAND_ROSE},
            title=f"{FEATURE_METADATA[selected_feat]['label']} Distribution (12k Sample)",
        )
    else:
        choices = FEATURE_METADATA[selected_feat].get("choices", {})
        df_viz["Category"] = df_viz[selected_feat].map(lambda x: choices.get(x, str(x)))
        fig_dist = px.histogram(
            df_viz,
            x="Category",
            color="Diagnosis",
            barmode="group",
            color_discrete_map={"No CVD (0)": BRAND_BLUE, "CVD Present (1)": BRAND_ROSE},
            title=f"{FEATURE_METADATA[selected_feat]['label']} Breakdown (12k Sample)",
        )
    render_chart(fig_dist, height=440)


def render_dataset_explorer(df_raw: pd.DataFrame, raw_info: Dict[str, Any], df_clean: pd.DataFrame) -> None:
    render_page_header(
        "DATA INTELLIGENCE • KAGGLE CARDIOVASCULAR DATASET",
        "Dataset Explorer & Clinical Cohort Analytics",
        "Inspect 70,000 raw examination records, outlier cleaning, descriptive statistics, and clinical correlations.",
        f"{len(df_clean):,} Clean Records • {len(FEATURE_COLUMNS)} Features",
    )

    removed = len(df_raw) - len(df_clean)
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(render_kpi_card("Raw Dimensions", f"{raw_info['rows']:,} × {raw_info['columns']}", "cardio_train.csv", "database"), unsafe_allow_html=True)
    c2.markdown(render_kpi_card("Outliers & Dups Removed", f"{removed:,}", f"{removed/raw_info['rows']*100:.2f}% filtered out", "sliders"), unsafe_allow_html=True)
    c3.markdown(render_kpi_card("No CVD (Class 0)", f"{int((df_clean[TARGET_COLUMN]==0).sum()):,}", f"{(df_clean[TARGET_COLUMN]==0).mean()*100:.1f}% negative", "shield"), unsafe_allow_html=True)
    c4.markdown(render_kpi_card("CVD Present (Class 1)", f"{int((df_clean[TARGET_COLUMN]==1).sum()):,}", f"{(df_clean[TARGET_COLUMN]==1).mean()*100:.1f}% positive", "pulse"), unsafe_allow_html=True)

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)

    tab_preview, tab_stats, tab_viz = st.tabs(
        ["🔍 Interactive Record Browser", "📋 Schema & Data Quality Audit", "📊 Clinical Distributions & Correlations"]
    )

    with tab_preview:
        _record_browser_fragment(df_clean)

    with tab_stats:
        col_a, col_b = st.columns([1.35, 1])
        with col_a:
            render_section_header("11 Clinical & Lifestyle Features", "Input schema after converting age from days to years.")
            schema_rows = [
                {
                    "Feature": col,
                    "Clinical Indicator": FEATURE_METADATA[col]["label"],
                    "Type": FEATURE_METADATA[col]["kind"].title(),
                    "Unit / Scale": FEATURE_METADATA[col]["unit"],
                    "Description": FEATURE_METADATA[col]["description"],
                }
                for col in FEATURE_COLUMNS
            ]
            st.dataframe(pd.DataFrame(schema_rows), width="stretch", hide_index=True, height=430)

        with col_b:
            render_section_header("Raw Data Quality & Outlier Audit", "Cleaning rules applied before train-test split.")
            audit_df = pd.DataFrame(
                [
                    {"Check": "Raw Rows (cardio_train.csv)", "Count": raw_info["rows"]},
                    {"Check": "Null / Missing Values", "Count": raw_info["total_missing_values"]},
                    {"Check": "Exact Duplicate Rows (excl. id)", "Count": raw_info["duplicate_rows_excl_id"]},
                    {"Check": "Implausible BP (ap_hi/ap_lo or ap_lo>=ap_hi)", "Count": raw_info["bp_outliers"]},
                    {"Check": "Implausible Height (<120 or >220 cm) / Weight (<30 kg)", "Count": raw_info["body_outliers"]},
                    {"Check": "Final Cleaned Records", "Count": len(df_clean)},
                ]
            )
            st.dataframe(audit_df, width="stretch", hide_index=True, height=430)

        render_section_header("Descriptive Statistics", f"Summary across all {len(df_clean):,} cleaned examination records.")
        st.dataframe(df_clean[FEATURE_COLUMNS].describe().T.round(2), width="stretch")

    with tab_viz:
        df_sample = get_eda_sample(df_clean)
        v1, v2 = st.columns(2)
        with v1:
            _feature_dist_fragment(df_sample)

        with v2:
            corr = df_clean[FEATURE_COLUMNS + [TARGET_COLUMN]].corr().round(2)
            fig_corr = px.imshow(
                corr,
                text_auto=True,
                aspect="auto",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title=f"Pearson Correlation Heatmap (n = {len(df_clean):,})",
            )
            render_chart(fig_corr, height=490)

        render_section_header("Cardiovascular Disease Prevalence by Age Bracket & Gender")
        df_age = df_clean[["age_years", "gender", TARGET_COLUMN]].copy()
        df_age["Age Group"] = pd.cut(
            df_age["age_years"],
            bins=[25, 40, 45, 50, 55, 60, 70],
            labels=["29–40", "41–45", "46–50", "51–55", "56–60", "61–65"],
        )
        df_age["Gender"] = df_age["gender"].map({1.0: "Female", 2.0: "Male"})
        grp = (
            df_age.groupby(["Age Group", "Gender"], observed=False)[TARGET_COLUMN]
            .agg(["mean", "count"])
            .reset_index()
        )
        grp["Prevalence (%)"] = (grp["mean"] * 100).round(1)
        fig_age_sex = px.bar(
            grp,
            x="Age Group",
            y="Prevalence (%)",
            color="Gender",
            barmode="group",
            text="Prevalence (%)",
            color_discrete_map={"Female": "#60A5FA", "Male": BRAND_NAVY},
            title="CVD Prevalence (%) Across Age Brackets & Gender",
        )
        render_chart(fig_age_sex, height=390)


@st.fragment
def _cm_inspector_fragment(comp_df: pd.DataFrame, eval_details: Dict[str, Any], train_meta: Dict[str, Any]) -> None:
    selected_model = st.selectbox("Select Model to Inspect", comp_df["Model"].tolist())
    cm = np.array(eval_details["confusion_matrices"][selected_model])
    rep = eval_details["classification_reports"][selected_model]

    c_left, c_right = st.columns([1, 1.3])
    with c_left:
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=["Pred: No CVD (0)", "Pred: CVD (1)"],
            y=["Actual: No CVD (0)", "Actual: CVD (1)"],
            color_continuous_scale=[[0.0, "#EFF6FF"], [0.5, "#60A5FA"], [1.0, "#1E40AF"]],
            title=f"Confusion Matrix — {selected_model}",
        )
        fig_cm.update_traces(textfont=dict(size=15))
        fig_cm.update_layout(coloraxis_showscale=False)
        render_chart(fig_cm, height=380)

    with c_right:
        st.markdown(f"**Classification Report — {selected_model}**")
        st.dataframe(pd.DataFrame(rep).T.round(3), width="stretch")
        st.markdown("**Tuned Hyperparameters (`GridSearchCV`)**")
        st.json(train_meta["best_hyperparameters"][selected_model])


def render_model_performance(artifacts: Dict[str, Any]) -> None:
    comp_df = artifacts["comp_df"]
    cv_df = artifacts["cv_df"]
    train_meta = artifacts["train_meta"]
    eval_details = artifacts["eval_details"]

    best_name = train_meta["best_model_name"]
    best_row = comp_df.loc[comp_df["Model"] == best_name].iloc[0]
    n_test = train_meta["test_samples"]
    n_train = train_meta["train_samples"]

    render_page_header(
        "BENCHMARKING • 5-FOLD STRATIFIED CV & TEST EVALUATION",
        "Model Performance Leaderboard",
        f"Compare all five tuned algorithms on identical partitions ({n_train:,} train / {n_test:,} untouched test).",
        f"Champion: {best_name}",
    )

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.markdown(render_kpi_card("Best Model (CV)", best_name, "CV Composite Top", "award"), unsafe_allow_html=True)
    m2.markdown(render_kpi_card("Test Accuracy", f"{best_row['Accuracy']*100:.2f}%", f"n = {n_test:,} test", "activity"), unsafe_allow_html=True)
    m3.markdown(render_kpi_card("Sensitivity (Recall)", f"{best_row['Recall (Sensitivity)']*100:.2f}%", "Positive detection", "pulse"), unsafe_allow_html=True)
    m4.markdown(render_kpi_card("Specificity", f"{best_row['Specificity']*100:.2f}%", "Negative clearance", "shield"), unsafe_allow_html=True)
    m5.markdown(render_kpi_card("Test F1-Score", f"{best_row['F1-Score']:.3f}", f"Precision {best_row['Precision']*100:.1f}%", "sliders"), unsafe_allow_html=True)
    m6.markdown(render_kpi_card("Test ROC-AUC", f"{best_row['ROC-AUC']:.3f}", f"CV AUC {best_row['CV_ROC_AUC_Mean']:.3f}", "cpu"), unsafe_allow_html=True)

    render_section_header(
        f"Untouched Test Set Leaderboard (n = {n_test:,})",
        "Sorted by 5-fold cross-validation composite score (F1, Recall, ROC-AUC) on the training partition.",
    )
    display_cols = [
        "Model",
        "Accuracy",
        "Precision",
        "Recall (Sensitivity)",
        "F1-Score",
        "Specificity",
        "ROC-AUC",
        "PR-AUC",
        "CV_ROC_AUC_Mean",
        "CV_F1_Mean",
    ]
    st.dataframe(
        comp_df[display_cols].copy(),
        width="stretch",
        hide_index=True,
        column_config={
            "Accuracy": st.column_config.ProgressColumn("Accuracy", min_value=0.0, max_value=1.0, format="%.4f"),
            "Precision": st.column_config.NumberColumn("Precision", format="%.4f"),
            "Recall (Sensitivity)": st.column_config.ProgressColumn("Recall (Sens.)", min_value=0.0, max_value=1.0, format="%.4f"),
            "F1-Score": st.column_config.ProgressColumn("F1-Score", min_value=0.0, max_value=1.0, format="%.4f"),
            "Specificity": st.column_config.NumberColumn("Specificity", format="%.4f"),
            "ROC-AUC": st.column_config.ProgressColumn("ROC-AUC", min_value=0.0, max_value=1.0, format="%.4f"),
            "PR-AUC": st.column_config.NumberColumn("PR-AUC", format="%.4f"),
            "CV_ROC_AUC_Mean": st.column_config.NumberColumn("CV ROC-AUC", format="%.4f"),
            "CV_F1_Mean": st.column_config.NumberColumn("CV F1", format="%.4f"),
        },
    )

    tab_charts, tab_curves, tab_cm, tab_cv = st.tabs(
        ["📊 Test Metrics Chart", "📉 ROC & PR Curves", "🧮 Confusion Matrices & Reports", "🔁 5-Fold Cross-Validation"]
    )

    with tab_charts:
        metric_cols = ["Accuracy", "Precision", "Recall (Sensitivity)", "F1-Score", "Specificity", "ROC-AUC"]
        melted = comp_df.melt(id_vars="Model", value_vars=metric_cols, var_name="Metric", value_name="Score")
        fig_bar = px.bar(
            melted,
            x="Metric",
            y="Score",
            color="Model",
            barmode="group",
            color_discrete_sequence=CHART_PALETTE,
            title="Test Set Performance Metrics Across Five Algorithms",
        )
        fig_bar.update_yaxes(range=[0, 1.05])
        render_chart(fig_bar, height=440)

    with tab_curves:
        col_r, col_p = st.columns(2)
        curve_palette = [BRAND_BLUE, BRAND_SKY, BRAND_TEAL, BRAND_AMBER, BRAND_ROSE]
        with col_r:
            fig_roc = go.Figure()
            for idx, (m_name, rdata) in enumerate(eval_details["roc_curves"].items()):
                fig_roc.add_trace(
                    go.Scatter(
                        x=rdata["fpr"],
                        y=rdata["tpr"],
                        mode="lines",
                        name=f"{m_name} ({rdata['auc']:.3f})",
                        line=dict(width=2.6, color=curve_palette[idx % len(curve_palette)]),
                    )
                )
            fig_roc.add_trace(
                go.Scatter(
                    x=[0, 1], y=[0, 1], mode="lines", name="Random Baseline",
                    line=dict(dash="dash", color="#94A3B8", width=1.5),
                )
            )
            fig_roc.update_layout(
                title="ROC Curves (Test Set)",
                xaxis_title="False Positive Rate (1 - Specificity)",
                yaxis_title="True Positive Rate (Sensitivity)",
            )
            render_chart(fig_roc, height=440)

        with col_p:
            fig_pr = go.Figure()
            for idx, (m_name, pdata) in enumerate(eval_details["pr_curves"].items()):
                fig_pr.add_trace(
                    go.Scatter(
                        x=pdata["recall"],
                        y=pdata["precision"],
                        mode="lines",
                        name=f"{m_name} (AP={pdata['ap']:.3f})",
                        line=dict(width=2.6, color=curve_palette[idx % len(curve_palette)]),
                    )
                )
            fig_pr.update_layout(
                title="Precision-Recall Curves (Test Set)",
                xaxis_title="Recall (Sensitivity)",
                yaxis_title="Precision",
            )
            render_chart(fig_pr, height=440)

    with tab_cm:
        _cm_inspector_fragment(comp_df, eval_details, train_meta)

    with tab_cv:
        cv_show = cv_df.copy()
        for col in cv_show.columns[1:]:
            cv_show[col] = cv_show[col].round(4)
        st.dataframe(cv_show, width="stretch", hide_index=True)

        fig_cv = go.Figure()
        fig_cv.add_trace(
            go.Bar(
                name="CV ROC-AUC", x=cv_df["Model"], y=cv_df["CV_ROC_AUC_Mean"],
                error_y=dict(type="data", array=cv_df["CV_ROC_AUC_Std"]), marker_color=BRAND_BLUE,
            )
        )
        fig_cv.add_trace(
            go.Bar(
                name="CV F1-Score", x=cv_df["Model"], y=cv_df["CV_F1_Mean"],
                error_y=dict(type="data", array=cv_df["CV_F1_Std"]), marker_color=BRAND_SKY,
            )
        )
        fig_cv.add_trace(
            go.Bar(
                name="CV Recall", x=cv_df["Model"], y=cv_df["CV_Recall_Mean"],
                error_y=dict(type="data", array=cv_df["CV_Recall_Std"]), marker_color=BRAND_TEAL,
            )
        )
        fig_cv.update_layout(
            barmode="group",
            title=f"5-Fold Stratified Cross-Validation (Mean ± Std on Training Set, n = {n_train:,})",
            yaxis=dict(range=[0, 1.05]),
        )
        render_chart(fig_cv, height=440)

    col_note1, col_note2 = st.columns(2)
    with col_note1:
        st.markdown(
            """
            <div class="cg-card cg-card-accent-blue">
                <div class="cg-card-title">Clinical Importance of Sensitivity & Specificity</div>
                <p style="margin:0; font-size:0.9rem; line-height:1.55;">
                    <strong>Sensitivity (Recall)</strong> reflects how reliably the classifier flags individuals
                    with cardiovascular disease indicators (reducing missed cases). <strong>Specificity</strong>
                    measures how accurately low-risk individuals are cleared (limiting false alarms). Evaluating
                    both alongside ROC-AUC gives a balanced screening view.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_note2:
        st.markdown(
            f"""
            <div class="cg-card cg-card-accent-sky">
                <div class="cg-card-title">Large-Cohort Modeling Characteristics (n = {n_train + n_test:,})</div>
                <p style="margin:0; font-size:0.9rem; line-height:1.55;">
                    Compared with tiny cohorts, <strong>{n_test:,}</strong> test samples yield very low CV standard
                    deviation across folds, allowing tree ensembles (XGBoost / Random Forest) to learn nonlinear
                    blood pressure, age, and cholesterol interactions—while still requiring external clinical validation.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


@st.fragment
def _prediction_studio_fragment(df_clean: pd.DataFrame, train_df: pd.DataFrame, best_name: str) -> None:
    render_section_header(
        "Quick Clinical Scenarios (Optional Presets)",
        "Load a representative examination profile or enter custom measurements below.",
    )
    pr1, pr2, pr3, pr4 = st.columns(4)
    if pr1.button("💚 Healthy Baseline", width="stretch"):
        st.session_state["preset"] = {
            "age_years": 38, "gender": 1.0, "height": 164, "weight": 60.0,
            "ap_hi": 112, "ap_lo": 72, "cholesterol": 1.0, "gluc": 1.0,
            "smoke": 0.0, "alco": 0.0, "active": 1.0,
        }
    if pr2.button("🟡 Borderline Profile", width="stretch"):
        st.session_state["preset"] = {
            "age_years": 53, "gender": 2.0, "height": 172, "weight": 82.0,
            "ap_hi": 132, "ap_lo": 85, "cholesterol": 2.0, "gluc": 1.0,
            "smoke": 0.0, "alco": 0.0, "active": 1.0,
        }
    if pr3.button("🔴 High-Risk Cardiac", width="stretch"):
        st.session_state["preset"] = {
            "age_years": 62, "gender": 2.0, "height": 170, "weight": 94.0,
            "ap_hi": 162, "ap_lo": 100, "cholesterol": 3.0, "gluc": 2.0,
            "smoke": 1.0, "alco": 1.0, "active": 0.0,
        }
    if pr4.button("↺ Reset Defaults", width="stretch"):
        st.session_state.pop("preset", None)

    preset = st.session_state.get("preset", {})

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3, gap="medium")

        with col1:
            st.markdown(
                """
                <div class="cg-panel-header">
                    <div class="cg-panel-title">1. Demographics & Anthropometrics</div>
                    <div class="cg-panel-desc">Patient age, biological sex, height, and weight</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            age_years = st.number_input(
                "Age (years)",
                min_value=18, max_value=100, value=int(preset.get("age_years", 53)), step=1,
                help="Patient age in years (Kaggle dataset range: ~30–65 years).",
            )
            gender = st.radio(
                "Biological Gender",
                options=[1.0, 2.0],
                index=0 if preset.get("gender", 1.0) == 1.0 else 1,
                format_func=lambda v: "Female (1)" if v == 1.0 else "Male (2)",
                horizontal=True,
            )
            height = st.number_input(
                "Height (cm)",
                min_value=120, max_value=220, value=int(preset.get("height", 165)), step=1,
            )
            weight = st.number_input(
                "Weight (kg)",
                min_value=30.0, max_value=200.0, value=float(preset.get("weight", 72.0)), step=0.5,
            )

        with col2:
            st.markdown(
                """
                <div class="cg-panel-header">
                    <div class="cg-panel-title">2. Blood Pressure & Lab Tiers</div>
                    <div class="cg-panel-desc">Hemodynamic readings and metabolic biomarkers</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            ap_hi = st.number_input(
                "Systolic Blood Pressure — ap_hi (mm Hg)",
                min_value=60, max_value=250, value=int(preset.get("ap_hi", 120)), step=1,
                help="Upper blood pressure reading (must be > diastolic BP).",
            )
            ap_lo = st.number_input(
                "Diastolic Blood Pressure — ap_lo (mm Hg)",
                min_value=30, max_value=180, value=int(preset.get("ap_lo", 80)), step=1,
                help="Lower blood pressure reading (must be < systolic BP).",
            )
            chol_opts = [1.0, 2.0, 3.0]
            cholesterol = st.selectbox(
                "Cholesterol Level",
                options=chol_opts,
                index=chol_opts.index(preset.get("cholesterol", 1.0)),
                format_func=lambda v: FEATURE_METADATA["cholesterol"]["choices"][v],
            )
            gluc_opts = [1.0, 2.0, 3.0]
            gluc = st.selectbox(
                "Glucose Level",
                options=gluc_opts,
                index=gluc_opts.index(preset.get("gluc", 1.0)),
                format_func=lambda v: FEATURE_METADATA["gluc"]["choices"][v],
            )

        with col3:
            st.markdown(
                """
                <div class="cg-panel-header">
                    <div class="cg-panel-title">3. Lifestyle Indicators</div>
                    <div class="cg-panel-desc">Self-reported cardiovascular behavioral factors</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            smoke = st.radio(
                "Smoking Status",
                options=[0.0, 1.0],
                index=0 if preset.get("smoke", 0.0) == 0.0 else 1,
                format_func=lambda v: "Non-Smoker (0)" if v == 0.0 else "Smoker (1)",
                horizontal=True,
            )
            alco = st.radio(
                "Alcohol Intake",
                options=[0.0, 1.0],
                index=0 if preset.get("alco", 0.0) == 0.0 else 1,
                format_func=lambda v: "No (0)" if v == 0.0 else "Yes (1)",
                horizontal=True,
            )
            active = st.radio(
                "Regular Physical Activity",
                options=[1.0, 0.0],
                index=0 if preset.get("active", 1.0) == 1.0 else 1,
                format_func=lambda v: "Active (1)" if v == 1.0 else "Inactive (0)",
                horizontal=True,
            )
            computed_bmi = weight / ((height / 100.0) ** 2)
            st.caption(f"Calculated BMI (reference): **{computed_bmi:.1f} kg/m²** | Pulse Pressure: **{ap_hi - ap_lo} mm Hg**")

        st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
        btn_col1, btn_col2, btn_col3 = st.columns([1.2, 1.6, 1.2])
        with btn_col2:
            submitted = st.form_submit_button("Analyze Clinical Indicators & Predict", type="primary", width="stretch")

    if submitted:
        raw_inputs = {
            "age_years": float(age_years),
            "gender": gender,
            "height": float(height),
            "weight": float(weight),
            "ap_hi": float(ap_hi),
            "ap_lo": float(ap_lo),
            "cholesterol": cholesterol,
            "gluc": gluc,
            "smoke": smoke,
            "alco": alco,
            "active": active,
        }

        pipeline = get_best_model()
        X_train = train_df.drop(columns=[TARGET_COLUMN])
        result = predict_patient_risk(raw_inputs, pipeline=pipeline, X_train=X_train)

        if not result["valid"]:
            for err in result["errors"]:
                st.error(err)
            return

        prob_pos = result["prob_disease"] * 100.0
        prob_neg = result["prob_no_disease"] * 100.0

        if result["predicted_class"] == 1:
            st.markdown(
                f"""
                <div class="cg-result-positive">
                    <div class="cg-result-header">
                        <div class="cg-result-title" style="color:#991B1B;">⚠️ Heart Disease Indicators Detected</div>
                        <span class="cg-result-badge" style="background:#FEE2E2; color:#991B1B;">{result['risk_tier']}</span>
                    </div>
                    <div class="cg-result-metrics" style="color:#7F1D1D;">
                        <span><strong>Cardiovascular Risk Probability:</strong> {prob_pos:.1f}%</span>
                        <span><strong>No-Disease Probability:</strong> {prob_neg:.1f}%</span>
                        <span><strong>Decision Threshold:</strong> 50.0%</span>
                        <span><strong>Pipeline:</strong> {best_name}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="cg-result-negative">
                    <div class="cg-result-header">
                        <div class="cg-result-title" style="color:#065F46;">✅ No Heart Disease Detected</div>
                        <span class="cg-result-badge" style="background:#D1FAE5; color:#065F46;">{result['risk_tier']}</span>
                    </div>
                    <div class="cg-result-metrics" style="color:#064E3B;">
                        <span><strong>No-Disease Probability:</strong> {prob_neg:.1f}%</span>
                        <span><strong>Cardiovascular Risk Probability:</strong> {prob_pos:.1f}%</span>
                        <span><strong>Decision Threshold:</strong> 50.0%</span>
                        <span><strong>Pipeline:</strong> {best_name}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        v_col1, v_col2, v_col3 = st.columns([1, 1.15, 1.35])

        with v_col1:
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=prob_pos,
                    number={"suffix": "%", "valueformat": ".1f", "font": {"size": 34, "color": BRAND_NAVY}},
                    title={"text": "Risk Probability Score", "font": {"size": 15, "color": BRAND_NAVY}},
                    gauge={
                        "axis": {"range": [0, 100], "tickwidth": 1},
                        "bar": {"color": BRAND_ROSE if result["predicted_class"] == 1 else BRAND_TEAL},
                        "bgcolor": "#F8FAFC",
                        "steps": [
                            {"range": [0, 45], "color": "#DCFCE7"},
                            {"range": [45, 70], "color": "#FEF3C7"},
                            {"range": [70, 100], "color": "#FEE2E2"},
                        ],
                        "threshold": {
                            "line": {"color": BRAND_NAVY, "width": 3},
                            "thickness": 0.8,
                            "value": 50,
                        },
                    },
                )
            )
            render_chart(fig_gauge, height=350)

        with v_col2:
            bench_labels = ["Age (yr)", "BMI", "Systolic BP", "Diastolic BP"]
            pat_bmi = raw_inputs["weight"] / ((raw_inputs["height"] / 100.0) ** 2)
            pat_vals = [raw_inputs["age_years"], pat_bmi, raw_inputs["ap_hi"], raw_inputs["ap_lo"]]
            medians = get_cohort_medians(df_clean)

            fig_bench = go.Figure()
            fig_bench.add_trace(go.Bar(name="This Patient", x=bench_labels, y=pat_vals, marker_color=BRAND_BLUE))
            fig_bench.add_trace(go.Bar(name="Healthy Median", x=bench_labels, y=medians["healthy"], marker_color=BRAND_TEAL))
            fig_bench.add_trace(go.Bar(name="CVD Median", x=bench_labels, y=medians["disease"], marker_color=BRAND_ROSE))
            fig_bench.update_layout(
                barmode="group",
                title="Patient Vitals vs Cohort Medians",
                yaxis_title="Clinical Measurement",
            )
            render_chart(fig_bench, height=350)

        with v_col3:
            contrib_df = result["contributions"].head(9).sort_values("SHAP_Contribution", ascending=True)
            colors = [BRAND_ROSE if v >= 0 else BRAND_BLUE for v in contrib_df["SHAP_Contribution"]]
            fig_contrib = go.Figure(
                go.Bar(
                    x=contrib_df["SHAP_Contribution"],
                    y=[
                        f"{r['Clinical_Indicator']} ({r['Patient_Value']})"
                        for _, r in contrib_df.iterrows()
                    ],
                    orientation="h",
                    marker_color=colors,
                )
            )
            fig_contrib.update_layout(
                title=f"Top Contributing Factors ({result['explainer_type']})",
                xaxis_title="SHAP Impact (+ Increases Risk / - Protective)",
            )
            render_chart(fig_contrib, height=350)

        st.info(result["explanation_text"])

        with st.expander("View Full 11-Feature SHAP Contribution Breakdown"):
            show_c = result["contributions"][
                ["Clinical_Indicator", "Patient_Value", "SHAP_Contribution", "Direction"]
            ].copy()
            show_c["SHAP_Contribution"] = show_c["SHAP_Contribution"].round(4)
            st.dataframe(show_c, width="stretch", hide_index=True)


def render_prediction_page(df_clean: pd.DataFrame, train_df: pd.DataFrame, artifacts: Dict[str, Any]) -> None:
    best_name = artifacts["train_meta"]["best_model_name"]
    render_page_header(
        "CLINICAL INFERENCE STUDIO • REAL-TIME EXPLAINABILITY",
        "Heart Disease Risk Assessment",
        f"Enter 11 validated clinical & lifestyle indicators for instant inference via the saved {best_name} pipeline.",
        f"Active Pipeline: {best_name}",
    )
    _prediction_studio_fragment(df_clean, train_df, best_name)
    render_medical_disclaimer()


@st.fragment
def _patient_inspector_fragment(test_df: pd.DataFrame, best_name: str) -> None:
    max_idx = min(99, len(test_df) - 1)
    idx = st.slider(f"Select Untouched Test Patient Index (0–{max_idx})", 0, max_idx, 0)
    true_label, pred_cls, pred_prob, contrib_df, exp_type = get_test_patient_explanation(idx)

    m1, m2, m3 = st.columns(3)
    m1.markdown(render_kpi_card("Ground Truth", "CVD Present (1)" if true_label == 1 else "No CVD (0)", f"Test Patient #{idx}", "database"), unsafe_allow_html=True)
    m2.markdown(render_kpi_card("Model Prediction", "CVD Present (1)" if pred_cls == 1 else "No CVD (0)", "Match" if pred_cls == true_label else "Mismatch", "pulse"), unsafe_allow_html=True)
    m3.markdown(render_kpi_card("Predicted Risk", f"{pred_prob * 100:.1f}%", f"Model: {best_name}", "activity"), unsafe_allow_html=True)

    plot_df = contrib_df.sort_values("SHAP_Contribution", ascending=True)
    colors = [BRAND_ROSE if v >= 0 else BRAND_BLUE for v in plot_df["SHAP_Contribution"]]

    fig_ind = go.Figure(
        go.Bar(
            x=plot_df["SHAP_Contribution"],
            y=[f"{r['Clinical_Indicator']} = {r['Patient_Value']}" for _, r in plot_df.iterrows()],
            orientation="h",
            marker_color=colors,
        )
    )
    fig_ind.update_layout(
        title=f"Test Patient #{idx} — Local SHAP Contributions ({exp_type})",
        xaxis_title="SHAP Contribution (+ Increases Risk / - Decreases Risk)",
    )
    render_chart(fig_ind, height=470)


def render_explainability_page(test_df: pd.DataFrame, artifacts: Dict[str, Any]) -> None:
    rf_imp = artifacts["rf_imp"]
    perm_imp = artifacts["perm_imp"]
    shap_clin = artifacts["shap_clin"]
    shap_enc = artifacts["shap_enc"]
    explain_meta = artifacts["explain_meta"]
    best_name = artifacts["train_meta"]["best_model_name"]

    render_page_header(
        "EXPLAINABLE AI • GLOBAL & PATIENT-LEVEL INTERPRETABILITY",
        "Model Explainability Studio",
        "Compare Random Forest Gini, Test Permutation, and SHAP feature attributions across 11 clinical indicators.",
        f"SHAP Engine: {explain_meta['explainer_type']}",
    )

    k1, k2, k3 = st.columns(3)
    k1.markdown(render_kpi_card("Top SHAP Feature", explain_meta["top_shap_features"][0], f"#2: {explain_meta['top_shap_features'][1]}", "award"), unsafe_allow_html=True)
    k2.markdown(render_kpi_card("Top Permutation Feature", explain_meta["top_permutation_features"][0], f"#2: {explain_meta['top_permutation_features'][1]}", "sliders"), unsafe_allow_html=True)
    k3.markdown(render_kpi_card("Top Random Forest Feature", explain_meta["top_rf_features"][0], f"#2: {explain_meta['top_rf_features'][1]}", "cpu"), unsafe_allow_html=True)

    st.info(
        "**Statistical Interpretation Notice:** Feature importance and SHAP attributions quantify predictive "
        "associations learned from the Kaggle Cardiovascular Disease cohort. They do **not** prove medical causation."
    )

    tab_global, tab_shap_img, tab_patient = st.tabs(
        ["📊 Multi-Method Importance", "🐝 SHAP Beeswarm Summary", "🔎 Test Patient Case Inspector"]
    )

    with tab_global:
        c1, c2 = st.columns(2)
        with c1:
            fig_rf = px.bar(
                rf_imp.sort_values("Importance", ascending=True),
                x="Importance",
                y="Label",
                orientation="h",
                color="Importance",
                color_continuous_scale=BLUE_BAR_SCALE,
                title="Random Forest Gini Feature Importance (11 Indicators)",
                labels={"Label": ""},
            )
            fig_rf.update_layout(coloraxis_showscale=False)
            render_chart(fig_rf, height=440)

        with c2:
            perm_sorted = perm_imp.sort_values("Importance_Mean", ascending=True)
            fig_perm = go.Figure(
                go.Bar(
                    x=perm_sorted["Importance_Mean"],
                    y=perm_sorted["Label"],
                    orientation="h",
                    error_x=dict(type="data", array=perm_sorted["Importance_Std"]),
                    marker_color=BRAND_SKY,
                )
            )
            fig_perm.update_layout(
                title=f"Permutation Importance on Test Sample ({best_name}, ROC-AUC Drop)",
                xaxis_title="Mean ROC-AUC Decrease When Shuffled",
            )
            render_chart(fig_perm, height=440)

        c3, c4 = st.columns(2)
        with c3:
            fig_sc = px.bar(
                shap_clin.sort_values("Mean_Abs_SHAP", ascending=True),
                x="Mean_Abs_SHAP",
                y="Label",
                orientation="h",
                color="Mean_Abs_SHAP",
                color_continuous_scale=TEAL_BAR_SCALE,
                title=f"Global SHAP Importance — Clinical Level ({explain_meta['explainer_type']})",
                labels={"Label": ""},
            )
            fig_sc.update_layout(coloraxis_showscale=False)
            render_chart(fig_sc, height=440)

        with c4:
            fig_se = px.bar(
                shap_enc.head(12).sort_values("Mean_Abs_SHAP", ascending=True),
                x="Mean_Abs_SHAP",
                y="Label",
                orientation="h",
                color="Mean_Abs_SHAP",
                color_continuous_scale=SKY_BAR_SCALE,
                title="Top Encoded Signals (SHAP)",
                labels={"Label": ""},
            )
            fig_se.update_layout(coloraxis_showscale=False)
            render_chart(fig_se, height=440)

    with tab_shap_img:
        col_img, col_guide = st.columns([1.45, 1])
        with col_img:
            shap_plot_path = RESULTS_DIR / "evaluation_plots" / "shap_summary.png"
            if shap_plot_path.exists():
                st.image(
                    str(shap_plot_path),
                    caption=f"SHAP Beeswarm Summary ({best_name}, {explain_meta['explainer_type']} on Test Sample)",
                    width="stretch",
                )
        with col_guide:
            st.markdown(
                """
                <div class="cg-card cg-card-accent-blue">
                    <div class="cg-card-title">Reading the SHAP Beeswarm Plot</div>
                    <ul style="font-size:0.9rem; line-height:1.65; padding-left:1.1rem;">
                        <li><strong>Vertical Order:</strong> Features are ranked from highest to lowest overall predictive impact.</li>
                        <li><strong>Horizontal Position:</strong> Points right of <code>0.0</code> push predictions toward CVD (1); points left push toward No CVD (0).</li>
                        <li><strong>Color Encoding:</strong> Red indicates higher feature values (e.g., higher systolic BP, older age, elevated cholesterol); blue indicates lower values.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with tab_patient:
        _patient_inspector_fragment(test_df, best_name)


def render_about_page(raw_info: Dict[str, Any], df_clean: pd.DataFrame, artifacts: Dict[str, Any]) -> None:
    train_meta = artifacts["train_meta"]
    render_page_header(
        "DOCUMENTATION • ARCHITECTURE & METHODOLOGY",
        "About CardioGuard AI",
        "End-to-end Healthcare Machine Learning system trained on the 70,000-record Kaggle Cardiovascular Disease dataset.",
        f"Kaggle CVD • {len(df_clean):,} Clean Rows",
    )

    render_section_header("End-to-End System Architecture", "Six-stage pipeline from raw medical exam data to explainable real-time prediction.")
    steps = [
        ("1", "Raw Ingestion", f"Kaggle cardio_train.csv ({raw_info['rows']:,}×{raw_info['columns']})"),
        ("2", "Outlier Audit", f"Clean BP/body anomalies -> {len(df_clean):,} rows"),
        ("3", "Stratified Split", f"80:20 split ({train_meta['train_samples']:,} / {train_meta['test_samples']:,})"),
        ("4", "5-Fold CV Tuning", "GridSearchCV across LR, RF, XGBoost, KNN & DNN"),
        ("5", "XAI Layer", "Gini, Permutation & SHAP explanations"),
        ("6", "Streamlit UI", "Interactive 6-page clinical analytics dashboard"),
    ]
    cols = st.columns(6)
    for col, (num, title, desc) in zip(cols, steps):
        col.markdown(
            f"""
            <div class="cg-step-card">
                <div class="cg-step-num">{num}</div>
                <div style="font-weight:700; color:#0B2545; font-size:0.9rem; margin-bottom:0.25rem;">{title}</div>
                <div style="font-size:0.78rem; color:#5B708B; line-height:1.4;">{desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.9rem'></div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="cg-card cg-card-accent-blue">
                <div class="cg-card-title">Problem Statement & Objectives</div>
                <ul style="font-size:0.9rem; line-height:1.6; padding-left:1.1rem; margin-bottom:0;">
                    <li>Predict cardiovascular disease presence (<code>cardio = 1</code>) from 11 examination & lifestyle features.</li>
                    <li>Clean physiologically impossible blood pressure and anthropometric records transparently.</li>
                    <li>Eliminate data leakage using <code>ColumnTransformer</code> fitted solely on training partitions.</li>
                    <li>Provide global and patient-level SHAP interpretability for clinical transparency.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="cg-card cg-card-accent-sky">
                <div class="cg-card-title">Stack & Evaluated Algorithms</div>
                <ul style="font-size:0.9rem; line-height:1.6; padding-left:1.1rem; margin-bottom:0;">
                    <li><strong>Core Stack:</strong> Python 3, Pandas, NumPy, Scikit-learn, XGBoost, Joblib, SHAP, Plotly, Streamlit.</li>
                    <li><strong>Algorithms:</strong> Logistic Regression, Random Forest, XGBoost, K-Nearest Neighbors, Deep Neural Network (DNN).</li>
                    <li><strong>Active Champion:</strong> <code>{train_meta['best_model_name']}</code> (selected via 5-fold CV F1, Recall & ROC-AUC).</li>
                    <li><strong>Partitioning:</strong> {train_meta['train_samples']:,} training samples / {train_meta['test_samples']:,} untouched test samples.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="cg-card cg-card-accent-teal">
            <div class="cg-card-title">Limitations & Future Scope</div>
            <p style="font-size:0.9rem; line-height:1.6; margin-bottom:0.4rem;">
                <strong>Limitations:</strong> Lifestyle attributes (smoking, alcohol, physical activity) are self-reported,
                cholesterol/glucose are discretized into 3 coarse tiers rather than exact lab values, and the model is
                not clinically validated for real-world medical triage.
            </p>
            <p style="font-size:0.9rem; line-height:1.6; margin-bottom:0;">
                <strong>Future Scope:</strong> Continuous laboratory lipid/HbA1c integration, probability calibration curves,
                longitudinal risk tracking, and prospective clinical validation.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_medical_disclaimer()


def main() -> None:
    inject_custom_css()
    df_raw, raw_info, df_clean, train_df, test_df = get_datasets()
    artifacts = get_evaluation_artifacts()
    best_name = artifacts["train_meta"]["best_model_name"]
    train_n = artifacts["train_meta"]["train_samples"]
    test_n = artifacts["train_meta"]["test_samples"]

    with st.sidebar:
        st.markdown(
            f"""
            <div class="cg-sidebar-brand">
                <div class="cg-brand-icon">{SVG_ICONS['pulse']}</div>
                <div>
                    <div class="cg-brand-title">CardioGuard AI</div>
                    <div class="cg-brand-sub">Cardiovascular Telemetry</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Platform Modules",
            [
                "🏠  Home Dashboard",
                "📂  Dataset Explorer",
                "📈  Model Performance",
                "🩺  Heart Disease Prediction",
                "🧠  Model Explainability",
                "ℹ️  About Project",
            ],
        )

        st.markdown(
            f"""
            <div class="cg-sidebar-telemetry">
                <div><span class="cg-status-dot"></span><strong>System Ready</strong></div>
                <div style="margin-top:0.4rem;"><strong>Champion:</strong> {best_name}</div>
                <div><strong>Cohort:</strong> Kaggle CVD ({len(df_clean):,})</div>
                <div><strong>Split:</strong> {train_n:,} Train / {test_n:,} Test</div>
                <div style="margin-top:0.45rem; font-size:0.72rem; opacity:0.82;">
                    Educational ML Demo Only • Not a diagnostic medical device.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if page == "🏠  Home Dashboard":
        render_home_page(raw_info, df_clean, artifacts)
    elif page == "📂  Dataset Explorer":
        render_dataset_explorer(df_raw, raw_info, df_clean)
    elif page == "📈  Model Performance":
        render_model_performance(artifacts)
    elif page == "🩺  Heart Disease Prediction":
        render_prediction_page(df_clean, train_df, artifacts)
    elif page == "🧠  Model Explainability":
        render_explainability_page(test_df, artifacts)
    else:
        render_about_page(raw_info, df_clean, artifacts)


if __name__ == "__main__":
    main()
