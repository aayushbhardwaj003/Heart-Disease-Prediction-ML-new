"""CardioGuard AI — Heart Health Prediction System (Production SaaS Dashboard)."""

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

# Consistent Brand Color Palette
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

# Clean Inline SVG Icons (18px) for SaaS KPI Cards & Branding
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
    bench_cols = ["age", "trestbps", "chol", "thalach"]
    scales = [1.0, 1.0, 0.5, 1.0]
    healthy_med = [float(df_clean.loc[df_clean[TARGET_COLUMN] == 0, c].median() * s) for c, s in zip(bench_cols, scales)]
    disease_med = [float(df_clean.loc[df_clean[TARGET_COLUMN] == 1, c].median() * s) for c, s in zip(bench_cols, scales)]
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
            <strong>Medical Disclaimer:</strong> CardioGuard AI is built strictly for educational
            and academic demonstration on the historical UCI Cleveland Heart Disease dataset
            (<em>n</em> = 303). Outputs reflect statistical patterns in that cohort, are <strong>not</strong>
            clinically validated, and must never replace professional medical evaluation or diagnosis.
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_chart_theme(fig: go.Figure, height: int = 400) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=20, r=24, t=72, b=32),
        font=dict(family="Inter, Segoe UI, sans-serif", color=BRAND_NAVY, size=12),
        title=dict(
            x=0.01,
            y=0.96,
            xanchor="left",
            yanchor="top",
            font=dict(family="Plus Jakarta Sans, Inter, sans-serif", size=15, color=BRAND_NAVY),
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
    """Render Plotly chart with explicit light-theme styling (unaffected by OS dark mode)."""
    st.plotly_chart(
        apply_chart_theme(fig, height=height),
        theme=None,
        width="stretch",
        config={"displayModeBar": "hover", "displaylogo": False},
    )


def render_home_page(df_clean: pd.DataFrame, artifacts: Dict[str, Any]) -> None:
    comp_df = artifacts["comp_df"]
    train_meta = artifacts["train_meta"]
    shap_clin = artifacts["shap_clin"]

    best_name = train_meta["best_model_name"]
    best_row = comp_df.loc[comp_df["Model"] == best_name].iloc[0]

    st.markdown(
        f"""
        <div class="cg-hero">
            <div class="cg-hero-badge">{SVG_ICONS['pulse']} &nbsp; CardioGuard AI • Clinical ML Platform</div>
            <h1 class="cg-hero-title">Heart Health Prediction & Explainable Analytics</h1>
            <p class="cg-hero-subtitle">
                End-to-end clinical decision-support demonstration trained on the official UCI Cleveland
                Heart Disease database (<strong>{len(df_clean)} patient records</strong>,
                <strong>{len(FEATURE_COLUMNS)} clinical indicators</strong>), combining leak-free preprocessing,
                five tuned algorithms, and patient-level SHAP interpretability.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.markdown(
        render_kpi_card("Patient Cohort", f"{len(df_clean)}", "UCI Cleveland Only", "database"),
        unsafe_allow_html=True,
    )
    c2.markdown(
        render_kpi_card("Clinical Features", f"{len(FEATURE_COLUMNS)}", "22 Encoded Signals", "sliders"),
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
            f"Acc {best_row['Accuracy']*100:.1f}% • Rec {best_row['Recall (Sensitivity)']*100:.1f}%",
            "activity",
        ),
        unsafe_allow_html=True,
    )

    render_section_header(
        "Cohort Balance & Primary Clinical Drivers",
        "Class distribution across the 303-patient Cleveland cohort and top global SHAP predictors.",
    )

    col_left, col_right = st.columns([1, 1.35])
    with col_left:
        target_counts = df_clean[TARGET_COLUMN].value_counts().sort_index()
        dist_df = pd.DataFrame(
            {
                "Status": ["No Heart Disease (0)", "Heart Disease Present (1)"],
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
                "No Heart Disease (0)": BRAND_BLUE,
                "Heart Disease Present (1)": BRAND_ROSE,
            },
            title="Target Class Distribution (n = 303)",
        )
        fig_pie.update_traces(
            textinfo="percent+value",
            textfont_size=13,
            marker=dict(line=dict(color="#FFFFFF", width=2)),
        )
        fig_pie.add_annotation(
            text=f"<b>{len(df_clean)}</b><br>Patients",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=15, color=BRAND_NAVY),
        )
        render_chart(fig_pie, height=390)

    with col_right:
        top_shap = shap_clin.head(10).sort_values("Mean_Abs_SHAP", ascending=True)
        fig_imp = px.bar(
            top_shap,
            x="Mean_Abs_SHAP",
            y="Label",
            orientation="h",
            color="Mean_Abs_SHAP",
            color_continuous_scale=BLUE_BAR_SCALE,
            title=f"Top 10 Clinical Indicators Driving {best_name} (Global SHAP)",
            labels={"Mean_Abs_SHAP": "Mean |SHAP Impact|", "Label": ""},
        )
        fig_imp.update_layout(coloraxis_showscale=False)
        render_chart(fig_imp, height=390)

    render_section_header(
        "Cross-Model Benchmark Snapshot",
        "Untouched 20% test set (n = 61) performance across all five tuned classification pipelines.",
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
    fig_snap.update_yaxes(range=[0, 1.08])
    render_chart(fig_snap, height=390)

    p1, p2, p3 = st.columns(3)
    with p1:
        st.markdown(
            """
            <div class="cg-card cg-card-accent-blue">
                <div class="cg-card-title">1. Zero-Leakage Preprocessing</div>
                <p style="margin:0; font-size:0.9rem; color:#475569;">
                    Stratified 80:20 splitting occurs prior to median/mode imputation, feature scaling,
                    and one-hot encoding inside scikit-learn <code>Pipeline</code> objects.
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
                    vital-sign benchmarks understandable to non-technical stakeholders.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_medical_disclaimer()


@st.fragment
def _record_browser_fragment(df_clean: pd.DataFrame) -> None:
    f1, f2, f3, f4 = st.columns(4)
    target_filter = f1.selectbox("Diagnosis Class", ["All", "No Heart Disease (0)", "Heart Disease (1)"])
    sex_filter = f2.selectbox("Biological Sex", ["All", "Male (1)", "Female (0)"])
    cp_filter = f3.selectbox(
        "Chest Pain Type",
        ["All", "Typical Angina (1)", "Atypical Angina (2)", "Non-anginal (3)", "Asymptomatic (4)"],
    )
    age_range = f4.slider("Age Bracket (years)", int(df_clean["age"].min()), int(df_clean["age"].max()), (29, 77))
    search_query = st.text_input("Quick Search Across Records", "", placeholder="Filter by any numeric value or pattern (e.g. 233, 63, 7.0)...")

    filtered = df_clean.copy()
    if target_filter == "No Heart Disease (0)":
        filtered = filtered[filtered[TARGET_COLUMN] == 0]
    elif target_filter == "Heart Disease (1)":
        filtered = filtered[filtered[TARGET_COLUMN] == 1]

    if sex_filter == "Male (1)":
        filtered = filtered[filtered["sex"] == 1.0]
    elif sex_filter == "Female (0)":
        filtered = filtered[filtered["sex"] == 0.0]

    cp_lookup = {
        "Typical Angina (1)": 1.0,
        "Atypical Angina (2)": 2.0,
        "Non-anginal (3)": 3.0,
        "Asymptomatic (4)": 4.0,
    }
    if cp_filter in cp_lookup:
        filtered = filtered[filtered["cp"] == cp_lookup[cp_filter]]

    filtered = filtered[(filtered["age"] >= age_range[0]) & (filtered["age"] <= age_range[1])]
    if search_query.strip():
        mask = filtered.astype(str).apply(
            lambda r: r.str.contains(search_query.strip(), case=False, na=False).any(), axis=1
        )
        filtered = filtered[mask]

    st.caption(f"Displaying **{len(filtered)}** of **{len(df_clean)}** Cleveland patient records")
    st.dataframe(filtered, width="stretch", height=390)


@st.fragment
def _feature_dist_fragment(df_clean: pd.DataFrame) -> None:
    selected_feat = st.selectbox(
        "Select Clinical Feature",
        FEATURE_COLUMNS,
        format_func=lambda c: f"{FEATURE_METADATA[c]['label']} ({c})",
    )
    df_viz = df_clean[[selected_feat, TARGET_COLUMN]].copy()
    df_viz["Diagnosis"] = df_viz[TARGET_COLUMN].map({0: "No Disease (0)", 1: "Heart Disease (1)"})
    if FEATURE_METADATA[selected_feat]["kind"] == "numerical":
        fig_dist = px.histogram(
            df_viz,
            x=selected_feat,
            color="Diagnosis",
            marginal="box",
            barmode="overlay",
            opacity=0.72,
            color_discrete_map={"No Disease (0)": BRAND_BLUE, "Heart Disease (1)": BRAND_ROSE},
            title=f"{FEATURE_METADATA[selected_feat]['label']} Distribution by Target",
        )
    else:
        choices = FEATURE_METADATA[selected_feat].get("choices", {})
        df_viz["Category"] = df_viz[selected_feat].map(lambda x: choices.get(x, str(x)))
        fig_dist = px.histogram(
            df_viz,
            x="Category",
            color="Diagnosis",
            barmode="group",
            color_discrete_map={"No Disease (0)": BRAND_BLUE, "Heart Disease (1)": BRAND_ROSE},
            title=f"{FEATURE_METADATA[selected_feat]['label']} Breakdown by Target",
        )
    render_chart(fig_dist, height=440)


def render_dataset_explorer(df_raw: pd.DataFrame, raw_info: Dict[str, Any], df_clean: pd.DataFrame) -> None:
    render_page_header(
        "DATA INTELLIGENCE • UCI CLEVELAND DATABASE",
        "Dataset Explorer & Clinical Cohort Analytics",
        "Inspect raw records, '?' missing-value handling, summary statistics, feature distributions, and correlations.",
        f"{raw_info['rows']} Records • {len(FEATURE_COLUMNS)} Features",
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(render_kpi_card("Raw Dimensions", f"{raw_info['rows']} × {raw_info['columns']}", "13 features + num target", "database"), unsafe_allow_html=True)
    c2.markdown(render_kpi_card("Missing ('?') Tokens", f"{raw_info['total_missing_values']}", "ca (4) & thal (2)", "sliders"), unsafe_allow_html=True)
    c3.markdown(render_kpi_card("No Disease (Class 0)", f"{int((df_clean[TARGET_COLUMN]==0).sum())}", "54.1% negative class", "shield"), unsafe_allow_html=True)
    c4.markdown(render_kpi_card("Heart Disease (Class 1)", f"{int((df_clean[TARGET_COLUMN]==1).sum())}", "45.9% (num ∈ 1..4)", "pulse"), unsafe_allow_html=True)

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)

    tab_preview, tab_stats, tab_viz = st.tabs(
        ["🔍 Interactive Record Browser", "📋 Schema & Missingness Audit", "📊 Clinical Distributions & Correlations"]
    )

    with tab_preview:
        _record_browser_fragment(df_clean)

    with tab_stats:
        col_a, col_b = st.columns([1.35, 1])
        with col_a:
            render_section_header("13 Clinical Feature Dictionary", "Input names, units, and definitions matching UCI Cleveland.")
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
            st.dataframe(pd.DataFrame(schema_rows), width="stretch", hide_index=True, height=490)

        with col_b:
            render_section_header("Missing Value Audit ('?' -> NaN)", "Imputed strictly inside training pipeline.")
            miss_df = pd.DataFrame(
                {
                    "Column": list(raw_info["missing_question_marks"].keys()),
                    "Raw Dtype": list(raw_info["raw_dtypes"].values()),
                    "Missing ('?')": list(raw_info["missing_question_marks"].values()),
                }
            )
            miss_df["Missing (%)"] = (miss_df["Missing ('?')"] / raw_info["rows"] * 100).round(2)
            st.dataframe(miss_df, width="stretch", hide_index=True, height=490)

        render_section_header("Descriptive Statistics", "Summary across all 303 records after numeric casting.")
        st.dataframe(df_clean[FEATURE_COLUMNS].describe().T.round(2), width="stretch")

    with tab_viz:
        v1, v2 = st.columns(2)
        with v1:
            _feature_dist_fragment(df_clean)

        with v2:
            corr = df_clean[FEATURE_COLUMNS + [TARGET_COLUMN]].corr().round(2)
            fig_corr = px.imshow(
                corr,
                text_auto=True,
                aspect="auto",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Pearson Correlation Heatmap (Clinical Features & Binary Target)",
            )
            render_chart(fig_corr, height=490)

        render_section_header("Heart Disease Prevalence by Age Group & Sex")
        df_age = df_clean.copy()
        df_age["Age Group"] = pd.cut(
            df_age["age"],
            bins=[25, 40, 50, 60, 70, 80],
            labels=["29–40", "41–50", "51–60", "61–70", "71–77"],
        )
        df_age["Sex"] = df_age["sex"].map({0.0: "Female", 1.0: "Male"})
        grp = (
            df_age.groupby(["Age Group", "Sex"], observed=False)[TARGET_COLUMN]
            .agg(["mean", "count"])
            .reset_index()
        )
        grp["Prevalence (%)"] = (grp["mean"] * 100).round(1)
        fig_age_sex = px.bar(
            grp,
            x="Age Group",
            y="Prevalence (%)",
            color="Sex",
            barmode="group",
            text="Prevalence (%)",
            color_discrete_map={"Female": "#60A5FA", "Male": BRAND_NAVY},
            title="Heart Disease Prevalence (%) Across Age Brackets & Biological Sex",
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
            x=["Pred: No Disease (0)", "Pred: Heart Disease (1)"],
            y=["Actual: No Disease (0)", "Actual: Heart Disease (1)"],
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

    render_page_header(
        "BENCHMARKING • 5-FOLD STRATIFIED CV & TEST EVALUATION",
        "Model Performance Leaderboard",
        "Compare Logistic Regression, Random Forest, XGBoost, KNN, and Decision Tree on identical partitions.",
        f"Champion: {best_name}",
    )

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.markdown(render_kpi_card("Best Model (CV)", best_name, "CV Composite Top", "award"), unsafe_allow_html=True)
    m2.markdown(render_kpi_card("Test Accuracy", f"{best_row['Accuracy']*100:.1f}%", "n = 61 test", "activity"), unsafe_allow_html=True)
    m3.markdown(render_kpi_card("Sensitivity (Recall)", f"{best_row['Recall (Sensitivity)']*100:.1f}%", "Positive detection", "pulse"), unsafe_allow_html=True)
    m4.markdown(render_kpi_card("Specificity", f"{best_row['Specificity']*100:.1f}%", "Negative clearance", "shield"), unsafe_allow_html=True)
    m5.markdown(render_kpi_card("Test F1-Score", f"{best_row['F1-Score']:.3f}", f"Precision {best_row['Precision']*100:.1f}%", "sliders"), unsafe_allow_html=True)
    m6.markdown(render_kpi_card("Test ROC-AUC", f"{best_row['ROC-AUC']:.3f}", f"CV AUC {best_row['CV_ROC_AUC_Mean']:.3f}", "cpu"), unsafe_allow_html=True)

    render_section_header(
        "Untouched Test Set Leaderboard (n = 61)",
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
    styled_df = comp_df[display_cols].copy()
    st.dataframe(
        styled_df,
        width="stretch",
        hide_index=True,
        column_config={
            "Accuracy": st.column_config.ProgressColumn("Accuracy", min_value=0.0, max_value=1.0, format="%.3f"),
            "Precision": st.column_config.NumberColumn("Precision", format="%.3f"),
            "Recall (Sensitivity)": st.column_config.ProgressColumn("Recall (Sens.)", min_value=0.0, max_value=1.0, format="%.3f"),
            "F1-Score": st.column_config.ProgressColumn("F1-Score", min_value=0.0, max_value=1.0, format="%.3f"),
            "Specificity": st.column_config.NumberColumn("Specificity", format="%.3f"),
            "ROC-AUC": st.column_config.ProgressColumn("ROC-AUC", min_value=0.0, max_value=1.0, format="%.3f"),
            "PR-AUC": st.column_config.NumberColumn("PR-AUC", format="%.3f"),
            "CV_ROC_AUC_Mean": st.column_config.NumberColumn("CV ROC-AUC", format="%.3f"),
            "CV_F1_Mean": st.column_config.NumberColumn("CV F1", format="%.3f"),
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
        fig_bar.update_yaxes(range=[0, 1.08])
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
            title="5-Fold Stratified Cross-Validation (Mean ± Std on Training Set, n = 242)",
            yaxis=dict(range=[0, 1.09]),
        )
        render_chart(fig_cv, height=440)

    col_note1, col_note2 = st.columns(2)
    with col_note1:
        st.markdown(
            """
            <div class="cg-card cg-card-accent-blue">
                <div class="cg-card-title">Clinical Importance of Sensitivity & Specificity</div>
                <p style="margin:0; font-size:0.9rem; line-height:1.55;">
                    <strong>Sensitivity (Recall)</strong> reflects how well the classifier detects patients with
                    angiographic heart disease indicators—reducing missed cases (False Negatives).
                    <strong>Specificity</strong> reflects how accurately healthy patients are cleared—limiting False
                    Positives that cause unnecessary stress or follow-up testing.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_note2:
        st.markdown(
            """
            <div class="cg-card cg-card-accent-sky">
                <div class="cg-card-title">Small-Dataset Evaluation Limitations (n = 303)</div>
                <p style="margin:0; font-size:0.9rem; line-height:1.55;">
                    With only <strong>61 test samples</strong>, each patient accounts for ~1.64% of test accuracy.
                    Cross-validation standard deviations reveal genuine fold-to-fold variance, and results on this
                    single 1988 Cleveland cohort cannot be assumed to generalize without larger external validation.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


@st.fragment
def _prediction_studio_fragment(df_clean: pd.DataFrame, train_df: pd.DataFrame, best_name: str) -> None:
    render_section_header(
        "Quick Clinical Scenarios (Optional Presets)",
        "Load a representative patient profile or enter custom clinical measurements below.",
    )
    pr1, pr2, pr3, pr4 = st.columns(4)
    if pr1.button("💚 Healthy Baseline", width="stretch"):
        st.session_state["preset"] = {
            "age": 41, "sex": 0.0, "cp": 2.0, "trestbps": 118, "chol": 196,
            "fbs": 0.0, "restecg": 0.0, "thalach": 176, "exang": 0.0,
            "oldpeak": 0.2, "slope": 1.0, "ca": 0, "thal": 3.0,
        }
    if pr2.button("🟡 Borderline Profile", width="stretch"):
        st.session_state["preset"] = {
            "age": 56, "sex": 1.0, "cp": 3.0, "trestbps": 134, "chol": 248,
            "fbs": 0.0, "restecg": 0.0, "thalach": 144, "exang": 0.0,
            "oldpeak": 1.2, "slope": 2.0, "ca": 1, "thal": 3.0,
        }
    if pr3.button("🔴 High-Risk Cardiac", width="stretch"):
        st.session_state["preset"] = {
            "age": 64, "sex": 1.0, "cp": 4.0, "trestbps": 152, "chol": 278,
            "fbs": 0.0, "restecg": 2.0, "thalach": 116, "exang": 1.0,
            "oldpeak": 2.4, "slope": 2.0, "ca": 2, "thal": 7.0,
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
                    <div class="cg-panel-title">1. Demographics & Symptoms</div>
                    <div class="cg-panel-desc">Patient profile and angina presentation</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            age = st.number_input(
                "Age (years)",
                min_value=18, max_value=100, value=int(preset.get("age", 54)), step=1,
                help="Patient age in years (Cleveland range: 29–77).",
            )
            sex = st.radio(
                "Biological Sex",
                options=[1.0, 0.0],
                index=0 if preset.get("sex", 1.0) == 1.0 else 1,
                format_func=lambda v: "Male (1)" if v == 1.0 else "Female (0)",
                horizontal=True,
            )
            cp_opts = [1.0, 2.0, 3.0, 4.0]
            cp = st.selectbox(
                "Chest Pain Type (cp)",
                options=cp_opts,
                index=cp_opts.index(preset.get("cp", 4.0)),
                format_func=lambda v: FEATURE_METADATA["cp"]["choices"][v],
                help="Clinical classification of chest discomfort.",
            )
            exang = st.radio(
                "Exercise-Induced Angina (exang)",
                options=[0.0, 1.0],
                index=0 if preset.get("exang", 0.0) == 0.0 else 1,
                format_func=lambda v: "No (0)" if v == 0.0 else "Yes (1)",
                horizontal=True,
                help="Whether physical exercise triggers chest angina.",
            )

        with col2:
            st.markdown(
                """
                <div class="cg-panel-header">
                    <div class="cg-panel-title">2. Vitals & Lab Biomarkers</div>
                    <div class="cg-panel-desc">Hemodynamic and metabolic measurements</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            trestbps = st.number_input(
                "Resting Blood Pressure (mm Hg)",
                min_value=70, max_value=240, value=int(preset.get("trestbps", 130)), step=1,
                help="Admission resting systolic BP (typical reference < 120–130 mm Hg).",
            )
            chol = st.number_input(
                "Serum Cholesterol (mg/dl)",
                min_value=100, max_value=600, value=int(preset.get("chol", 240)), step=1,
                help="Serum cholesterol concentration in mg/dl.",
            )
            fbs = st.radio(
                "Fasting Blood Sugar > 120 mg/dl",
                options=[0.0, 1.0],
                index=0 if preset.get("fbs", 0.0) == 0.0 else 1,
                format_func=lambda v: "False <= 120 (0)" if v == 0.0 else "True > 120 (1)",
                horizontal=True,
            )
            thalach = st.number_input(
                "Maximum Heart Rate Achieved (bpm)",
                min_value=60, max_value=220, value=int(preset.get("thalach", 150)), step=1,
                help="Peak heart rate attained during exercise testing.",
            )

        with col3:
            st.markdown(
                """
                <div class="cg-panel-header">
                    <div class="cg-panel-title">3. ECG, Stress & Fluoroscopy</div>
                    <div class="cg-panel-desc">Electrocardiographic and imaging indicators</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            ecg_opts = [0.0, 1.0, 2.0]
            restecg = st.selectbox(
                "Resting ECG Results",
                options=ecg_opts,
                index=ecg_opts.index(preset.get("restecg", 0.0)),
                format_func=lambda v: FEATURE_METADATA["restecg"]["choices"][v],
            )
            oldpeak = st.number_input(
                "ST Depression — Oldpeak (mm)",
                min_value=0.0, max_value=7.0, value=float(preset.get("oldpeak", 1.0)), step=0.1,
                help="ST segment depression induced by exercise relative to rest.",
            )
            slope_opts = [1.0, 2.0, 3.0]
            slope = st.selectbox(
                "ST Segment Slope",
                options=slope_opts,
                index=slope_opts.index(preset.get("slope", 2.0)),
                format_func=lambda v: FEATURE_METADATA["slope"]["choices"][v],
            )
            ca = st.selectbox(
                "Major Vessels Colored (ca: 0–3)",
                options=[0.0, 1.0, 2.0, 3.0],
                index=[0, 1, 2, 3].index(int(preset.get("ca", 0))),
                format_func=lambda v: f"{int(v)} major vessel(s)",
                help="Number of major vessels colored by fluoroscopy (0 to 3).",
            )
            thal_opts = [3.0, 6.0, 7.0]
            thal = st.selectbox(
                "Thalassemia (thal)",
                options=thal_opts,
                index=thal_opts.index(preset.get("thal", 3.0)),
                format_func=lambda v: FEATURE_METADATA["thal"]["choices"][v],
            )

        st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
        btn_col1, btn_col2, btn_col3 = st.columns([1.2, 1.6, 1.2])
        with btn_col2:
            submitted = st.form_submit_button("Analyze Clinical Indicators & Predict", type="primary", width="stretch")

    if submitted:
        raw_inputs = {
            "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
            "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
            "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal,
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
                        <span><strong>Heart Disease Probability:</strong> {prob_pos:.1f}%</span>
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
                        <span><strong>Heart Disease Probability:</strong> {prob_pos:.1f}%</span>
                        <span><strong>Decision Threshold:</strong> 50.0%</span>
                        <span><strong>Pipeline:</strong> {best_name}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # 3-Column Visual Analytics Studio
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
            # Patient Vitals vs Cached Cleveland Cohort Medians
            bench_cols = ["age", "trestbps", "chol", "thalach"]
            bench_labels = ["Age (yr)", "Rest BP", "Chol/2", "Max HR"]
            scales = [1.0, 1.0, 0.5, 1.0]
            pat_vals = [raw_inputs[c] * s for c, s in zip(bench_cols, scales)]
            medians = get_cohort_medians(df_clean)
            healthy_med = medians["healthy"]
            disease_med = medians["disease"]

            fig_bench = go.Figure()
            fig_bench.add_trace(go.Bar(name="This Patient", x=bench_labels, y=pat_vals, marker_color=BRAND_BLUE))
            fig_bench.add_trace(go.Bar(name="Healthy Median", x=bench_labels, y=healthy_med, marker_color=BRAND_TEAL))
            fig_bench.add_trace(go.Bar(name="Disease Median", x=bench_labels, y=disease_med, marker_color=BRAND_ROSE))
            fig_bench.update_layout(
                barmode="group",
                title="Patient Vitals vs Cohort Medians",
                yaxis_title="Clinical Value (Chol scaled ÷2)",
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

        with st.expander("View Full 13-Feature SHAP Contribution Breakdown"):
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
        f"Enter 13 validated clinical indicators to run instant inference with the persisted {best_name} pipeline.",
        f"Active Pipeline: {best_name}",
    )
    _prediction_studio_fragment(df_clean, train_df, best_name)
    render_medical_disclaimer()


@st.fragment
def _patient_inspector_fragment(test_df: pd.DataFrame, best_name: str) -> None:
    idx = st.slider("Select Untouched Test Patient Index (0–60)", 0, len(test_df) - 1, 0)
    true_label, pred_cls, pred_prob, contrib_df, exp_type = get_test_patient_explanation(idx)

    m1, m2, m3 = st.columns(3)
    m1.markdown(render_kpi_card("Ground Truth", "Heart Disease (1)" if true_label == 1 else "No Disease (0)", f"Test Patient #{idx}", "database"), unsafe_allow_html=True)
    m2.markdown(render_kpi_card("Model Prediction", "Heart Disease (1)" if pred_cls == 1 else "No Disease (0)", "Match" if pred_cls == true_label else "Mismatch", "pulse"), unsafe_allow_html=True)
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


def render_explainability_page(train_df: pd.DataFrame, test_df: pd.DataFrame, artifacts: Dict[str, Any]) -> None:
    rf_imp = artifacts["rf_imp"]
    perm_imp = artifacts["perm_imp"]
    shap_clin = artifacts["shap_clin"]
    shap_enc = artifacts["shap_enc"]
    explain_meta = artifacts["explain_meta"]
    best_name = artifacts["train_meta"]["best_model_name"]

    render_page_header(
        "EXPLAINABLE AI • GLOBAL & PATIENT-LEVEL INTERPRETABILITY",
        "Model Explainability Studio",
        "Compare Random Forest Gini, Test Permutation, and SHAP feature attributions across clinical indicators.",
        f"SHAP Engine: {explain_meta['explainer_type']}",
    )

    k1, k2, k3 = st.columns(3)
    k1.markdown(render_kpi_card("Top SHAP Feature", explain_meta["top_shap_features"][0], f"#2: {explain_meta['top_shap_features'][1]}", "award"), unsafe_allow_html=True)
    k2.markdown(render_kpi_card("Top Permutation Feature", explain_meta["top_permutation_features"][0], f"#2: {explain_meta['top_permutation_features'][1]}", "sliders"), unsafe_allow_html=True)
    k3.markdown(render_kpi_card("Top Random Forest Feature", explain_meta["top_rf_features"][0], f"#2: {explain_meta['top_rf_features'][1]}", "cpu"), unsafe_allow_html=True)

    st.info(
        "**Statistical Interpretation Notice:** Feature importance and SHAP attributions quantify predictive "
        "associations within the 303-patient Cleveland cohort. They do **not** establish medical causation."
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
                title="Random Forest Gini Feature Importance (13 Indicators)",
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
                title=f"Permutation Importance on Test Set ({best_name}, ROC-AUC Drop)",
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
                title="Top 12 One-Hot Encoded Signals (SHAP)",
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
                    caption=f"SHAP Beeswarm Summary ({best_name}, {explain_meta['explainer_type']} on Untouched Test Set)",
                    width="stretch",
                )
        with col_guide:
            st.markdown(
                """
                <div class="cg-card cg-card-accent-blue">
                    <div class="cg-card-title">Reading the SHAP Beeswarm Plot</div>
                    <ul style="font-size:0.9rem; line-height:1.65; padding-left:1.1rem;">
                        <li><strong>Vertical Order:</strong> Features are ranked from highest to lowest overall predictive impact.</li>
                        <li><strong>Horizontal Position:</strong> Points right of <code>0.0</code> push predictions toward Heart Disease (1); points left push toward No Disease (0).</li>
                        <li><strong>Color Encoding:</strong> Red indicates higher feature values (e.g., more colored vessels, elevated ST depression, or category active); blue indicates lower values.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with tab_patient:
        _patient_inspector_fragment(test_df, best_name)


def render_about_page(artifacts: Dict[str, Any]) -> None:
    train_meta = artifacts["train_meta"]
    render_page_header(
        "DOCUMENTATION • ARCHITECTURE & METHODOLOGY",
        "About CardioGuard AI",
        "B.Tech Computer Science academic demonstration of leak-free Healthcare Machine Learning.",
        "UCI Cleveland • 303 Records",
    )

    render_section_header("End-to-End System Architecture", "Six-stage pipeline from raw UCI data to explainable real-time prediction.")
    steps = [
        ("1", "Raw Ingestion", "Official UCI Cleveland data (303×14, '?' preserved)"),
        ("2", "Stratified Split", "80:20 train/test split prior to any transformation"),
        ("3", "Pipeline Prep", "Median/mode imputation, scaling & one-hot encoding"),
        ("4", "5-Fold CV Tuning", "GridSearchCV across LR, RF, XGBoost, KNN & DT"),
        ("5", "XAI Layer", "Gini, Permutation & SHAP global/local explanations"),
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
                    <li>Predict coronary artery disease presence (<code>num &gt; 0</code>) using 13 clinical indicators.</li>
                    <li>Eliminate train-test data leakage via <code>ColumnTransformer</code> fitted solely on training folds.</li>
                    <li>Compare 5 algorithms rigorously using Sensitivity, Specificity, F1, Precision, and ROC-AUC.</li>
                    <li>Explain individual predictions transparently to non-technical audiences via SHAP.</li>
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
                    <li><strong>Algorithms:</strong> Logistic Regression, Random Forest, XGBoost, K-Nearest Neighbors, Decision Tree.</li>
                    <li><strong>Active Champion:</strong> <code>{train_meta['best_model_name']}</code> (selected via 5-fold CV F1, Recall & ROC-AUC).</li>
                    <li><strong>Partitioning:</strong> 242 training samples / 61 untouched test samples.</li>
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
                <strong>Limitations:</strong> The Cleveland cohort contains only 303 historical records from 1988,
                introducing fold-to-fold variance and limiting external generalization across modern, diverse clinical
                populations. Feature attributions reflect statistical association, not medical causation, and this
                system is not clinically validated.
            </p>
            <p style="font-size:0.9rem; line-height:1.6; margin-bottom:0;">
                <strong>Future Scope:</strong> Multi-center prospective validation, probability calibration (Platt/isotonic),
                uncertainty intervals, and longitudinal patient risk monitoring.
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

    with st.sidebar:
        st.markdown(
            f"""
            <div class="cg-sidebar-brand">
                <div class="cg-brand-icon">{SVG_ICONS['pulse']}</div>
                <div>
                    <div class="cg-brand-title">CardioGuard AI</div>
                    <div class="cg-brand-sub">Heart Health Telemetry</div>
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
                <div><strong>Cohort:</strong> UCI Cleveland (n={len(df_clean)})</div>
                <div><strong>Split:</strong> 242 Train / 61 Test</div>
                <div style="margin-top:0.45rem; font-size:0.72rem; opacity:0.82;">
                    Educational ML Demo Only • Not a diagnostic medical device.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if page == "🏠  Home Dashboard":
        render_home_page(df_clean, artifacts)
    elif page == "📂  Dataset Explorer":
        render_dataset_explorer(df_raw, raw_info, df_clean)
    elif page == "📈  Model Performance":
        render_model_performance(artifacts)
    elif page == "🩺  Heart Disease Prediction":
        render_prediction_page(df_clean, train_df, artifacts)
    elif page == "🧠  Model Explainability":
        render_explainability_page(train_df, test_df, artifacts)
    else:
        render_about_page(artifacts)


if __name__ == "__main__":
    main()
