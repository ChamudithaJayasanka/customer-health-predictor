"""6. Model Performance page — Saved evaluation metrics, confusion matrix, and feature importance."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.components import (
    plot_confusion_matrix_heatmap,
    plot_feature_importance_bars,
    plot_model_comparison_bars,
    render_page_header,
)
from src.config import CONFIG
from src.utils.io import load_json


def render_model_performance_page() -> None:
    """Display saved model comparison & held-out test metrics from reports/model_metrics.json."""
    render_page_header(
        "Model Performance & Explainability",
        "Saved evaluation metrics from cross-validated model selection and held-out test evaluation (no live retraining).",
    )

    metrics_path = CONFIG.paths.reports_dir / "model_metrics.json"
    if not metrics_path.exists():
        st.warning(
            f"Saved metrics file not found at `{metrics_path}`. Run `python -m src.models.train` to generate it."
        )
        return

    metrics = load_json(metrics_path)
    selected_model = metrics["selected_model"]
    test_m = metrics["held_out_test_metrics"]
    models_dict = metrics["models"]

    st.info(
        f"**Selected Production Model:** `{selected_model}` (chosen strictly on Validation ROC-AUC)  \n"
        f"⚠️ {metrics.get('synthetic_data_disclaimer', 'Metrics are from synthetic SaaS data and do not represent real-world performance.')}"
    )

    # Held-out test KPIs
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Held-Out Test ROC-AUC", f"{test_m['roc_auc']:.4f}")
    k2.metric("Precision (t=0.50)", f"{test_m['precision']:.4f}")
    k3.metric("Recall (t=0.50)", f"{test_m['recall']:.4f}")
    k4.metric("F1-Score (t=0.50)", f"{test_m['f1_score']:.4f}")

    st.markdown("---")
    c1, c2 = st.columns([1.0, 1.3])
    with c1:
        st.plotly_chart(
            plot_confusion_matrix_heatmap(
                test_m["confusion_matrix"]["matrix"],
                title=f"Held-Out Test Confusion Matrix ({selected_model})",
            ),
            use_container_width=True,
        )
    with c2:
        st.plotly_chart(plot_model_comparison_bars(models_dict), use_container_width=True)

    st.subheader("Candidate Model Validation Summary")
    rows = []
    for name, info in models_dict.items():
        vm = info["validation_metrics"]
        rows.append(
            {
                "Model": f"{name} (Selected)" if name == selected_model else name,
                "CV ROC-AUC": info["cv_roc_auc_mean"],
                "Val ROC-AUC": vm["roc_auc"],
                "Val Precision": vm["precision"],
                "Val Recall": vm["recall"],
                "Val F1-Score": vm["f1_score"],
                "Best Params": ", ".join(f"{k.replace('model__', '')}={v}" for k, v in info["best_params"].items()),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.markdown("---")
    top_features = models_dict[selected_model].get("top_features", [])
    if top_features:
        st.plotly_chart(plot_feature_importance_bars(top_features), use_container_width=True)
        st.caption(
            "Note: Feature importances / coefficients reflect statistical associations learned by the model, not causal proof."
        )
