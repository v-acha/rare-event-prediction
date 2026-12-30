import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from imblearn.over_sampling import RandomOverSampler, SMOTE, ADASYN
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, precision_recall_curve, roc_curve
)

st.set_page_config(page_title="Rare-Event Prediction Simulator", layout="wide")

# --- Load Cached Data ---
@st.cache_data
def load_combined_val():
    return pd.read_csv("models/all_val_predictions_combined.csv")

@st.cache_data
def load_test_preds():
    return pd.read_csv("predictions/brf_final_thresh75_test_predictions.csv")

@st.cache_data
def load_npz_splits():
    data = np.load("data/train_splits/preprocessed_splits.npz", allow_pickle=True)
    return (
        data["X_train_std"], data["Y_train"],
        data["X_val_std"], data["Y_val"],
        data["feature_names"].tolist()
    )

master_val = load_combined_val()
test_df = load_test_preds()
X_train_std, Y_train, X_val_std, Y_val, feature_names = load_npz_splits()

# --- Header ---
st.title("Rare-Event Classification & Probability Calibration Lab")
st.markdown(
    "An interactive study of **extreme class imbalance (`~2.6%–4.2%` rare events)** across **21 model configurations**, "
    "demonstrating how **resampling mechanics** and **post-hoc probability threshold calibration** solve majority-class bias."
)

# --- 4 Interactive Tabs ---
tab1, tab2, tab3, tab4 = st.tabs([
    "1. Resampling Lab (Live Simulation)",
    "2. Model & Threshold Simulator",
    "3. Cross-Model Leaderboard (All 21 Models)",
    "4. Final Test Benchmark & Error Anatomy"
])

# ==============================================================================
# TAB 1: RESAMPLING LAB (LIVE SIMULATION)
# ==============================================================================
with tab1:
    st.subheader("How Resampling Reshapes the Minority Decision Space")
    st.markdown(
        "Standard classifiers ignore rare events (`2.6%` prevalence) because predicting the majority class yields `97%+` accuracy. "
        "Select a resampling technique below to simulate how synthetic points are generated in feature space."
    )

    col_ctrl, col_viz = st.columns([1, 2.3])

    with col_ctrl:
        sim_method = st.radio(
            "Select Resampling Technique",
            ["Raw Imbalanced (Original)", "Random Upsampling (Duplication)", "SMOTE (Linear Interpolation)", "ADASYN (Boundary-Focused)"],
            index=2
        )
        feat_x = st.selectbox("X-Axis Feature (Standardized)", feature_names, index=0)
        feat_y = st.selectbox("Y-Axis Feature (Standardized)", feature_names, index=1)
        run_sim = st.button("Run / Refresh Simulation", type="primary", use_container_width=True)

        # Subsample majority class slightly for fast, crisp browser rendering while preserving exact class ratio
        rng = np.random.default_rng(42)
        maj_idx = np.where(Y_train == 0)[0]
        min_idx = np.where(Y_train == 1)[0]
        sampled_maj = rng.choice(maj_idx, size=min(800, len(maj_idx)), replace=False)
        base_idx = np.concatenate([sampled_maj, min_idx])

        X_sub = X_train_std[base_idx]
        y_sub = Y_train[base_idx]

        if sim_method == "Raw Imbalanced (Original)":
            X_res, y_res = X_sub, y_sub
        elif sim_method == "Random Upsampling (Duplication)":
            X_res, y_res = RandomOverSampler(random_state=42).fit_resample(X_sub, y_sub)
        elif sim_method == "SMOTE (Linear Interpolation)":
            X_res, y_res = SMOTE(k_neighbors=3, random_state=42).fit_resample(X_sub, y_sub)
        else:
            X_res, y_res = ADASYN(n_neighbors=5, random_state=42).fit_resample(X_sub, y_sub)

        # Tag points as Majority, Original Minority, or Newly Generated Synthetic
        n_orig = len(y_sub)
        point_types = []
        for i in range(len(y_res)):
            if y_res[i] == 0:
                point_types.append("Majority Class (0)")
            elif i < n_orig:
                point_types.append("Original Rare Event (1)")
            else:
                point_types.append("Generated / Resampled (1)")

        ix, iy = feature_names.index(feat_x), feature_names.index(feat_y)
        sim_df = pd.DataFrame({
            feat_x: X_res[:, ix],
            feat_y: X_res[:, iy],
            "Sample Type": point_types
        })

        # Clip extreme 1% tails for clean zoom
        q_low_x, q_high_x = np.percentile(sim_df[feat_x], [1, 99])
        q_low_y, q_high_y = np.percentile(sim_df[feat_y], [1, 99])

        # Class ratio summary bar
        counts = pd.Series(y_res).value_counts(normalize=True) * 100
        st.markdown("#### Resulting Training Balance")
        st.progress(int(counts.get(1, 0)))
        st.caption(f"Majority (0): **{counts.get(0, 0):.1f}%** ({(y_res==0).sum()}) | Minority (1): **{counts.get(1, 0):.1f}%** ({(y_res==1).sum()})")

        explanations = {
            "Raw Imbalanced (Original)": "**Problem:** Minority points are heavily outnumbered and isolated inside majority territory, causing tree splits and linear boundaries to ignore them.",
            "Random Upsampling (Duplication)": "**Behavior:** Duplicates exact existing minority points on top of one another (overlapping dots), increasing weight without expanding the boundary.",
            "SMOTE (Linear Interpolation)": "**Behavior:** Draws line segments between *k*-nearest minority neighbors and interpolates new synthetic points along those bridges.",
            "ADASYN (Boundary-Focused)": "**Behavior:** Concentrates synthetic generation on harder-to-learn minority points surrounded by majority neighbors, pushing deeper into the overlap zone."
        }
        st.info(explanations[sim_method])

    with col_viz:
        color_map = {
            "Majority Class (0)": "#cbd5e1",
            "Original Rare Event (1)": "#1d4ed8",
            "Generated / Resampled (1)": "#ef4444"
        }
        fig_sim = px.scatter(
            sim_df, x=feat_x, y=feat_y, color="Sample Type",
            color_discrete_map=color_map, opacity=0.78,
            title=f"Feature Space Simulation: {sim_method}"
        )
        fig_sim.update_traces(marker=dict(size=7, line=dict(width=0.5, color="black")))
        fig_sim.update_xaxes(range=[q_low_x, q_high_x])
        fig_sim.update_yaxes(range=[q_low_y, q_high_y])
        fig_sim.update_layout(template="plotly_white", height=520, legend=dict(orientation="h", y=1.08))
        st.plotly_chart(fig_sim, use_container_width=True)

# ==============================================================================
# TAB 2: MODEL & THRESHOLD SIMULATOR
# ==============================================================================
with tab2:
    st.subheader("Interactive Probability Cutoff & Confusion Matrix Simulator")

    c_sel1, c_sel2, c_sel3 = st.columns([1, 1, 1.3])
    model_labels = {
        "brf_unstandardized_thresh50": "Balanced Random Forest (Unstandardized)",
        "brf_standardized_thresh50": "Balanced Random Forest (Standardized)",
        "lgb_baseline": "LightGBM — Baseline",
        "lgb_upsampled": "LightGBM — Random Upsampling",
        "lgb_smote": "LightGBM — SMOTE",
        "lgb_adasyn": "LightGBM — ADASYN",
        "lgb_balanced": "LightGBM — Class Weighted",
        "xgb_baseline": "XGBoost — Baseline",
        "xgb_upsampled": "XGBoost — Random Upsampling",
        "xgb_smote": "XGBoost — SMOTE",
        "xgb_adasyn": "XGBoost — ADASYN",
        "xgb_balanced": "XGBoost — Class Weighted",
        "rf_baseline": "Random Forest — Baseline",
        "rf_upsampled": "Random Forest — Random Upsampling",
        "rf_smote": "Random Forest — SMOTE",
        "rf_adasyn": "Random Forest — ADASYN",
        "rf_balanced": "Random Forest — Class Weighted",
        "logreg_baseline": "Logistic Regression — Baseline",
        "logreg_upsampled": "Logistic Regression — Random Upsampling",
        "logreg_smote": "Logistic Regression — SMOTE",
        "logreg_adasyn": "Logistic Regression — ADASYN",
        "logreg_balanced": "Logistic Regression — Class Weighted"
    }

    available_keys = [k for k in model_labels.keys() if k in master_val["model_name"].unique()]
    with c_sel1:
        selected_slug = st.selectbox(
            "Select Trained Model",
            available_keys,
            format_func=lambda k: model_labels[k],
            index=0
        )
    with c_sel2:
        default_t = 0.75 if "brf_" in selected_slug else 0.50
        threshold = st.slider("Decision Probability Cutoff", 0.10, 0.95, default_t, 0.05)
    with c_sel3:
        st.caption(
            "**Why Threshold Calibration Matters:** Models trained with 50/50 balanced sampling shift raw probabilities upward. "
            "Drag the slider to observe the trade-off between **caught rare events (Recall)** and **false alarms (FP)**."
        )

    sub_df = master_val[master_val["model_name"] == selected_slug]
    y_true = sub_df["actual"].values
    y_prob = sub_df["predicted_prob"].values
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    rec = recall_score(y_true, y_pred, zero_division=0)
    prec = precision_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Recall (Caught)", f"{rec:.1%}", f"{tp} / {tp + fn} events")
    k2.metric("Precision", f"{prec:.1%}", f"{fp} false alarms", delta_color="inverse")
    k3.metric("F1-Score", f"{f1:.1%}")
    k4.metric("ROC-AUC", f"{roc_auc:.3f}")
    k5.metric("PR-AUC", f"{pr_auc:.3f}")

    g1, g2 = st.columns([1.35, 1])
    with g1:
        fig_hist = go.Figure()
        fig_hist.add_trace(go.Histogram(
            x=sub_df[sub_df["actual"] == 0]["predicted_prob"],
            name="Majority Class (0)", nbinsx=40, marker_color="#4c78a8", opacity=0.65
        ))
        fig_hist.add_trace(go.Histogram(
            x=sub_df[sub_df["actual"] == 1]["predicted_prob"],
            name="Rare Event (1)", nbinsx=40, marker_color="#b2182b", opacity=0.85
        ))
        fig_hist.add_vline(
            x=threshold, line_width=3, line_dash="dash", line_color="black",
            annotation_text=f"Cutoff = {threshold:.2f}", annotation_position="top right"
        )
        fig_hist.update_layout(
            title="Predicted Probability Distribution & Live Cutoff",
            xaxis_title="Predicted Probability", yaxis_title="Count (Log Scale)",
            yaxis_type="log", barmode="overlay", template="plotly_white", height=420
        )
        st.plotly_chart(fig_hist, use_container_width=True)
    with g2:
        cm = np.array([[tn, fp], [fn, tp]])
        fig_cm = px.imshow(
            cm, text_auto=True, color_continuous_scale="Reds",
            x=["Predicted 0", "Predicted 1"], y=["Actual 0", "Actual 1"]
        )
        fig_cm.update_traces(textfont_size=18)
        fig_cm.update_layout(
            title=f"Confusion Matrix @ Cutoff = {threshold:.2f}",
            coloraxis_showscale=False, template="plotly_white", height=420
        )
        st.plotly_chart(fig_cm, use_container_width=True)

# ==============================================================================
# TAB 3: CROSS-MODEL LEADERBOARD (ALL 21 MODELS)
# ==============================================================================
with tab3:
    st.subheader("Precision-Recall Trade-Off Across All 21 Experiments")
    st.markdown("Every point below represents one validation experiment from all_val_predictions_combined.csv.")
    summary_rows = []
    for slug in available_keys:
        mdf = master_val[master_val["model_name"] == slug]
        yt, yp = mdf["actual"].values, mdf["predicted_prob"].values
        yhat = mdf["predicted_class"].values
        family = model_labels[slug].split(" — ")[0].split(" (")[0]
        summary_rows.append({
            "Model": model_labels[slug],
            "Family": family,
            "Recall": recall_score(yt, yhat),
            "Precision": precision_score(yt, yhat, zero_division=0),
            "F1-Score": f1_score(yt, yhat, zero_division=0),
            "ROC-AUC": roc_auc_score(yt, yp),
            "PR-AUC": average_precision_score(yt, yp),
            "True Positives": int(((yt == 1) & (yhat == 1)).sum()),
            "False Positives": int(((yt == 0) & (yhat == 1)).sum()),
        })

    # Add the calibrated BRF @ 0.75 point so visitors see the jump from 0.50 -> 0.75
    brf_75 = master_val[master_val["model_name"] == "brf_unstandardized_thresh75"]
    if len(brf_75) > 0:
        yt, yp, yhat = brf_75["actual"].values, brf_75["predicted_prob"].values, brf_75["predicted_class"].values
        summary_rows.append({
            "Model": "Balanced Random Forest (Calibrated @ 0.75)",
            "Family": "Balanced Random Forest",
            "Recall": recall_score(yt, yhat),
            "Precision": precision_score(yt, yhat, zero_division=0),
            "F1-Score": f1_score(yt, yhat, zero_division=0),
            "ROC-AUC": roc_auc_score(yt, yp),
            "PR-AUC": average_precision_score(yt, yp),
            "True Positives": int(((yt == 1) & (yhat == 1)).sum()),
            "False Positives": int(((yt == 0) & (yhat == 1)).sum()),
        })

    lb_df = pd.DataFrame(summary_rows)
    fig_frontier = px.scatter(
        lb_df, x="Recall", y="Precision", color="Family", size="PR-AUC",
        hover_name="Model",
        hover_data={"ROC-AUC": ":.3f", "F1-Score": ":.1%", "True Positives": True, "False Positives": True},
        title="Precision vs. Recall Frontier (Bubble Size = PR-AUC)",
        template="plotly_white", height=470
    )
    fig_frontier.update_traces(marker=dict(line=dict(width=1, color="black")))
    fig_frontier.update_xaxes(tickformat=".0%", range=[0, 1.0])
    fig_frontier.update_yaxes(tickformat=".0%", range=[0, 0.65])
    st.plotly_chart(fig_frontier, use_container_width=True)
    st.dataframe(
        lb_df.sort_values(by="PR-AUC", ascending=False).style.format({
            "Recall": "{:.1%}", "Precision": "{:.1%}", "F1-Score": "{:.1%}",
            "ROC-AUC": "{:.3f}", "PR-AUC": "{:.3f}"
        }),
        use_container_width=True
    )

# ==============================================================================
# TAB 4: FINAL TEST BENCHMARK & ERROR ANATOMY
# ==============================================================================
with tab4:
    st.subheader("Unseen Test Set Evaluation & Error Anatomy (Threshold = 0.75)")
    st.markdown(
        "Evaluated once on the completely held-out test set (1,307 Majority, 57 Rare Events; 4.2% prevalence). "
        "Explore how missed cases (FN) cluster right below the 0.75 cutoff and overlap with false alarms (FP)."
    )
    yt_test = test_df["actual"].values
    yp_test = test_df["predicted_prob"].values
    yhat_test = test_df["predicted_class"].values
    t1, t2, t3, t4 = st.columns(4)
    t1.metric("Test Recall", f"{recall_score(yt_test, yhat_test):.1%}", "36 / 57 caught")
    t2.metric("Test Precision", f"{precision_score(yt_test, yhat_test):.1%}", "57 false alarms", delta_color="inverse")
    t3.metric("Test ROC-AUC", f"{roc_auc_score(yt_test, yp_test):.3f}")
    t4.metric("Test PR-AUC", f"{average_precision_score(yt_test, yp_test):.3f}", "10x over 4.2% baseline")
    e1, e2 = st.columns(2)
    with e1:
        # Interactive Box + Strip Plot of Error Types
        fig_err = px.box(
            test_df, x="error_type", y="predicted_prob", color="error_type",
            category_orders={"error_type": ["TN", "FP", "FN", "TP"]},
            color_discrete_map={"TN": "#94a3b8", "FP": "#f4a582", "FN": "#b2182b", "TP": "#2166ac"},
            points="all", title="Probability Calibration by Outcome (Near-Miss Analysis)"
        )
        fig_err.add_hline(y=0.75, line_dash="dash", line_color="black", annotation_text="Cutoff = 0.75")
        fig_err.update_layout(template="plotly_white", showlegend=False, height=440)
        st.plotly_chart(fig_err, use_container_width=True)
    with e2:
        # Interactive Precision-Recall Curve on Test Set
        precs, recs, _ = precision_recall_curve(yt_test, yp_test)
        fig_pr = go.Figure()
        fig_pr.add_trace(go.Scatter(
            x=recs, y=precs, mode="lines", name="Balanced RF",
            line=dict(color="#b2182b", width=3)
        ))
        fig_pr.add_trace(go.Scatter(
            x=[recall_score(yt_test, yhat_test)], y=[precision_score(yt_test, yhat_test)],
            mode="markers", name="Cutoff = 0.75",
            marker=dict(size=13, color="black", symbol="star")
        ))
        fig_pr.add_hline(
            y=yt_test.mean(), line_dash="dot", line_color="gray",
            annotation_text="Random Baseline (4.2%)"
        )
        fig_pr.update_layout(
            title="Test Set Precision-Recall Curve",
            xaxis_title="Recall", yaxis_title="Precision",
            template="plotly_white", height=440
        )
        st.plotly_chart(fig_pr, use_container_width=True)