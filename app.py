import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score

st.set_page_config(page_title="Rare-Event Prediction Simulator", layout="wide")

st.title("Rare-Event Classification & Threshold Calibration Simulator")
st.markdown("Explore how **resampling strategies**, **model architectures**, and **probability cutoff calibration** impact rare-event detection (`~2.6%–4.2%` positive class).")

# --- Sidebar Controls ---
st.sidebar.header("1. Select Experiment")
model_choice = st.sidebar.selectbox(
    "Model Family",
    ["Balanced Random Forest", "LightGBM", "XGBoost", "Random Forest", "Logistic Regression"]
)

# Map UI selections to your saved CSV slugs
file_map = {
    ("Balanced Random Forest", "Unstandardized (50/50 Bootstrap)"): "brf_unstandardized_thresh50_val_predictions.csv",
    ("Balanced Random Forest", "Standardized (50/50 Bootstrap)"): "brf_standardized_thresh50_val_predictions.csv",
    ("LightGBM", "Baseline (Imbalanced)"): "lgb_baseline_val_predictions.csv",
    ("LightGBM", "Random Upsampling"): "lgb_upsampled_val_predictions.csv",
    ("LightGBM", "SMOTE"): "lgb_smote_val_predictions.csv",
    ("LightGBM", "ADASYN"): "lgb_adasyn_val_predictions.csv",
    ("LightGBM", "Balanced Weights"): "lgb_balanced_val_predictions.csv",
    ("XGBoost", "Baseline (Imbalanced)"): "xgb_baseline_val_predictions.csv",
    ("XGBoost", "Random Upsampling"): "xgb_upsampled_val_predictions.csv",
    ("XGBoost", "SMOTE"): "xgb_smote_val_predictions.csv",
    ("XGBoost", "ADASYN"): "xgb_adasyn_val_predictions.csv",
    ("XGBoost", "Balanced Weights"): "xgb_balanced_val_predictions.csv",
    ("Random Forest", "Baseline (Imbalanced)"): "rf_baseline_val_predictions.csv",
    ("Random Forest", "Random Upsampling"): "rf_upsampled_val_predictions.csv",
    ("Random Forest", "SMOTE"): "rf_smote_val_predictions.csv",
    ("Random Forest", "ADASYN"): "rf_adasyn_val_predictions.csv",
    ("Random Forest", "Balanced Weights"): "rf_balanced_val_predictions.csv",
    ("Logistic Regression", "Baseline (Imbalanced)"): "logreg_baseline_val_predictions.csv",
    ("Logistic Regression", "Random Upsampling"): "logreg_upsampled_val_predictions.csv",
    ("Logistic Regression", "SMOTE"): "logreg_smote_val_predictions.csv",
    ("Logistic Regression", "ADASYN"): "logreg_adasyn_val_predictions.csv",
}

available_techniques = [k[1] for k in file_map.keys() if k[0] == model_choice]
sampling_choice = st.sidebar.selectbox("Resampling / Weighting Strategy", available_techniques)

st.sidebar.header("2. Calibrate Decision Cutoff")
default_thresh = 0.75 if model_choice == "Balanced Random Forest" else 0.50
threshold = st.sidebar.slider("Probability Threshold", min_value=0.10, max_value=0.95, value=default_thresh, step=0.05)

# --- Load Saved Predictions ---
pred_dir = "predictions"  # Relative path for GitHub/deployment portability
df = pd.read_csv(f"{pred_dir}/{file_map[(model_choice, sampling_choice)]}")

y_true = df["actual"].values
y_prob = df["predicted_prob"].values
y_pred = (y_prob >= threshold).astype(int)

tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
rec = recall_score(y_true, y_pred, zero_division=0)
prec = precision_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_true, y_prob)
pr_auc = average_precision_score(y_true, y_prob)

# --- Top KPI Metrics Row ---
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Recall (Caught)", f"{rec:.1%}", f"{tp} / {tp + fn} events")
c2.metric("Precision", f"{prec:.1%}", f"{fp} false alarms", delta_color="inverse")
c3.metric("F1-Score", f"{f1:.1%}")
c4.metric("ROC-AUC", f"{roc_auc:.3f}")
c5.metric("PR-AUC", f"{pr_auc:.3f}")

# --- Interactive Plotly Charts ---
col_left, col_right = st.columns([1.3, 1])

with col_left:
    # 1. Probability Distribution + Live Threshold Cutoff Line
    fig_hist = go.Figure()
    fig_hist.add_trace(go.Histogram(
        x=df[df["actual"] == 0]["predicted_prob"],
        name="Majority Class (0)", nbinsx=40, marker_color="#4c78a8", opacity=0.65
    ))
    fig_hist.add_trace(go.Histogram(
        x=df[df["actual"] == 1]["predicted_prob"],
        name="Minority Rare Event (1)", nbinsx=40, marker_color="#e45756", opacity=0.85
    ))
    fig_hist.add_vline(
        x=threshold, line_width=3, line_dash="dash", line_color="black",
        annotation_text=f"Cutoff = {threshold:.2f}", annotation_position="top right"
    )
    fig_hist.update_layout(
        title="Predicted Probability Shift & Live Decision Cutoff",
        xaxis_title="Predicted Probability of Rare Event",
        yaxis_title="Sample Count (Log Scale)",
        yaxis_type="log",
        barmode="overlay",
        template="plotly_white",
        height=430
    )
    st.plotly_chart(fig_hist, use_container_width=True)

with col_right:
    # 2. Live Updating Confusion Matrix
    cm = np.array([[tn, fp], [fn, tp]])
    fig_cm = px.imshow(
        cm, text_auto=True, color_continuous_scale="Reds",
        labels=dict(x="Predicted Label", y="True Label", color="Count"),
        x=["Majority (0)", "Rare Event (1)"],
        y=["Majority (0)", "Rare Event (1)"]
    )
    fig_cm.update_traces(textfont_size=18)
    fig_cm.update_layout(
        title=f"Live Confusion Matrix @ Threshold = {threshold:.2f}",
        coloraxis_showscale=False,
        template="plotly_white",
        height=430
    )
    st.plotly_chart(fig_cm, use_container_width=True)
