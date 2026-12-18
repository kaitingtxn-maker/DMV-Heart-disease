"""Heart Disease Risk Explorer – Streamlit app built from DMV_FP.ipynb.

Run with:  streamlit run app.py
Expects heart.csv and o2Saturation.csv in the same folder as this file
(or upload them from the sidebar).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve, silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="Heart Risk Explorer", page_icon="🫀", layout="wide")
sns.set_theme(style="whitegrid")

HERE = Path(__file__).parent
NUM_COLS = ["age", "trtbps", "chol", "thalachh", "oldpeak"]
CAT_COLS = ["sex", "cp", "fbs", "restecg", "exng", "slp", "caa", "thall"]
CLUSTER_FEATURES = ["age", "trtbps", "chol", "thalachh", "oldpeak",
                    "cp", "exng", "slp", "caa", "thall"]
TARGET = "output"
BLUE, ORANGE = "#4C72B0", "#DD8452"
LABELS = {0: "Lower Risk (0)", 1: "Higher Risk (1)"}


# ----------------------------------------------------------------- data ----
@st.cache_data
def load_data(heart_src, o2_src):
    heart = pd.read_csv(heart_src)
    o2 = pd.read_csv(o2_src, header=None, names=["O2_Saturation"])
    clean = heart.drop_duplicates().reset_index(drop=True)
    return heart, o2, clean


def resolve_sources():
    """Use local CSVs if present, otherwise ask for uploads."""
    heart_path, o2_path = HERE / "heart.csv", HERE / "o2Saturation.csv"
    if heart_path.exists() and o2_path.exists():
        return heart_path, o2_path
    st.sidebar.warning("CSV files not found next to app.py – please upload them.")
    h = st.sidebar.file_uploader("heart.csv", type="csv")
    o = st.sidebar.file_uploader("o2Saturation.csv", type="csv")
    if h is None or o is None:
        st.info("Upload both CSV files in the sidebar to begin.")
        st.stop()
    return h, o


@st.cache_resource
def train_model(df: pd.DataFrame):
    X, y = df[NUM_COLS + CAT_COLS], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore",
                              sparse_output=False), CAT_COLS),
    ])
    pipe = Pipeline([("preprocessor", pre),
                     ("classifier", LogisticRegression(max_iter=1000, random_state=42))])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_auc = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc")
    cv_acc = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="accuracy")
    pipe.fit(X_tr, y_tr)
    return pipe, X_te, y_te, cv_auc, cv_acc


@st.cache_data
def cluster_scan(df: pd.DataFrame, k_max: int = 8):
    Xs = StandardScaler().fit_transform(df[CLUSTER_FEATURES])
    ks, inertias, sils = list(range(2, k_max + 1)), [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=20, random_state=42).fit(Xs)
        inertias.append(km.inertia_)
        sils.append(silhouette_score(Xs, km.labels_))
    return ks, inertias, sils


@st.cache_data
def run_kmeans(df: pd.DataFrame, k: int):
    Xs = StandardScaler().fit_transform(df[CLUSTER_FEATURES])
    out = df.copy()
    out["Cluster"] = KMeans(n_clusters=k, n_init=20, random_state=42).fit_predict(Xs)
    pca = PCA(n_components=2, random_state=42)
    comps = pca.fit_transform(Xs)
    out["PCA1"], out["PCA2"] = comps[:, 0], comps[:, 1]
    return out, pca.explained_variance_ratio_ * 100


# ---------------------------------------------------------------- layout ---
st.title("🫀 Heart Disease Risk Explorer")
st.caption("EDA, logistic regression and K-means clustering on the heart.csv "
           "dataset, with an SpO₂ side-analysis. Educational project – not medical advice.")

heart_src, o2_src = resolve_sources()
heart_raw, o2, heart = load_data(heart_src, o2_src)

tab_data, tab_eda, tab_model, tab_cluster, tab_predict = st.tabs(
    ["📋 Data", "📊 EDA", "🤖 Logistic Regression", "🧩 K-Means", "🩺 Predict"])

# ------------------------------------------------------------------ Data ---
with tab_data:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("heart.csv rows", len(heart_raw))
    c2.metric("Duplicates removed", int(heart_raw.duplicated().sum()))
    c3.metric("Cleaned rows", len(heart))
    c4.metric("SpO₂ readings", f"{len(o2):,}")
    st.info("o2Saturation.csv has no patient ID key, so it cannot be joined to "
            "heart.csv. It is analysed separately.")

    st.subheader("Cleaned heart data")
    st.dataframe(heart, width="stretch", height=280)
    st.subheader("Continuous feature summary")
    st.dataframe(heart[NUM_COLS].agg(["count", "mean", "median", "min", "max", "std"]).round(2),
                 width="stretch")

    st.subheader("IQR outlier count")
    rows = []
    for col in NUM_COLS:
        q1, q3 = heart[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n = int(((heart[col] < lo) | (heart[col] > hi)).sum())
        rows.append({"feature": col, "outliers": n,
                     "lower bound": round(lo, 1), "upper bound": round(hi, 1)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

# ------------------------------------------------------------------- EDA ---
with tab_eda:
    c1, c2 = st.columns(2)
    with c1:
        counts = heart[TARGET].value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.bar([LABELS[i] for i in counts.index], counts.values,
                      color=[BLUE, ORANGE], width=0.55)
        for b, c in zip(bars, counts.values):
            ax.text(b.get_x() + b.get_width() / 2, c + 3,
                    f"{c} ({c / len(heart) * 100:.1f}%)", ha="center", fontweight="bold")
        ax.set_ylim(0, counts.max() * 1.2)
        ax.set_title("Target distribution", fontweight="bold")
        st.pyplot(fig)

    with c2:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(data=heart, x="age", hue=TARGET, kde=True,
                     palette=[BLUE, ORANGE], alpha=0.45, ax=ax)
        ax.set_title("Age distribution by risk status", fontweight="bold")
        ax.legend(title="Risk", labels=[LABELS[1], LABELS[0]])
        st.pyplot(fig)

    c3, c4 = st.columns(2)
    with c3:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.scatterplot(data=heart, x="thalachh", y="oldpeak", hue=TARGET,
                        palette=[BLUE, ORANGE], alpha=0.8, s=55, ax=ax)
        ax.set_title("Max heart rate vs ST depression", fontweight="bold")
        h, _ = ax.get_legend_handles_labels()
        ax.legend(h, [LABELS[0], LABELS[1]], title="Risk")
        st.pyplot(fig)
    with c4:
        cp_risk = heart.groupby("cp")[TARGET].mean() * 100
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.bar([f"Type {i}" for i in cp_risk.index], cp_risk.values,
                      color="#55A868", width=0.55)
        for b, v in zip(bars, cp_risk.values):
            ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.1f}%",
                    ha="center", fontweight="bold")
        ax.set_ylim(0, 100)
        ax.set_ylabel("% higher risk")
        ax.set_title("Higher-risk rate by chest pain type", fontweight="bold")
        st.pyplot(fig)

    c5, c6 = st.columns(2)
    with c5:
        bins = st.slider("SpO₂ histogram bins", 5, 50, 18)
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(o2["O2_Saturation"], bins=bins, kde=True, color="#2b8cbe", ax=ax)
        ax.axvline(o2["O2_Saturation"].mean(), color="crimson", ls="--", lw=1.8,
                   label=f"Mean: {o2['O2_Saturation'].mean():.2f}%")
        ax.axvline(o2["O2_Saturation"].median(), color="darkorange", ls=":", lw=1.8,
                   label=f"Median: {o2['O2_Saturation'].median():.2f}%")
        ax.set_xlabel("SpO₂ (%)")
        ax.set_title("O₂ saturation", fontweight="bold")
        ax.legend()
        st.pyplot(fig)
    with c6:
        st.write("")  # align with slider above
        st.write("")
        corr = heart.drop(columns=[c for c in ["Cluster", "PCA1", "PCA2"] if c in heart]).corr()
        fig, ax = plt.subplots(figsize=(6.4, 4.8))
        sns.heatmap(corr, mask=np.triu(np.ones_like(corr, dtype=bool)), cmap="coolwarm",
                    center=0, annot=True, fmt=".2f", annot_kws={"size": 7}, ax=ax,
                    cbar_kws={"shrink": 0.8})
        ax.set_title("Feature correlation matrix", fontweight="bold")
        st.pyplot(fig)

    st.subheader("SpO₂ summary")
    st.dataframe(o2.describe().round(4).T, width="stretch")

# ----------------------------------------------------------------- Model ---
pipe, X_te, y_te, cv_auc, cv_acc = train_model(heart)
y_pred = pipe.predict(X_te)
y_prob = pipe.predict_proba(X_te)[:, 1]

with tab_model:
    st.subheader("5-fold stratified cross-validation (train set)")
    c1, c2 = st.columns(2)
    c1.metric("CV ROC-AUC", f"{cv_auc.mean():.4f}", f"± {cv_auc.std():.4f}", delta_color="off")
    c2.metric("CV Accuracy", f"{cv_acc.mean():.4f}", f"± {cv_acc.std():.4f}", delta_color="off")

    st.subheader("Test-set evaluation (80/20 stratified split)")
    m = st.columns(5)
    m[0].metric("Accuracy", f"{accuracy_score(y_te, y_pred):.3f}")
    m[1].metric("Precision", f"{precision_score(y_te, y_pred):.3f}")
    m[2].metric("Recall", f"{recall_score(y_te, y_pred):.3f}")
    m[3].metric("F1", f"{f1_score(y_te, y_pred):.3f}")
    m[4].metric("ROC-AUC", f"{roc_auc_score(y_te, y_prob):.3f}")

    c1, c2, c3 = st.columns(3)
    with c1:
        fig, ax = plt.subplots(figsize=(5, 4.2))
        ConfusionMatrixDisplay(confusion_matrix(y_te, y_pred),
                               display_labels=["Lower", "Higher"]).plot(
            ax=ax, cmap="Blues", colorbar=False)
        ax.set_title("Confusion matrix", fontweight="bold")
        st.pyplot(fig)
    with c2:
        fpr, tpr, _ = roc_curve(y_te, y_prob)
        fig, ax = plt.subplots(figsize=(5, 4.2))
        ax.plot(fpr, tpr, color="darkorange", lw=2,
                label=f"AUC = {roc_auc_score(y_te, y_prob):.3f}")
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_title("ROC curve", fontweight="bold")
        ax.legend(loc="lower right")
        st.pyplot(fig)
    with c3:
        names = NUM_COLS + list(
            pipe.named_steps["preprocessor"].named_transformers_["cat"].get_feature_names_out(CAT_COLS))
        coefs = pd.Series(pipe.named_steps["classifier"].coef_[0], index=names).sort_values()
        fig, ax = plt.subplots(figsize=(5, 4.2))
        coefs.plot(kind="barh", color=["#d9534f" if c < 0 else "#5cb85c" for c in coefs], ax=ax)
        ax.axvline(0, color="black", lw=0.8)
        ax.tick_params(axis="y", labelsize=7)
        ax.set_title("Log-odds coefficients", fontweight="bold")
        st.pyplot(fig)

# --------------------------------------------------------------- K-Means ---
with tab_cluster:
    ks, inertias, sils = cluster_scan(heart)
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(ks, inertias, marker="o", color=BLUE, lw=2)
        ax.set_xlabel("k"); ax.set_ylabel("Inertia")
        ax.set_title("Elbow method", fontweight="bold")
        st.pyplot(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(ks, sils, marker="s", color="#55A868", lw=2)
        ax.set_xlabel("k"); ax.set_ylabel("Mean silhouette")
        ax.set_title("Silhouette score by k", fontweight="bold")
        st.pyplot(fig)

    k = st.slider("Number of clusters (notebook uses k = 2)", 2, 8, 2)
    clustered, var_exp = run_kmeans(heart, k)

    summary = clustered.groupby("Cluster")[CLUSTER_FEATURES + [TARGET]].mean().round(2)
    summary["Patient_Count"] = clustered["Cluster"].value_counts()
    summary["High_Risk_Rate_%"] = (clustered.groupby("Cluster")[TARGET].mean() * 100).round(1)
    st.subheader("Cluster profile")
    st.dataframe(summary, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(6.5, 5))
        sns.scatterplot(data=clustered, x="PCA1", y="PCA2", hue="Cluster",
                        palette="viridis", s=65, alpha=0.85, ax=ax)
        ax.set_xlabel(f"PC1 ({var_exp[0]:.1f}% variance)")
        ax.set_ylabel(f"PC2 ({var_exp[1]:.1f}% variance)")
        ax.set_title(f"K-means clusters in PCA space (k={k})", fontweight="bold")
        st.pyplot(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(6.5, 5))
        sns.scatterplot(data=clustered, x="PCA1", y="PCA2", hue=TARGET,
                        palette=[BLUE, ORANGE], s=65, alpha=0.85, ax=ax)
        ax.set_xlabel(f"PC1 ({var_exp[0]:.1f}% variance)")
        ax.set_ylabel(f"PC2 ({var_exp[1]:.1f}% variance)")
        ax.set_title("Actual risk labels in the same PCA space", fontweight="bold")
        h, _ = ax.get_legend_handles_labels()
        ax.legend(h, [LABELS[0], LABELS[1]], title="Actual")
        st.pyplot(fig)

# --------------------------------------------------------------- Predict ---
with tab_predict:
    st.subheader("Estimate risk for a single patient")
    st.caption("Uses the logistic-regression pipeline trained above. "
               "For learning purposes only – not a diagnostic tool.")
    r = heart  # for slider ranges
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.slider("Age", int(r.age.min()), int(r.age.max()), 55)
        trtbps = st.slider("Resting BP (trtbps)", int(r.trtbps.min()), int(r.trtbps.max()), 130)
        chol = st.slider("Cholesterol (chol)", int(r.chol.min()), int(r.chol.max()), 240)
        thalachh = st.slider("Max heart rate (thalachh)", int(r.thalachh.min()),
                             int(r.thalachh.max()), 150)
        oldpeak = st.slider("ST depression (oldpeak)", 0.0, float(r.oldpeak.max()), 1.0, 0.1)
    with c2:
        sex = st.selectbox("Sex", [0, 1], format_func=lambda v: {0: "0 – Female", 1: "1 – Male"}[v])
        cp = st.selectbox("Chest pain type (cp)", sorted(r.cp.unique()))
        fbs = st.selectbox("Fasting blood sugar > 120 (fbs)", sorted(r.fbs.unique()))
        restecg = st.selectbox("Resting ECG (restecg)", sorted(r.restecg.unique()))
    with c3:
        exng = st.selectbox("Exercise-induced angina (exng)", sorted(r.exng.unique()))
        slp = st.selectbox("Slope (slp)", sorted(r.slp.unique()))
        caa = st.selectbox("Major vessels (caa)", sorted(r.caa.unique()))
        thall = st.selectbox("Thalassemia (thall)", sorted(r.thall.unique()))

    row = pd.DataFrame([dict(age=age, trtbps=trtbps, chol=chol, thalachh=thalachh,
                             oldpeak=oldpeak, sex=sex, cp=cp, fbs=fbs, restecg=restecg,
                             exng=exng, slp=slp, caa=caa, thall=thall)])
    p = float(pipe.predict_proba(row[NUM_COLS + CAT_COLS])[0, 1])
    st.metric("Predicted probability of 'Higher Risk' (output = 1)", f"{p * 100:.1f}%")
    st.progress(p)
    st.write("**Prediction:**", LABELS[int(p >= 0.5)])
