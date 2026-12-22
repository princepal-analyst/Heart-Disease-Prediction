"""
Heart Disease Risk Predictor — Streamlit interface (educational use only)
Run:  streamlit run app.py
(Run the notebook first so models/ and images/ exist.)
"""
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Heart Disease Predictor", page_icon="❤️", layout="wide")


def wide(fn, *args, **kwargs):
    """Call a Streamlit element at full width on both old and new Streamlit versions."""
    try:
        return fn(*args, width="stretch", **kwargs)          # newer Streamlit
    except TypeError:
        return fn(*args, use_container_width=True, **kwargs)  # older Streamlit


# ---------- value labels (same coding as the UCI / Kaggle heart dataset) ----------
SEX = {1: "Male", 0: "Female"}
CP = {0: "Typical angina", 1: "Atypical angina", 2: "Non-anginal pain", 3: "Asymptomatic"}
FBS = {0: "No (≤ 120 mg/dl)", 1: "Yes (> 120 mg/dl)"}
RESTECG = {0: "Normal", 1: "ST-T wave abnormality", 2: "Left ventricular hypertrophy"}
EXANG = {0: "No", 1: "Yes"}
SLOPE = {0: "Upsloping", 1: "Flat", 2: "Downsloping"}
THAL = {1: "Normal", 2: "Fixed defect", 3: "Reversible defect"}
LABELS = {"age": "Age", "sex": "Sex", "cp": "Chest pain type", "trestbps": "Resting blood pressure",
          "chol": "Cholesterol", "fbs": "Fasting blood sugar", "restecg": "Resting ECG",
          "thalach": "Max heart rate", "exang": "Exercise-induced angina", "oldpeak": "ST depression",
          "slope": "ST slope", "ca": "Major vessels (ca)", "thal": "Thalassemia"}
CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]


# ---------- cached loaders ----------
@st.cache_resource
def load_model():
    return joblib.load("models/heart_model.joblib")


@st.cache_data
def load_data():
    df = pd.read_csv("data/heart.csv").drop_duplicates()
    df.loc[(df["chol"] < 100) | (df["chol"] > 600), "chol"] = np.nan
    df.loc[(df["trestbps"] < 80) | (df["trestbps"] > 240), "trestbps"] = np.nan
    return df.reset_index(drop=True)


@st.cache_data
def load_results():
    res = pd.read_csv("models/model_results.csv", index_col=0)
    with open("models/best_model_summary.json") as f:
        return res, json.load(f)


try:
    model, data = load_model(), load_data()
    results, summary = load_results()
except FileNotFoundError:
    st.error("Model files not found. Run `heart_disease_prediction.ipynb` (Run All) first, then reload this page.")
    st.stop()

# reference values = typical patient WITHOUT disease (used for the "what drives this" explanation)
healthy = data[data["target"] == 0]
REF = {c: (healthy[c].mode().iloc[0] if c in CATEGORICAL else healthy[c].median())
       for c in LABELS}


def drivers(row):
    base = model.predict_proba(pd.DataFrame([row]))[0, 1]
    out = []
    for f in row:
        alt = dict(row)
        alt[f] = REF[f]
        out.append((f, base - model.predict_proba(pd.DataFrame([alt]))[0, 1]))
    return sorted(out, key=lambda t: -t[1])


# ---------- header ----------
st.title("❤️ Heart Disease Risk Predictor")
st.error("**Educational project — not medical advice.** This tool is trained on synthetic data and must not be "
         "used to diagnose or rule out any condition. If you have symptoms such as chest pain, shortness of "
         "breath or fainting, contact a doctor or emergency services immediately.", icon="⚠️")
tab_predict, tab_explore, tab_perf = st.tabs(["🩺 Risk check", "📊 Explore data", "🎯 Model performance"])

# =====================================================================
# TAB 1 — RISK CHECK
# =====================================================================
with tab_predict:
    left, right = st.columns([1.1, 1.2], gap="large")

    with left:
        st.subheader("Patient details")
        c1, c2 = st.columns(2)
        age = c1.slider("Age (years)", 20, 90, 54)
        sex = c2.selectbox("Sex", list(SEX), format_func=SEX.get)
        cp = st.selectbox("Chest pain type", list(CP), index=3, format_func=CP.get)
        c1, c2 = st.columns(2)
        trestbps = c1.number_input("Resting blood pressure (mm Hg)", 80, 240, 130)
        chol = c2.number_input("Cholesterol (mg/dl)", 100, 600, 245)
        thalach = c1.number_input("Max heart rate achieved", 60, 220, 150)
        oldpeak = c2.number_input("ST depression (oldpeak)", 0.0, 7.0, 1.0, step=0.1)
        fbs = c1.selectbox("Fasting blood sugar", list(FBS), format_func=FBS.get)
        exang = c2.selectbox("Exercise-induced angina", list(EXANG), format_func=EXANG.get)
        restecg = st.selectbox("Resting ECG result", list(RESTECG), format_func=RESTECG.get)
        c1, c2, c3 = st.columns(3)
        slope = c1.selectbox("ST slope", list(SLOPE), index=1, format_func=SLOPE.get)
        ca = c2.selectbox("Major vessels (0–3)", [0, 1, 2, 3])
        thal = c3.selectbox("Thalassemia", list(THAL), index=1, format_func=THAL.get)
        go = wide(st.button, "Check risk", type="primary")

    row = {"age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol, "fbs": fbs,
           "restecg": restecg, "thalach": thalach, "exang": exang, "oldpeak": oldpeak,
           "slope": slope, "ca": ca, "thal": thal}

    with right:
        st.subheader("Result")
        if not go:
            st.info("Enter the details and press **Check risk**.")
        else:
            prob = float(model.predict_proba(pd.DataFrame([row]))[0, 1])
            if prob < 0.30:
                band, icon = "Low", "🟢"
            elif prob < 0.60:
                band, icon = "Moderate", "🟡"
            else:
                band, icon = "High", "🔴"

            m1, m2 = st.columns(2)
            m1.metric("Model-estimated probability", f"{prob:.0%}")
            m2.metric("Risk band", f"{icon} {band}")
            st.progress(min(max(prob, 0.0), 1.0))
            st.caption("Bands: below 30% low · 30–60% moderate · above 60% high. These are model outputs on "
                       "synthetic data, not a clinical risk score.")

            up = [(f, d) for f, d in drivers(row) if d > 0.01][:3]
            st.write("**Inputs pushing this estimate up the most**")
            if up:
                for f, d in up:
                    st.write(f"- **{LABELS[f]}** — the estimate would drop by about {d * 100:.0f} percentage "
                             f"points if this matched the typical patient without disease in the dataset.")
                st.caption("Model-based what-if comparison; it shows what the model reacts to, not medical causes.")
            else:
                st.write("No single input stands out — your values are close to the typical no-disease profile.")

            st.write("**Your values vs. dataset averages**")
            sick = data[data["target"] == 1]
            comp = pd.DataFrame({
                "You": [age, trestbps, chol, thalach, oldpeak],
                "No disease (avg)": [healthy[c].mean() for c in ["age", "trestbps", "chol", "thalach", "oldpeak"]],
                "Disease (avg)": [sick[c].mean() for c in ["age", "trestbps", "chol", "thalach", "oldpeak"]],
            }, index=["Age", "Resting BP", "Cholesterol", "Max heart rate", "ST depression"]).round(1)
            wide(st.dataframe, comp)

# =====================================================================
# TAB 2 — EXPLORE
# =====================================================================
with tab_explore:
    st.subheader("Explore the dataset")
    f1, f2, f3 = st.columns(3)
    sex_f = f1.multiselect("Sex", list(SEX), format_func=SEX.get)
    cp_f = f2.multiselect("Chest pain type", list(CP), format_func=CP.get)
    ages = f3.slider("Age range", int(data["age"].min()), int(data["age"].max()),
                     (int(data["age"].min()), int(data["age"].max())))
    view = data[data["age"].between(*ages)]
    if sex_f:
        view = view[view["sex"].isin(sex_f)]
    if cp_f:
        view = view[view["cp"].isin(cp_f)]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Patients", f"{len(view):,}")
    k2.metric("With disease", f"{view['target'].mean():.0%}" if len(view) else "–")
    k3.metric("Median age", f"{view['age'].median():.0f}" if len(view) else "–")
    k4.metric("Median cholesterol", f"{view['chol'].median():.0f}" if len(view) else "–")

    if len(view) >= 10:
        a, b = st.columns(2)
        with a:
            st.write("**Disease rate by chest pain type (%)**")
            r = view.groupby("cp")["target"].mean().mul(100).rename(index=CP)
            st.bar_chart(r)
        with b:
            st.write("**Disease rate by age group (%)**")
            grp = pd.cut(view["age"], [0, 40, 50, 60, 70, 120], labels=["≤40", "41–50", "51–60", "61–70", "70+"])
            st.bar_chart(view.groupby(grp, observed=True)["target"].mean().mul(100))
        c, d = st.columns(2)
        with c:
            st.write("**Disease rate by number of vessels (ca) (%)**")
            st.bar_chart(view.groupby("ca")["target"].mean().mul(100))
        with d:
            st.write("**Max heart rate vs age**")
            st.scatter_chart(view.sample(min(len(view), 1500), random_state=1), x="age", y="thalach",
                             color="target")
        with st.expander("View data table"):
            wide(st.dataframe, view, hide_index=True)
    else:
        st.warning("Too few patients match these filters.")

# =====================================================================
# TAB 3 — PERFORMANCE
# =====================================================================
with tab_perf:
    st.subheader("Model comparison")
    st.write(f"Best model: **{summary['best_model']}** · tested on **{summary['n_test']}** held-out patients")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Accuracy", f"{summary['accuracy']:.1%}")
    k2.metric("Precision", f"{summary['precision']:.1%}")
    k3.metric("Recall", f"{summary['recall']:.1%}")
    k4.metric("F1", f"{summary['f1']:.2f}")
    k5.metric("ROC-AUC", f"{summary['roc_auc']:.3f}")
    wide(st.dataframe, results.style.format("{:.3f}"))
    with st.expander("What do these metrics mean?"):
        st.markdown("- **Precision** – of patients flagged as disease, how many truly have it.\n"
                    "- **Recall** – of patients who truly have disease, how many are caught "
                    "(most important for screening).\n"
                    "- **ROC-AUC** – how well sick patients are ranked above healthy ones (0.5 = guessing).")
    i1, i2 = st.columns(2)
    i1.image("images/05_confusion_roc.png", caption="Confusion matrix and ROC curves")
    i2.image("images/06_feature_importance.png", caption="Feature importance")
    st.info("The bundled dataset is synthetic. Retrain on real data before trusting these numbers.")
