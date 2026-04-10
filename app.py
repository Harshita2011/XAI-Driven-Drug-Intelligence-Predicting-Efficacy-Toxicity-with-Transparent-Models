from pathlib import Path
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
from lime.lime_tabular import LimeTabularExplainer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import RepeatedStratifiedKFold

try:
    from streamlit.runtime.scriptrunner import get_script_run_ctx
except Exception:  # pragma: no cover
    get_script_run_ctx = None


def is_streamlit_context() -> bool:
    if get_script_run_ctx is None:
        return False
    try:
        return get_script_run_ctx() is not None
    except Exception:
        return False


if is_streamlit_context():
    cache_data = st.cache_data
    cache_resource = st.cache_resource
else:
    def cache_data(func=None, **_kwargs):
        if func is None:
            return lambda f: f
        return func

    def cache_resource(func=None, **_kwargs):
        if func is None:
            return lambda f: f
        return func

FEATURES = ["Molecular Weight", "LogP", "HBA", "HBD", "TPSA"]
TOXICITY_ENDPOINTS = ["NR-AR", "NR-ER", "SR-MMP"]
TOXICITY_TARGET = "Toxicity"
TARGETS = ["Efficacy", TOXICITY_TARGET]
APP_VERSION = "2026.03.29-v2-all-pages"


@cache_data
def load_data() -> tuple[pd.DataFrame, LabelEncoder]:
    base_dir = Path(__file__).resolve().parent
    chembl = pd.read_csv(base_dir / "archive" / "molecule_classification_dataset.csv")
    tox21 = pd.read_csv(base_dir / "archive (1)" / "tox21.csv")

    chembl.columns = chembl.columns.str.strip()
    tox21.columns = tox21.columns.str.strip()

    chembl = chembl.rename(columns={"smiles": "SMILES"})
    tox21 = tox21.rename(columns={"smiles": "SMILES"})

    if "Unnamed: 0" in chembl.columns:
        chembl = chembl.drop(columns=["Unnamed: 0"])

    chembl["SMILES"] = chembl["SMILES"].astype(str).str.strip()
    tox21["SMILES"] = tox21["SMILES"].astype(str).str.strip()

    merged = pd.merge(chembl, tox21, on="SMILES", how="inner")

    # Normalize descriptor columns that may be suffixed after merge (e.g., 'Molecular Weight_x'/'_y')
    for col in FEATURES:
        if col not in merged.columns:
            cx = f"{col}_x"
            cy = f"{col}_y"
            if cx in merged.columns and cy in merged.columns:
                merged[col] = pd.to_numeric(merged[cx], errors="coerce").fillna(
                    pd.to_numeric(merged[cy], errors="coerce")
                )
            elif cx in merged.columns:
                merged[col] = pd.to_numeric(merged[cx], errors="coerce")
            elif cy in merged.columns:
                merged[col] = pd.to_numeric(merged[cy], errors="coerce")
            else:
                merged[col] = pd.NA
        else:
            merged[col] = pd.to_numeric(merged[col], errors="coerce")

    merged = merged.dropna(subset=FEATURES)

    label_encoder = LabelEncoder()
    merged["Protein"] = merged["Protein"].astype(str).str.strip()
    merged["Efficacy"] = label_encoder.fit_transform(merged["Protein"])

    for tox_col in TOXICITY_ENDPOINTS:
        merged[tox_col] = pd.to_numeric(merged[tox_col], errors="coerce").fillna(0.0)
        merged[tox_col] = (merged[tox_col] > 0).astype(int)
    merged[TOXICITY_TARGET] = merged[TOXICITY_ENDPOINTS].max(axis=1).astype(int)

    return merged, label_encoder


@cache_resource
def train_models(
    df: pd.DataFrame, test_size: float, random_state: int, n_estimators: int, max_depth: int
):
    x = df[FEATURES]
    y = df[TARGETS]

    class_counts = y["Efficacy"].value_counts()
    stratify_col = y["Efficacy"] if class_counts.min() >= 2 else None

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state, stratify=stratify_col
    )

    tree_depth = None if max_depth <= 0 else max_depth

    rf_model = MultiOutputClassifier(
        RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            class_weight="balanced",
            max_depth=tree_depth,
        )
    )
    dt_model = MultiOutputClassifier(
        DecisionTreeClassifier(
            random_state=random_state,
            class_weight="balanced",
            max_depth=tree_depth,
        )
    )

    rf_model.fit(x_train, y_train)
    dt_model.fit(x_train, y_train)

    rf_pred = rf_model.predict(x_test)
    dt_pred = dt_model.predict(x_test)

    def calc_acc(pred):
        per_target = {}
        for idx, col in enumerate(y_test.columns):
            per_target[col] = accuracy_score(y_test.iloc[:, idx], pred[:, idx])
        return per_target, float(np.mean(list(per_target.values())))

    rf_acc, rf_avg = calc_acc(rf_pred)
    dt_acc, dt_avg = calc_acc(dt_pred)

    return {
        "x_train": x_train,
        "x_test": x_test,
        "y_train": y_train,
        "y_test": y_test,
        "rf_model": rf_model,
        "dt_model": dt_model,
        "rf_pred": rf_pred,
        "dt_pred": dt_pred,
        "rf_acc": rf_acc,
        "dt_acc": dt_acc,
        "rf_avg": rf_avg,
        "dt_avg": dt_avg,
    }


@cache_resource
def ml_pipeline_reference_metrics() -> dict:
    # Mirror ml.py evaluation so dashboard can show apples-to-apples numbers.
    import ml

    base_dir = Path(__file__).resolve().parent
    chembl, tox21 = ml.load_data(base_dir)
    chembl, tox21, _ = ml.preprocess(chembl, tox21)
    merged = ml.get_merged(chembl, tox21)
    eff_model, tox_model = ml.train_base_models(chembl, tox21)

    x = merged[FEATURES]
    y_final = merged[TOXICITY_TARGET]

    rkf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    acc_scores = []
    f1_scores = []

    for train_idx, test_idx in rkf.split(x, y_final):
        x_train, x_test = x.iloc[train_idx], x.iloc[test_idx]
        y_train, y_test = y_final.iloc[train_idx], y_final.iloc[test_idx]

        eff_train = eff_model.predict_proba(x_train)
        tox_train = tox_model.predict_proba(x_train)
        eff_test = eff_model.predict_proba(x_test)
        tox_test = tox_model.predict_proba(x_test)

        x_meta_train = np.hstack([eff_train, tox_train])
        x_meta_test = np.hstack([eff_test, tox_test])

        meta_model = DecisionTreeClassifier(random_state=42)
        meta_model.fit(x_meta_train, y_train)
        y_pred = meta_model.predict(x_meta_test)

        acc_scores.append(accuracy_score(y_test, y_pred))
        f1_scores.append(f1_score(y_test, y_pred, average="weighted"))

    return {
        "acc_mean": float(np.mean(acc_scores)),
        "acc_std": float(np.std(acc_scores)),
        "f1_mean": float(np.mean(f1_scores)),
        "f1_std": float(np.std(f1_scores)),
        "samples": int(len(merged)),
    }


def normalized_shap_importance(shap_values, n_features: int) -> np.ndarray:
    if isinstance(shap_values, list):
        arr = np.stack([np.asarray(sv) for sv in shap_values], axis=0)
        mean_abs = np.mean(np.abs(arr), axis=(0, 1))
    else:
        arr = np.asarray(shap_values)
        if arr.ndim == 2:
            mean_abs = np.mean(np.abs(arr), axis=0)
        elif arr.ndim == 3:
            if arr.shape[1] == n_features:
                mean_abs = np.mean(np.abs(arr), axis=(0, 2))
            elif arr.shape[2] == n_features:
                mean_abs = np.mean(np.abs(arr), axis=(0, 1))
            elif arr.shape[0] == n_features:
                mean_abs = np.mean(np.abs(arr), axis=(1, 2))
            else:
                raise ValueError("Unable to identify feature axis in SHAP output.")
        else:
            raise ValueError(f"Unsupported SHAP output shape: {arr.shape}")

    return mean_abs / (mean_abs.sum() + 1e-12)


def feature_baseline_context(sample_df: pd.DataFrame, reference_df: pd.DataFrame) -> pd.DataFrame:
    sample_row = sample_df.iloc[0]
    rows = []
    for feature in FEATURES:
        value = float(sample_row[feature])
        median = float(reference_df[feature].median())
        delta = value - median
        if abs(delta) < 1e-9:
            relation = "Near dataset median"
        elif delta > 0:
            relation = "Higher than typical"
        else:
            relation = "Lower than typical"
        rows.append(
            {
                "Feature": feature,
                "Sample Value": round(value, 3),
                "Dataset Median": round(median, 3),
                "Relative Position": relation,
            }
        )
    return pd.DataFrame(rows)


def build_explanation_table(explanation) -> pd.DataFrame:
    rows = []
    for rule, weight in explanation.as_list():
        rows.append(
            {
                "Rule": rule,
                "Effect": "Supports prediction" if weight >= 0 else "Pushes against prediction",
                "Weight": round(float(weight), 4),
                "Strength": round(abs(float(weight)), 4),
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values("Strength", ascending=False).reset_index(drop=True)
    return out


def summarize_lime_explanation(explanation, predicted_label: str, top_n: int = 3) -> str:
    table = build_explanation_table(explanation)
    if table.empty:
        return f"The model predicted {predicted_label}, but LIME could not extract clear local factors."

    supporting = table[table["Effect"] == "Supports prediction"].head(top_n)["Rule"].tolist()
    opposing = table[table["Effect"] == "Pushes against prediction"].head(top_n)["Rule"].tolist()

    parts = [f"The model predicted {predicted_label} mainly because"]
    if supporting:
        parts.append(", ".join(supporting))
    else:
        parts.append("no strong supporting factor stood out")
    sentence = "".join(parts) + "."

    if opposing:
        sentence += " Factors pulling the decision the other way were " + ", ".join(opposing) + "."

    return sentence


def summarize_global_shap(norm_shap: np.ndarray) -> str:
    order = np.argsort(norm_shap)[::-1]
    top_features = [FEATURES[idx] for idx in order[:3]]
    top_values = [norm_shap[idx] for idx in order[:3]]
    return (
        f"Across the test set, the model relied most on {top_features[0]} ({top_values[0]:.1%}), "
        f"{top_features[1]} ({top_values[1]:.1%}), and {top_features[2]} ({top_values[2]:.1%})."
    )


def explainability_brief(local_details: dict, local_target: str) -> str:
    if local_target == "Efficacy":
        return (
            f"The selected molecule is classified as `{local_details['efficacy_label']}` "
            f"with {local_details['efficacy_confidence']:.1%} confidence. "
            f"Its estimated toxicity risk is {local_details['toxicity_risk_prob']:.1%}, "
            f"placing it in the category `{local_details['category']}`."
        )

    toxicity_label = "toxic" if local_details["toxicity_pred"] == 1 else "non-toxic"
    return (
        f"The selected molecule is assessed as `{toxicity_label}` "
        f"with estimated toxicity risk of {local_details['toxicity_risk_prob']:.1%}. "
        f"The corresponding efficacy class is `{local_details['efficacy_label']}`, "
        f"and the overall portfolio category is `{local_details['category']}`."
    )


def extract_local_shap_values(
    shap_values,
    instance_idx: int,
    n_features: int,
    class_idx: int | None = None,
) -> np.ndarray:
    if isinstance(shap_values, list):
        target_class_idx = 0 if class_idx is None else int(class_idx)
        return np.asarray(shap_values[target_class_idx][instance_idx], dtype=float)

    arr = np.asarray(shap_values)
    if arr.ndim == 2:
        return np.asarray(arr[instance_idx], dtype=float)

    if arr.ndim == 3:
        target_class_idx = 0 if class_idx is None else int(class_idx)
        if arr.shape[1] == n_features:
            return np.asarray(arr[instance_idx, :, target_class_idx], dtype=float)
        if arr.shape[2] == n_features:
            return np.asarray(arr[target_class_idx, instance_idx, :], dtype=float)
        if arr.shape[0] == n_features:
            return np.asarray(arr[:, instance_idx, target_class_idx], dtype=float)

    raise ValueError(f"Unsupported SHAP output shape for local explanation: {arr.shape}")


def build_local_shap_table(
    shap_values,
    instance_idx: int,
    n_features: int,
    feature_names: list[str],
    class_idx: int | None = None,
) -> pd.DataFrame:
    local_vals = extract_local_shap_values(shap_values, instance_idx, n_features, class_idx)
    rows = []
    for feature, contribution in zip(feature_names, local_vals):
        contribution = float(contribution)
        rows.append(
            {
                "Feature": feature,
                "Contribution": round(contribution, 4),
                "Direction": "Increases model score" if contribution >= 0 else "Decreases model score",
                "Magnitude": round(abs(contribution), 4),
            }
        )
    return pd.DataFrame(rows).sort_values("Magnitude", ascending=False).reset_index(drop=True)


def summarize_local_shap(local_shap_table: pd.DataFrame, target_name: str, top_n: int = 3) -> str:
    if local_shap_table.empty:
        return f"SHAP could not isolate the main feature contributions for {target_name}."

    up = local_shap_table[local_shap_table["Contribution"] > 0]["Feature"].head(top_n).tolist()
    down = local_shap_table[local_shap_table["Contribution"] < 0]["Feature"].head(top_n).tolist()

    sentence = f"For {target_name}, the strongest upward pushes came from "
    sentence += ", ".join(up) if up else "no clearly positive feature contributions"
    sentence += "."
    if down:
        sentence += " The strongest downward pushes came from " + ", ".join(down) + "."
    return sentence


def drug_category(efficacy: int, toxicity_pred: int) -> str:
    if efficacy > 0 and toxicity_pred == 0:
        return "Best candidate (high efficacy, low toxicity)"
    if efficacy > 0 and toxicity_pred > 0:
        return "Effective but toxic"
    if efficacy == 0 and toxicity_pred == 0:
        return "Safe but ineffective"
    return "Poor candidate"


def get_model(bundle: dict, model_name: str) -> MultiOutputClassifier:
    return bundle["rf_model"] if model_name == "Random Forest" else bundle["dt_model"]


def get_prediction_details(
    model: MultiOutputClassifier, sample_df: pd.DataFrame, encoder: LabelEncoder
) -> dict:
    pred = model.predict(sample_df)[0]
    efficacy_class_id = int(pred[0])
    efficacy_label = (
        encoder.classes_[efficacy_class_id] if efficacy_class_id < len(encoder.classes_) else str(efficacy_class_id)
    )
    toxicity_pred = int(pred[1])
    score = int(efficacy_class_id - toxicity_pred)

    output = {
        "efficacy_id": efficacy_class_id,
        "efficacy_label": efficacy_label,
        "toxicity_pred": toxicity_pred,
        "drug_score": score,
        "category": drug_category(efficacy_class_id, toxicity_pred),
    }

    probs = {}
    for idx, target in enumerate(TARGETS):
        probs[target] = model.estimators_[idx].predict_proba(sample_df)[0]
    output["probs"] = probs

    efficacy_probs = probs["Efficacy"]
    toxicity_probs = probs[TOXICITY_TARGET]
    output["efficacy_confidence"] = float(np.max(efficacy_probs))
    output["toxicity_risk_prob"] = float(toxicity_probs[1] if len(toxicity_probs) > 1 else toxicity_probs[0])
    return output


def score_candidates_df(
    model: MultiOutputClassifier, df: pd.DataFrame, encoder: LabelEncoder
) -> pd.DataFrame:
    sample_df = df[FEATURES].copy()
    pred = model.predict(sample_df)

    out = df.copy()
    out["Pred_Efficacy"] = pred[:, 0].astype(int)
    out["Pred_Toxicity"] = pred[:, 1].astype(int)
    out["Drug_Score"] = out["Pred_Efficacy"] - out["Pred_Toxicity"]
    out["Category"] = out.apply(
        lambda r: drug_category(int(r["Pred_Efficacy"]), int(r["Pred_Toxicity"])), axis=1
    )
    out["Pred_Efficacy_Label"] = out["Pred_Efficacy"].apply(
        lambda i: encoder.classes_[i] if i < len(encoder.classes_) else str(i)
    )

    eff_prob = model.estimators_[0].predict_proba(sample_df)
    tox_prob = model.estimators_[1].predict_proba(sample_df)
    out["Efficacy_Confidence"] = np.max(eff_prob, axis=1)
    out["Toxicity_Risk_Prob"] = tox_prob[:, 1] if tox_prob.shape[1] > 1 else tox_prob[:, 0]
    return out


def make_lime_explanation(
    model: MultiOutputClassifier,
    x_train: pd.DataFrame,
    instance: pd.Series,
    target_idx: int,
    target_name: str,
):
    estimator = model.estimators_[target_idx]
    class_names = [f"{target_name}=0", f"{target_name}=1"] if target_name != "Efficacy" else None

    explainer = LimeTabularExplainer(
        training_data=x_train.values,
        feature_names=FEATURES,
        class_names=class_names,
        mode="classification",
    )

    # LIME provides numpy arrays to predict_fn. Convert back to a DataFrame so
    # estimators trained with named columns do not emit feature-name warnings.
    def predict_fn(arr: np.ndarray):
        arr_df = pd.DataFrame(arr, columns=FEATURES)
        return estimator.predict_proba(arr_df)

    return explainer.explain_instance(
        data_row=instance.values,
        predict_fn=predict_fn,
        num_features=len(FEATURES),
    )


def render_local_prediction_explainability(
    model: MultiOutputClassifier,
    x_train: pd.DataFrame,
    sample_df: pd.DataFrame,
    reference_df: pd.DataFrame,
    encoder: LabelEncoder,
    heading: str,
) -> None:
    st.markdown(f"### {heading}")
    st.caption("Model interpretation for the selected molecule, including descriptor context and local decision drivers.")

    with st.expander("Interpretation Notes", expanded=False):
        st.write(
            "Positive contributions increase the model score for the displayed outcome, while negative contributions reduce it. "
            "LIME is a local approximation for a single molecule; SHAP provides contribution-based explanations that are consistent across the model."
        )

    sample_row = sample_df.iloc[0]
    baseline_table = feature_baseline_context(sample_df, reference_df)
    st.markdown("**Descriptor Context**")
    st.dataframe(baseline_table, width="stretch", hide_index=True)

    local_details = get_prediction_details(model, sample_df, encoder)
    summary_col1, summary_col2, summary_col3 = st.columns(3)
    with summary_col1:
        render_kpi_card("Predicted Efficacy", f"{local_details['efficacy_label']} ({local_details['efficacy_confidence']:.1%})")
    with summary_col2:
        render_kpi_card("Toxicity Risk", f"{local_details['toxicity_risk_prob']:.1%}")
    with summary_col3:
        render_kpi_card("Overall Category", local_details["category"])

    e_col, t_col = st.columns(2)

    with e_col:
        st.markdown("**Efficacy Explanation**")
        exp_eff = make_lime_explanation(
            model=model,
            x_train=x_train,
            instance=sample_row,
            target_idx=0,
            target_name="Efficacy",
        )
        st.write(summarize_lime_explanation(exp_eff, f"efficacy class {local_details['efficacy_label']}"))
        st.dataframe(build_explanation_table(exp_eff), width="stretch", hide_index=True)
        fig_eff = exp_eff.as_pyplot_figure()
        fig_eff.set_size_inches(6.2, 3.8)
        render_centered_figure(fig_eff, center_ratio=0.96)

    with t_col:
        st.markdown("**Toxicity Explanation**")
        exp_tox = make_lime_explanation(
            model=model,
            x_train=x_train,
            instance=sample_row,
            target_idx=1,
            target_name=TOXICITY_TARGET,
        )
        tox_label = "toxic" if local_details["toxicity_pred"] == 1 else "non-toxic"
        st.write(summarize_lime_explanation(exp_tox, tox_label))
        st.dataframe(build_explanation_table(exp_tox), width="stretch", hide_index=True)
        fig_tox = exp_tox.as_pyplot_figure()
        fig_tox.set_size_inches(6.2, 3.8)
        render_centered_figure(fig_tox, center_ratio=0.96)


def confusion_plot(y_true: pd.Series, y_pred: np.ndarray, title: str):
    labels = sorted(pd.Series(y_true).unique().tolist())
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(4, 3))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="black", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    return fig


def inject_styles() -> None:
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700&display=swap');

            :root {
                --bg-1: #f4f7fb;
                --bg-2: #e8eff9;
                --ink: #17324d;
                --muted: #5c6f84;
                --accent: #0f766e;
                --accent-2: #e76f51;
                --card: rgba(255, 255, 255, 0.82);
                --border: rgba(23, 50, 77, 0.12);
            }

            .stApp {
                background:
                    radial-gradient(circle at 10% 10%, rgba(15, 118, 110, 0.10), transparent 35%),
                    radial-gradient(circle at 90% 20%, rgba(231, 111, 81, 0.10), transparent 40%),
                    linear-gradient(180deg, var(--bg-1), var(--bg-2));
                color: var(--ink);
                font-family: 'Poppins', sans-serif;
            }

            h1, h2, h3, .stMarkdown, .stCaption, .stMetricLabel, .stMetricValue {
                font-family: 'Poppins', sans-serif !important;
            }

            .hero-wrap {
                background: linear-gradient(120deg, #0f766e 0%, #14532d 100%);
                border-radius: 16px;
                padding: 1rem 1.2rem;
                border: 1px solid rgba(255, 255, 255, 0.2);
                color: #f8fafc;
                margin-bottom: 0.8rem;
                box-shadow: 0 10px 20px rgba(15, 118, 110, 0.18);
            }

            .hero-title {
                font-size: 1.55rem;
                font-weight: 700;
                margin-bottom: 0.2rem;
                letter-spacing: 0.2px;
            }

            .hero-sub {
                font-size: 0.95rem;
                color: rgba(248, 250, 252, 0.94);
            }

            .kpi-card {
                background: var(--card);
                border: 1px solid var(--border);
                border-radius: 14px;
                padding: 0.75rem 0.9rem;
                backdrop-filter: blur(4px);
                min-height: 96px;
            }

            .kpi-label {
                color: var(--muted);
                font-size: 0.82rem;
                font-weight: 600;
                margin-bottom: 0.2rem;
            }

            .kpi-value {
                color: var(--ink);
                font-size: 1.42rem;
                font-weight: 700;
                line-height: 1.2;
            }

            .section-pill {
                display: inline-block;
                background: rgba(15, 118, 110, 0.14);
                border: 1px solid rgba(15, 118, 110, 0.25);
                color: #115e59;
                border-radius: 999px;
                padding: 0.15rem 0.65rem;
                font-size: 0.78rem;
                font-weight: 600;
                margin-bottom: 0.4rem;
            }

            [data-testid="stSidebar"] {
                background: linear-gradient(180deg, #16324a 0%, #132c41 100%);
            }

            [data-testid="stSidebar"] * {
                color: #e8edf4 !important;
            }

            div[data-testid="stAlert"] {
                border-radius: 12px;
                border: 1px solid rgba(23, 50, 77, 0.10);
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str) -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(message: str) -> None:
    st.info(message)


def render_centered_figure(fig, center_ratio: float = 0.84) -> None:
    side_ratio = max((1.0 - center_ratio) / 2.0, 0.0)
    left, center, right = st.columns([side_ratio, center_ratio, side_ratio])
    with center:
        try:
            fig.tight_layout()
        except Exception:
            pass
        st.pyplot(fig, width="stretch")


def run_app() -> None:
    st.set_page_config(page_title="Advanced XAI Drug Dashboard", page_icon="🧪", layout="wide")
    inject_styles()
    st.markdown(
        """
        <div class="hero-wrap">
            <div class="hero-title">Drug Discovery Intelligence Console</div>
            <div class="hero-sub">Project-specific efficacy and toxicity analytics with explainable AI for molecular ranking.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    data, encoder = load_data()

    build_stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    st.sidebar.markdown("### Control Panel")
    st.sidebar.caption(f"Session loaded: {build_stamp}")
    st.sidebar.caption(f"App version: {APP_VERSION}")
    st.sidebar.caption(f"Source file: {Path(__file__).name}")

    st.sidebar.header("Model Configuration")
    test_size = st.sidebar.slider("Test split ratio", min_value=0.1, max_value=0.4, value=0.2, step=0.05)
    random_state = st.sidebar.number_input("Random state", min_value=0, max_value=9999, value=42, step=1)
    n_estimators = st.sidebar.slider("Random forest estimators", min_value=100, max_value=1000, value=300, step=50)
    max_depth = st.sidebar.slider("Max depth (0 = None)", min_value=0, max_value=30, value=0, step=1)

    bundle = train_models(data, test_size, int(random_state), int(n_estimators), int(max_depth))
    ref_metrics = ml_pipeline_reference_metrics()

    model_choice = st.sidebar.selectbox("Model for prediction/explanations", ["Random Forest", "Decision Tree"], index=0)
    active_model = get_model(bundle, model_choice)

    tabs = st.tabs(
        [
            "Overview",
            "Data Explorer",
            "Validation",
            "Single Prediction",
            "Explainability",
            "Batch Scoring",
            "Candidate Finder",
        ]
    )

    with tabs[0]:
        st.markdown('<div class="section-pill">Project Overview</div>', unsafe_allow_html=True)
        toxicity_rate = float(data[TOXICITY_TARGET].mean()) if len(data) else 0.0
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            render_kpi_card("Merged Samples", f"{len(data):,}")
        with c2:
            render_kpi_card("Feature Count", str(len(FEATURES)))
        with c3:
            render_kpi_card("Observed Toxicity Rate", f"{toxicity_rate:.1%}")
        with c4:
            render_kpi_card("Reference Accuracy", f"{ref_metrics['acc_mean']:.3f}")
        with c5:
            render_kpi_card("Reference F1 Score", f"{ref_metrics['f1_mean']:.3f}")
        st.info("Reference metrics on this dashboard are aligned with the current `ml.py` evaluation pipeline.")
        st.caption(
            "Dataset scope: ChEMBL protein efficacy labels integrated with Tox21 toxicity endpoints NR-AR, NR-ER, and SR-MMP."
        )
        st.write(f"Available efficacy classes: `{list(encoder.classes_)}`")
        st.dataframe(data[["SMILES", "Protein"] + FEATURES + TARGETS].head(20), width="stretch")

    with tabs[1]:
        st.markdown('<div class="section-pill">Data Explorer</div>', unsafe_allow_html=True)
        protein_options = ["All"] + sorted(data["Protein"].dropna().astype(str).unique().tolist())
        f1, f2 = st.columns([2, 1])
        selected_protein = f1.selectbox("Filter by Protein", protein_options)
        toxicity_only = f2.checkbox("Show only toxic rows")

        filtered = data.copy()
        if selected_protein != "All":
            filtered = filtered[filtered["Protein"] == selected_protein]
        if toxicity_only:
            filtered = filtered[filtered[TOXICITY_TARGET] == 1]

        st.caption(f"Records in current view: {len(filtered)}")

        left, right = st.columns([1, 1])
        with left:
            st.subheader("Descriptor Summary")
            if filtered.empty:
                render_empty_state("No rows match the current filters.")
            else:
                st.dataframe(filtered[FEATURES].describe().T, width="stretch")
            st.subheader("Protein Distribution")
            if filtered.empty:
                render_empty_state("Protein distribution will appear once the filter returns rows.")
            else:
                protein_counts = filtered["Protein"].value_counts().sort_values(ascending=False)
                fig, ax = plt.subplots(figsize=(6, 3))
                ax.bar(protein_counts.index.astype(str), protein_counts.values, color="#1f77b4")
                ax.set_ylabel("Count")
                ax.tick_params(axis="x", rotation=30)
                st.pyplot(fig)
        with right:
            st.subheader("Feature Histogram")
            selected_feature = st.selectbox("Select descriptor", FEATURES, key="hist_feature")
            bins = st.slider("Bins", min_value=5, max_value=40, value=20, key="hist_bins")
            if filtered.empty:
                render_empty_state("Histogram is unavailable because the filtered dataset is empty.")
            else:
                fig, ax = plt.subplots(figsize=(6, 3))
                ax.hist(filtered[selected_feature], bins=bins, color="#ff7f0e", alpha=0.85)
                ax.set_xlabel(selected_feature)
                ax.set_ylabel("Frequency")
                st.pyplot(fig)
            st.subheader("Correlation Heatmap")
            if filtered.empty:
                render_empty_state("Correlation heatmap is unavailable because the filtered dataset is empty.")
            else:
                corr = filtered[FEATURES + TARGETS].corr(numeric_only=True)
                fig2, ax2 = plt.subplots(figsize=(7, 5))
                im = ax2.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
                ax2.set_xticks(range(len(corr.columns)))
                ax2.set_yticks(range(len(corr.index)))
                ax2.set_xticklabels(corr.columns, rotation=45, ha="right")
                ax2.set_yticklabels(corr.index)
                fig2.colorbar(im, ax=ax2, fraction=0.046)
                fig2.tight_layout()
                st.pyplot(fig2)

        st.subheader("Project Scatter: Molecular Weight vs LogP")
        scatter_left, scatter_center, scatter_right = st.columns([0.08, 0.84, 0.08])
        with scatter_center:
            if filtered.empty:
                render_empty_state("Scatter plot is unavailable because the filtered dataset is empty.")
            else:
                fig_scatter, ax_scatter = plt.subplots(figsize=(8.2, 4.6))
                colors = filtered[TOXICITY_TARGET].map({0: "#2ca02c", 1: "#d62728"})
                ax_scatter.scatter(
                    filtered["Molecular Weight"],
                    filtered["LogP"],
                    c=colors,
                    alpha=0.72,
                    s=58,
                    edgecolors="white",
                    linewidths=0.5,
                )
                ax_scatter.set_xlabel("Molecular Weight")
                ax_scatter.set_ylabel("LogP")
                ax_scatter.set_title("Toxicity segmentation by descriptor space")
                ax_scatter.grid(alpha=0.16, linestyle="--")
                fig_scatter.tight_layout()
                st.pyplot(fig_scatter, width="stretch")

    with tabs[2]:
        st.markdown('<div class="section-pill">Validation</div>', unsafe_allow_html=True)
        st.subheader("Reference Pipeline Validation")
        v1, v2, v3 = st.columns(3)
        with v1:
            render_kpi_card("Few-shot Accuracy", f"{ref_metrics['acc_mean']:.3f}")
        with v2:
            render_kpi_card("Few-shot F1", f"{ref_metrics['f1_mean']:.3f}")
        with v3:
            render_kpi_card("Validation Samples", f"{ref_metrics['samples']:,}")

        st.caption("Validation metrics shown here are derived from the current `ml.py` pipeline configuration.")

        st.subheader("Toxicity Class Balance")
        tox_counts = data[TOXICITY_TARGET].value_counts().sort_index()
        fig_tox, ax_tox = plt.subplots(figsize=(6.5, 3.2))
        ax_tox.bar(["Non-toxic (0)", "Toxic (1)"], [tox_counts.get(0, 0), tox_counts.get(1, 0)], color=["#2ca02c", "#d62728"])
        ax_tox.set_ylabel("Count")
        ax_tox.set_title("Merged dataset toxicity distribution")
        st.pyplot(fig_tox)

        st.subheader("Descriptor Drift Check")
        feature_for_check = st.selectbox("Descriptor", FEATURES, key="drift_feature")
        fig_drift, ax_drift = plt.subplots(figsize=(7, 3.5))
        ax_drift.boxplot(
            [
                data.loc[data[TOXICITY_TARGET] == 0, feature_for_check],
                data.loc[data[TOXICITY_TARGET] == 1, feature_for_check],
            ],
            labels=["Non-toxic", "Toxic"],
            patch_artist=True,
        )
        ax_drift.set_title(f"{feature_for_check} by toxicity class")
        ax_drift.set_ylabel(feature_for_check)
        st.pyplot(fig_drift)

    with tabs[3]:
        st.markdown('<div class="section-pill">Single Prediction</div>', unsafe_allow_html=True)
        st.subheader("Single Molecule Assessment")
        source_mode = st.radio("Input source", ["Manual", "Pick from project dataset"], horizontal=True)

        defaults = {
            "Molecular Weight": 300.0,
            "LogP": 3.0,
            "HBA": 4.0,
            "HBD": 1.0,
            "TPSA": 50.0,
        }
        if source_mode == "Pick from project dataset":
            sampled = data[["SMILES", "Protein"] + FEATURES].head(1000).copy()
            sampled["row_label"] = sampled.apply(
                lambda r: f"SMILES={str(r['SMILES'])[:24]}... | Protein={r['Protein']}", axis=1
            )
            selected_row = st.selectbox("Select dataset molecule", sampled.index.tolist(), format_func=lambda i: sampled.loc[i, "row_label"])
            for feat in FEATURES:
                defaults[feat] = float(sampled.loc[selected_row, feat])

        with st.form("single_prediction_form"):
            i1, i2, i3, i4, i5 = st.columns(5)
            molwt = i1.number_input("Molecular Weight", value=float(defaults["Molecular Weight"]), min_value=0.0)
            logp = i2.number_input("LogP", value=float(defaults["LogP"]))
            hba = i3.number_input("HBA", value=float(defaults["HBA"]), min_value=0.0)
            hbd = i4.number_input("HBD", value=float(defaults["HBD"]), min_value=0.0)
            tpsa = i5.number_input("TPSA", value=float(defaults["TPSA"]), min_value=0.0)
            submitted = st.form_submit_button("Run Prediction", type="primary")

        if submitted:
            st.session_state["single_prediction_sample"] = {
                "Molecular Weight": float(molwt),
                "LogP": float(logp),
                "HBA": float(hba),
                "HBD": float(hbd),
                "TPSA": float(tpsa),
            }

        sample_state = st.session_state.get("single_prediction_sample")
        if sample_state is not None:
            sample = pd.DataFrame([[sample_state[feat] for feat in FEATURES]], columns=FEATURES)
            details = get_prediction_details(active_model, sample, encoder)

            st.write(
                {
                    "Model": model_choice,
                    "Predicted Efficacy Class ID": details["efficacy_id"],
                    "Predicted Efficacy Label": details["efficacy_label"],
                    "Predicted Toxicity": details["toxicity_pred"],
                    "Drug Score": details["drug_score"],
                    "Category": details["category"],
                }
            )

            st.markdown("**Prediction Probabilities**")
            st.write(
                {
                    "Efficacy": details["probs"]["Efficacy"].round(4).tolist(),
                    "Toxicity": details["probs"][TOXICITY_TARGET].round(4).tolist(),
                }
            )

            st.markdown("**Scenario Analysis**")
            sim_feature = st.selectbox("Descriptor under review", FEATURES, key="what_if_feature")
            sim_points = st.slider("Simulation points", min_value=10, max_value=60, value=25, key="what_if_points")
            base_values = sample.iloc[0].copy()
            f_min = float(data[sim_feature].quantile(0.05))
            f_max = float(data[sim_feature].quantile(0.95))
            grid = np.linspace(f_min, f_max, sim_points)

            scores = []
            tox_scores = []
            for value in grid:
                tmp = base_values.copy()
                tmp[sim_feature] = value
                tmp_df = pd.DataFrame([tmp.values], columns=FEATURES)
                pred = active_model.predict(tmp_df)[0]
                efficacy = int(pred[0])
                tox_score = int(pred[1])
                scores.append(efficacy - tox_score)
                tox_scores.append(tox_score)

            fig_sim, ax_sim = plt.subplots(figsize=(7, 3))
            ax_sim.plot(grid, scores, label="Drug Score")
            ax_sim.plot(grid, tox_scores, label="Toxicity", linestyle="--")
            ax_sim.set_xlabel(sim_feature)
            ax_sim.set_ylabel("Score")
            ax_sim.legend()
            st.pyplot(fig_sim)

            render_local_prediction_explainability(
                model=active_model,
                x_train=bundle["x_train"],
                sample_df=sample,
                reference_df=data,
                encoder=encoder,
                heading="Explainability for This Prediction",
            )
        else:
            st.caption("Submit descriptor values to generate a persistent assessment and scenario analysis.")

    with tabs[4]:
        st.markdown('<div class="section-pill">Explainability</div>', unsafe_allow_html=True)
        st.subheader("Model Explainability")
        st.caption("Global feature influence is presented first, followed by local interpretation for a selected test molecule.")

        with st.expander("Interpretation Framework", expanded=True):
            st.write(
                "The global section summarizes which descriptors influence model behavior across the test set. "
                "The local section explains how those same descriptors affected the prediction for one specific molecule."
            )

        shap_model_choice = st.selectbox("Model for explainability", ["Random Forest", "Decision Tree"], key="xai_model")
        xai_model = get_model(bundle, shap_model_choice)

        shap_target = st.selectbox("SHAP target", TARGETS, key="shap_target")
        shap_target_idx = TARGETS.index(shap_target)

        st.markdown("**Global Feature Influence**")
        explainer = shap.TreeExplainer(xai_model.estimators_[shap_target_idx])
        shap_values = explainer.shap_values(bundle["x_test"])
        norm_shap = normalized_shap_importance(shap_values, len(FEATURES))
        st.info(summarize_global_shap(norm_shap))

        shap_ranked = pd.DataFrame(
            {
                "Feature": FEATURES,
                "Global Importance": np.round(norm_shap, 4),
                "Share": [f"{value:.1%}" for value in norm_shap],
            }
        ).sort_values("Global Importance", ascending=False)
        st.dataframe(shap_ranked, width="stretch", hide_index=True)

        fig_shap = plt.figure()
        try:
            shap.summary_plot(shap_values, bundle["x_test"], feature_names=FEATURES, show=False)
        except Exception:
            shap.summary_plot(np.asarray(shap_values), bundle["x_test"], feature_names=FEATURES, show=False)
        fig_shap.set_size_inches(8.6, 4.8)
        render_centered_figure(fig_shap, center_ratio=0.9)
        plt.close(fig_shap)

        fig_bar, ax_bar = plt.subplots(figsize=(7.2, 3.4))
        ax_bar.bar(FEATURES, norm_shap, color="#2ca02c")
        ax_bar.set_ylabel("Normalized |SHAP|")
        ax_bar.tick_params(axis="x", rotation=30)
        render_centered_figure(fig_bar, center_ratio=0.8)

        st.markdown("**Selected Molecule Review**")
        instance_idx = st.slider("Test sample index", min_value=0, max_value=len(bundle["x_test"]) - 1, value=0)
        test_sample = bundle["x_test"].iloc[[instance_idx]].copy()
        local_details = get_prediction_details(xai_model, test_sample, encoder)

        sample_info_col1, sample_info_col2, sample_info_col3, sample_info_col4 = st.columns(4)
        with sample_info_col1:
            render_kpi_card("Test Row", str(int(instance_idx)))
        with sample_info_col2:
            render_kpi_card("Predicted Efficacy", f"{local_details['efficacy_label']} ({local_details['efficacy_confidence']:.1%})")
        with sample_info_col3:
            render_kpi_card("Toxicity Risk", f"{local_details['toxicity_risk_prob']:.1%}")
        with sample_info_col4:
            render_kpi_card("Overall Category", local_details["category"])

        st.markdown("**Decision Brief**")
        local_target = st.selectbox("Local explanation target", TARGETS, key="local_target")
        st.info(explainability_brief(local_details, local_target))

        st.markdown("**Descriptor Context**")
        st.dataframe(feature_baseline_context(test_sample, data), width="stretch", hide_index=True)

        local_target_idx = TARGETS.index(local_target)
        local_explainer = shap.TreeExplainer(xai_model.estimators_[local_target_idx])
        local_target_shap_values = local_explainer.shap_values(bundle["x_test"])
        local_class_idx = local_details["efficacy_id"] if local_target == "Efficacy" else local_details["toxicity_pred"]
        local_shap_table = build_local_shap_table(
            shap_values=local_target_shap_values,
            instance_idx=int(instance_idx),
            n_features=len(FEATURES),
            feature_names=FEATURES,
            class_idx=local_class_idx,
        )

        st.markdown("**Local SHAP Contribution Analysis**")
        st.info(summarize_local_shap(local_shap_table, local_target))
        st.dataframe(local_shap_table, width="stretch", hide_index=True)

        fig_local, ax_local = plt.subplots(figsize=(7.6, 3.8))
        bar_colors = ["#0f766e" if val >= 0 else "#e76f51" for val in local_shap_table["Contribution"]]
        ax_local.bar(local_shap_table["Feature"], local_shap_table["Contribution"], color=bar_colors)
        ax_local.axhline(0, color="#17324d", linewidth=1)
        ax_local.set_ylabel("SHAP contribution")
        ax_local.set_title(f"Descriptor contribution to {local_target} for the selected molecule")
        ax_local.tick_params(axis="x", rotation=30)
        render_centered_figure(fig_local, center_ratio=0.84)

        st.markdown("**Local LIME Approximation**")
        lime_exp = make_lime_explanation(
            xai_model,
            bundle["x_train"],
            test_sample.iloc[0],
            local_target_idx,
            local_target,
        )
        predicted_label = local_details["efficacy_label"] if local_target == "Efficacy" else ("toxic" if local_details["toxicity_pred"] == 1 else "non-toxic")
        st.write(summarize_lime_explanation(lime_exp, predicted_label))
        st.dataframe(build_explanation_table(lime_exp), width="stretch", hide_index=True)
        fig_lime = lime_exp.as_pyplot_figure()
        fig_lime.set_size_inches(7.2, 4.0)
        render_centered_figure(fig_lime, center_ratio=0.84)

    with tabs[5]:
        st.markdown('<div class="section-pill">Batch Scoring</div>', unsafe_allow_html=True)
        st.subheader("Batch Drug Scoring")
        st.caption("Upload CSV containing columns: Molecular Weight, LogP, HBA, HBD, TPSA.")
        uploaded = st.file_uploader("Upload batch CSV", type=["csv"])
        if uploaded is not None:
            batch_df = pd.read_csv(uploaded)
            missing = [c for c in FEATURES if c not in batch_df.columns]
            if missing:
                st.error(f"Missing required columns: {missing}")
            else:
                out = score_candidates_df(active_model, batch_df, encoder)

                summary = out["Category"].value_counts().rename_axis("Category").reset_index(name="Count")
                st.dataframe(summary, width="stretch")

                st.dataframe(out.head(100), width="stretch")
                csv_out = out.to_csv(index=False).encode("utf-8")
                st.download_button("Download Predictions CSV", data=csv_out, file_name="drug_batch_predictions.csv")

                st.markdown("### Explainability for a Batch Prediction")
                st.caption("Select one row from the uploaded batch to view local LIME explanations.")
                max_idx = len(batch_df) - 1
                if max_idx >= 0:
                    explain_idx = st.number_input(
                        "Batch row index",
                        min_value=0,
                        max_value=max_idx,
                        value=0,
                        step=1,
                    )
                    row_df = batch_df.iloc[[int(explain_idx)]][FEATURES].copy()
                    render_local_prediction_explainability(
                        model=active_model,
                        x_train=bundle["x_train"],
                        sample_df=row_df,
                        reference_df=data,
                        encoder=encoder,
                        heading=f"Explainability for Batch Row {int(explain_idx)}",
                    )

    with tabs[6]:
        st.markdown('<div class="section-pill">Candidate Finder</div>', unsafe_allow_html=True)
        st.subheader("Candidate Finder from Project Dataset")
        st.caption("Ranks merged dataset molecules by predicted drug score and toxicity risk.")
        ranked = score_candidates_df(active_model, data[["SMILES", "Protein"] + FEATURES], encoder)

        col_a, col_b, col_c = st.columns(3)
        top_n = col_a.slider("Top candidates", min_value=5, max_value=100, value=20, step=5)
        max_toxicity_prob = col_b.slider("Max toxicity risk prob", min_value=0.0, max_value=1.0, value=0.35, step=0.05)
        min_eff_conf = col_c.slider("Min efficacy confidence", min_value=0.0, max_value=1.0, value=0.4, step=0.05)

        shortlisted = ranked[
            (ranked["Toxicity_Risk_Prob"] <= max_toxicity_prob)
            & (ranked["Efficacy_Confidence"] >= min_eff_conf)
        ].copy()
        shortlisted = shortlisted.sort_values(
            by=["Drug_Score", "Efficacy_Confidence", "Toxicity_Risk_Prob"],
            ascending=[False, False, True],
        )

        st.write(f"Shortlisted molecules: {len(shortlisted)}")
        display_cols = [
            "SMILES",
            "Protein",
            "Pred_Efficacy_Label",
            "Pred_Toxicity",
            "Drug_Score",
            "Efficacy_Confidence",
            "Toxicity_Risk_Prob",
            "Category",
        ]
        st.dataframe(shortlisted[display_cols].head(top_n), width="stretch")

        shortlist_csv = shortlisted[display_cols].to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Candidate Shortlist",
            data=shortlist_csv,
            file_name="candidate_shortlist.csv",
        )


if __name__ == "__main__":
    if is_streamlit_context():
        run_app()
    else:
        print("This dashboard must be run with Streamlit.")
        print("Use: streamlit run app.py")
else:
    if is_streamlit_context():
        run_app()
