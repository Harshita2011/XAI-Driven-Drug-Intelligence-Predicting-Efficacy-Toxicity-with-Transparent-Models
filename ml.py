import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score

# RDKit
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

# =========================
# CONFIG
# =========================
FEATURES = ["Molecular Weight", "LogP", "HBA", "HBD", "TPSA"]
TOXICITY_ENDPOINTS = ["NR-AR", "NR-ER", "SR-MMP"]
TOXICITY_TARGET = "Toxicity"

# =========================
# RDKit FEATURE GENERATION
# =========================
def compute_features(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return [None]*5

        return [
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            Descriptors.NumHAcceptors(mol),
            Descriptors.NumHDonors(mol),
            Descriptors.TPSA(mol)
        ]
    except:
        return [None]*5

# =========================
# LOAD DATA
# =========================
def load_data(base_dir: Path):
    chembl = pd.read_csv(base_dir / "archive" / "molecule_classification_dataset.csv")
    tox21 = pd.read_csv(base_dir / "archive (1)" / "tox21.csv")

    chembl.columns = chembl.columns.str.strip()
    tox21.columns = tox21.columns.str.strip()

    chembl = chembl.rename(columns={"smiles": "SMILES"})
    tox21 = tox21.rename(columns={"smiles": "SMILES"})

    chembl["SMILES"] = chembl["SMILES"].astype(str).str.strip()
    tox21["SMILES"] = tox21["SMILES"].astype(str).str.strip()

    return chembl, tox21

# =========================
# PREPROCESS
# =========================
def preprocess(chembl, tox21):

    # ---- ChEMBL (Efficacy) ----
    le = LabelEncoder()
    chembl["Protein"] = chembl["Protein"].astype(str).str.strip()
    chembl["Efficacy"] = le.fit_transform(chembl["Protein"])

    for col in FEATURES:
        chembl[col] = pd.to_numeric(chembl[col], errors="coerce")

    chembl = chembl.dropna(subset=FEATURES)

    # ---- Tox21 (Toxicity) ----
    # 🔥 COMPUTE FEATURES USING RDKit
    tox21[FEATURES] = tox21["SMILES"].apply(
        lambda x: pd.Series(compute_features(x))
    )

    # Toxicity labels
    for tox_col in TOXICITY_ENDPOINTS:
        tox21[tox_col] = pd.to_numeric(tox21[tox_col], errors="coerce").fillna(0)
        tox21[tox_col] = (tox21[tox_col] > 0).astype(int)

    tox21[TOXICITY_TARGET] = tox21[TOXICITY_ENDPOINTS].max(axis=1)

    tox21 = tox21.dropna(subset=FEATURES)

    return chembl, tox21, le

# =========================
# MERGED DATA
# =========================
def get_merged(chembl, tox21):
    merged = pd.merge(chembl, tox21, on="SMILES", how="inner")

    # Merge may suffix overlapping descriptor names as *_x/*_y.
    # Normalize back to canonical feature names by preferring non-null values.
    for col in FEATURES:
        if col not in merged.columns:
            left_col = f"{col}_x"
            right_col = f"{col}_y"

            if left_col in merged.columns and right_col in merged.columns:
                merged[col] = merged[left_col].combine_first(merged[right_col])
            elif left_col in merged.columns:
                merged[col] = merged[left_col]
            elif right_col in merged.columns:
                merged[col] = merged[right_col]

    merged = merged.dropna(subset=FEATURES)
    return merged

# =========================
# TRAIN BASE MODELS
# =========================
def train_base_models(chembl, tox21):

    X_eff = chembl[FEATURES]
    y_eff = chembl["Efficacy"]

    X_tox = tox21[FEATURES]
    y_tox = tox21[TOXICITY_TARGET]

    eff_model = RandomForestClassifier(n_estimators=300, random_state=42)
    tox_model = RandomForestClassifier(n_estimators=300, random_state=42)

    eff_model.fit(X_eff, y_eff)
    tox_model.fit(X_tox, y_tox)

    return eff_model, tox_model

# =========================
# FEW-SHOT META LEARNING
# =========================
def run_few_shot_cv(merged, eff_model, tox_model):

    X = merged[FEATURES]
    y_final = merged[TOXICITY_TARGET]

    rkf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)

    acc_scores = []
    f1_scores = []

    for train_idx, test_idx in rkf.split(X, y_final):

        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y_final.iloc[train_idx], y_final.iloc[test_idx]

        # Base model predictions
        eff_train = eff_model.predict_proba(X_train)
        tox_train = tox_model.predict_proba(X_train)

        eff_test = eff_model.predict_proba(X_test)
        tox_test = tox_model.predict_proba(X_test)

        # Meta features
        X_meta_train = np.hstack([eff_train, tox_train])
        X_meta_test = np.hstack([eff_test, tox_test])

        # Meta model
        meta_model = DecisionTreeClassifier(random_state=42)
        meta_model.fit(X_meta_train, y_train)

        y_pred = meta_model.predict(X_meta_test)

        acc_scores.append(accuracy_score(y_test, y_pred))
        f1_scores.append(f1_score(y_test, y_pred, average="weighted"))

    print("\n===== FEW-SHOT RESULTS =====")
    print(f"Accuracy: {np.mean(acc_scores):.3f} ± {np.std(acc_scores):.3f}")
    print(f"F1-score: {np.mean(f1_scores):.3f} ± {np.std(f1_scores):.3f}")

# =========================
# MAIN
# =========================
def main():

    base_dir = Path(__file__).resolve().parent

    chembl, tox21 = load_data(base_dir)
    chembl, tox21, le = preprocess(chembl, tox21)

    merged = get_merged(chembl, tox21)

    print("Merged dataset size:", merged.shape)

    eff_model, tox_model = train_base_models(chembl, tox21)

    run_few_shot_cv(merged, eff_model, tox_model)

# =========================
if __name__ == "__main__":
    main()