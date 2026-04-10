# End-to-End Project Explanation: Advanced XAI Drug Dashboard

Welcome to the **Explainable Artificial Intelligence for Drug Discovery and Development** project. This documentation provides a comprehensive, end-to-end breakdown of what this project does, how it is structured, the data it uses, and how to run it.

---

## 1. Project Overview

At its core, this project is a machine-learning-powered platform that analyzes molecular compounds to predict two vital drug characteristics simultaneously:
1. **Efficacy**: Which protein target (e.g., DRD2, EGFR) the molecule is most likely to act upon.
2. **Toxicity**: Whether the molecule possesses toxic traits posing safety risks.

Instead of operating as a "black-box" algorithm, the project prominently integrates **Explainable AI (XAI)**. Using two established mathematical frameworks (**SHAP** and **LIME**), the project doesn't just grade a drug candidate; it explicitly justifies *why* it assigned a particular efficacy or toxicity score based on the drug’s chemical structure. 

The primary interface for this project is a highly interactive **Streamlit Dashboard** (`app.py`), geared towards visualization, exploratory data analysis, single/batch prediction, and candidate scoring.

---

## 2. The Data Flow & Architecture

The logic operates in a clean data science pipeline:

### Step A: Data Ingestion
The system consumes two major inputs:
*   **Efficacy Data** (`archive/molecule_classification_dataset.csv`): A ChEMBL-style dataset mapping molecular string notations (`SMILES`) to functional `Proteins`.
*   **Toxicity Data** (`archive (1)/tox21.csv`): A Tox21 dataset denoting endpoint toxicity flags (`NR-AR`, `NR-ER`, `SR-MMP`) against `SMILES` strings.

### Step B: Harmonization & Target Construction
Files merge internally on identical `SMILES` entries. The `Protein` class is label-encoded to become the multiclass **Efficacy Target**. The toxicity endpoints are aggregated using a logical max operation into a single binary **Toxicity Target** (if any flag is positive, the molecule is classified as toxic).

### Step C: Descriptor Space Extraction
Instead of complex graph representations, the learning algorithms use 5 easily interpretable, standard physicochemical descriptors:
1.  **Molecular Weight** (Size context)
2.  **LogP** (Lipophilicity/fat solubility)
3.  **HBA** (Hydrogen Bond Acceptors)
4.  **HBD** (Hydrogen Bond Donors)
5.  **TPSA** (Topological Polar Surface Area)

### Step D: Predictive Modeling
Using `scikit-learn`'s `MultiOutputClassifier`, the platform uses combinations of **Random Forests** and **Decision Trees** to map the incoming 5 physical descriptors onto both Efficacy and Toxicity targets.

---

## 3. Core Project Files

### 🖥️ `app.py` (The Interactive Dashboard)
This is the "frontend" and operational heart of the project. It uses Streamlit to host the **Drug Discovery Intelligence Console**, allowing users to dynamically filter data, configure test-size/tree-depth model settings, and explore 7 interactive tabs:
*   **Overview / Data Explorer**: Interactive tables and distribution charts.
*   **Validation**: Real-time cross-validation benchmarking to measure predictive accuracy.
*   **Single Prediction**: Enter manual chemical descriptors and watch the model predict efficacy/toxicity. LIME is used here to explain the local prediction.
*   **Explainability**: Generates SHAP global importance summary charts and tree explainers.
*   **Batch Scoring & Candidate Finder**: Score large CSV batches and rank/filter portfolio molecules into human-readable buckets (e.g. *"Best candidate (high efficacy, low toxicity)"* vs *"Poor Candidate"*).

### 🧪 `ml.py` (Pipeline Engine & Feature Extraction)
This file is an experimental reference pipeline. Unlike `app.py` which dynamically adjusts to UI inputs, `ml.py`:
*   Leverages **RDKit** to computationally draw and generate physicochemical properties dynamically from bare `SMILES`.
*   Uses a **Few-Shot Meta Learning** setup, where probabilities derived from base RF models act as inputs to a tertiary Decision Tree meta-model.
*   Utilizes a Repeated Stratified K-Fold setup to validate reliability, producing reference values displayed in `app.py`.


---

## 4. The Explainability (XAI) Engine

A model that says a drug is toxic isn't helpful to a chemist unless it explains *why*. This project accomplishes interpretation through two lenses:

1.  **SHAP (Global Features)**: Looks at the entire dataset at once and generates average baseline importance. It might reveal: *"Generally, across all molecules, extreme LogP values act as the strongest driver behind toxicity failure."*
2.  **LIME (Local/Instance Explanations)**: Focuses on a *single* prediction. It perturbs data around the molecule and states: *"Specifically for Candidate X, the model voted it as safe predominantly because its Molecular Weight was below a 400 threshold, countering its slightly higher TPSA."*

---

## 5. Strengths & Known Limitations

**Strengths:**
*   Simultaneous assessment of efficacy AND toxicity creates an actual net "Drug Score."
*   Beautiful, functional UI masking complex ML models, lowering the barrier to entry for scientists.
*   Transparent mapping linking explicit chemical traits to outcome triggers.

**Limitations:**
*   The raw merged data intersection between ChEMBL and Tox21 yields relatively few samples (`~76` working rows), constraining real-world deployment accuracy. 
*   Heavy prevalence of non-toxic samples and a dominant target protein (DRD2) cause class imbalance, demanding cautious reading of raw test-split accuracy scores.

---

## 6. Installation & Execution Guide

### Requirements Setup
Ensure you have a modern Python 3 interface and the necessary libraries:
```bash
pip install streamlit pandas numpy matplotlib scikit-learn shap lime rdkit
```

### Running the System
To launch the primary interactive dashboard:
```bash
streamlit run app.py
```
To run the automated machine learning validation experiment pipeline headlessly:
```bash
python ml.py
```

