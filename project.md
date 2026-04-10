# Project Analysis

## Scope

This analysis covers the active project files and data flow centered around `app.py` and `ml.py`.
`dd.py` was intentionally excluded as requested.

## What This Project Does

This project is an explainable AI workflow for early-stage drug candidate analysis.
It combines:

- efficacy labels from a ChEMBL-style molecule dataset
- toxicity endpoints from a Tox21 dataset
- classical machine learning models for prediction
- explainability methods through SHAP and LIME
- a Streamlit dashboard for exploration, validation, prediction, and candidate ranking

At a high level, the project tries to answer:

1. Which protein class a molecule is associated with (`Efficacy`)?
2. Whether the molecule is toxic (`Toxicity`)?
3. Which molecules look like stronger drug candidates when efficacy and toxicity are considered together?

## Main Files

### `app.py`

`app.py` is the main application entry point and the most important file in the project.
It builds a Streamlit dashboard called "Drug Discovery Intelligence Console".

Core responsibilities:

- loads and merges the project datasets
- encodes the `Protein` column into an `Efficacy` label
- builds a binary `Toxicity` target from selected Tox21 endpoints
- trains two dashboard models:
  - `RandomForestClassifier` wrapped in `MultiOutputClassifier`
  - `DecisionTreeClassifier` wrapped in `MultiOutputClassifier`
- exposes interactive tabs for:
  - overview
  - data exploration
  - validation
  - single prediction
  - explainability
  - batch scoring
  - candidate finding
- generates SHAP global importance and LIME local explanations
- scores molecules with a custom "drug score" and category labels

Important design detail:
`app.py` also imports and evaluates the pipeline in `ml.py` so the dashboard can display reference validation metrics from the separate script.

### `ml.py`

`ml.py` is the model pipeline and evaluation script.
It is more like the backend experiment script than the interactive product layer.

Core responsibilities:

- loads the ChEMBL and Tox21 datasets
- computes molecular descriptors for Tox21 SMILES using RDKit
- preprocesses efficacy and toxicity labels
- merges datasets on `SMILES`
- trains two base random forest models:
  - efficacy model
  - toxicity model
- performs repeated stratified cross-validation
- builds a meta-learning stage using a `DecisionTreeClassifier`
- prints few-shot validation metrics

This file is important because `app.py` uses it as the reference evaluation pipeline.

## Data Files Used by the Project

### `archive/molecule_classification_dataset.csv`

This is the efficacy-side dataset.
Observed fields include:

- `SMILES`
- `Molecular Weight`
- `LogP`
- `HBA`
- `HBD`
- `TPSA`
- `Protein`

`Protein` is later label-encoded into the target called `Efficacy`.

### `archive (1)/tox21.csv`

This is the toxicity-side dataset.
Observed fields include:

- `smiles`
- `NR-AR`
- `NR-ER`
- `SR-MMP`
- several additional Tox21 assay columns

The project reduces toxicity into a binary target by taking the maximum of:

- `NR-AR`
- `NR-ER`
- `SR-MMP`

If any of these are positive, the row is treated as toxic.

### `combined_dataset.csv`

This appears to be a pre-combined reference dataset, but the active code path in `app.py` and `ml.py` does not rely on it as the primary source.
The live pipeline rebuilds the merged dataset from the two archive CSV files.

## End-to-End Data Flow

### In `app.py`

1. Load `archive/molecule_classification_dataset.csv`
2. Load `archive (1)/tox21.csv`
3. Normalize column names and `SMILES`
4. Merge both datasets on `SMILES`
5. Recover feature columns after merge if they were suffixed with `_x` and `_y`
6. Create `Efficacy` by label-encoding `Protein`
7. Create binary `Toxicity` from `NR-AR`, `NR-ER`, and `SR-MMP`
8. Train multi-output models using the five molecular descriptors
9. Use the trained models for interactive prediction, scoring, and explainability

### In `ml.py`

1. Load the same two datasets
2. Encode efficacy labels from `Protein`
3. Compute descriptor features for Tox21 rows from SMILES using RDKit
4. Build the same toxicity target
5. Merge on `SMILES`
6. Train separate base models for efficacy and toxicity
7. Use base model probabilities as meta-features
8. Train a decision tree meta-model inside repeated stratified CV
9. Report cross-validated accuracy and weighted F1

## Features and Targets

The core descriptor features used across the project are:

- `Molecular Weight`
- `LogP`
- `HBA`
- `HBD`
- `TPSA`

Targets:

- `Efficacy`: multiclass label derived from `Protein`
- `Toxicity`: binary label derived from selected toxicity endpoints

## Observed Runtime Dataset State

From the current project data processed by `app.py`:

- merged samples: `76`
- efficacy classes: `['DRD2', 'EGFR', 'HDAC1']`
- toxicity distribution: `59` non-toxic, `17` toxic
- protein distribution: strongly dominated by `DRD2`

This means the project currently works on a very small and imbalanced merged dataset.
That is the biggest modeling limitation in the repository.

## Current Model Behavior

### Dashboard models in `app.py`

Using the current default training setup:

- Random Forest average accuracy across the two targets: `0.75`
- Decision Tree average accuracy across the two targets: `0.78125`

Per-target snapshot:

- Random Forest:
  - `Efficacy`: `0.9375`
  - `Toxicity`: `0.5625`
- Decision Tree:
  - `Efficacy`: `0.9375`
  - `Toxicity`: `0.625`

This suggests efficacy prediction is much easier than toxicity prediction in the current merged set.

### Reference metrics from `ml.py`

The repeated cross-validation pipeline currently reports approximately:

- mean accuracy: `0.9738`
- accuracy std: `0.0321`
- mean weighted F1: `0.9737`
- F1 std: `0.0323`

Important caution:
these scores are much stronger than the simple dashboard split metrics, so they should be interpreted carefully.
Because the dataset is small and highly imbalanced, excellent cross-validation results may overstate real-world generalization.

## Streamlit App Structure

The dashboard in `app.py` contains seven tabs:

### 1. Overview

- summary KPIs
- merged sample preview
- reference metrics from `ml.py`

### 2. Data Explorer

- protein filtering
- toxicity-only filtering
- descriptor summary table
- protein distribution chart
- histogram for selected descriptor
- correlation heatmap
- scatter plot of molecular weight vs logP

### 3. Validation

- reference few-shot metrics from `ml.py`
- toxicity class balance plot
- descriptor drift box plot

### 4. Single Prediction

- manual descriptor entry
- selection from project dataset
- efficacy and toxicity prediction
- probability display
- what-if simulation
- local explainability for the selected sample

### 5. Explainability

- SHAP summary plot for global importance
- normalized SHAP bar chart
- LIME explanation for a chosen test sample

### 6. Batch Scoring

- CSV upload for bulk prediction
- category summary
- prediction export
- row-level explainability for an uploaded sample

### 7. Candidate Finder

- ranks merged project molecules
- filters by toxicity risk and efficacy confidence
- exports shortlist CSV

## Explainability Layer

The project uses:

- `SHAP` for global feature importance
- `LIME` for local prediction explanation

This is one of the stronger parts of the project because it moves beyond pure prediction and gives interpretable outputs.
For an academic or demo setting, this is a meaningful advantage.

## Dependencies Inferred from the Code

The project code requires these Python libraries:

- `streamlit`
- `pandas`
- `numpy`
- `matplotlib`
- `scikit-learn`
- `shap`
- `lime`
- `rdkit`

There is no visible dependency manifest in the current folder root, so environment setup is implicit rather than documented.

## Strengths

- clear applied ML use case around drug discovery
- combines efficacy and toxicity rather than modeling only one objective
- includes both experimental pipeline code and a usable dashboard
- uses explainability methods that are relevant to the domain
- supports single prediction, batch scoring, and candidate ranking
- handles merged-column cleanup after joins, which prevents common feature-loss issues

## Weaknesses and Risks

### 1. Very small merged dataset

The active merged dataset only contains 76 rows.
That is far too small for reliable real-world drug discovery conclusions.

### 2. Heavy class imbalance

`Protein` is dominated by `DRD2`, and toxicity is also imbalanced.
This can inflate apparent performance.

### 3. Metric mismatch between app and pipeline

`app.py` uses a simple train/test split with multi-output models.
`ml.py` uses a different stacked/meta-learning validation process.
These are not equivalent systems, so the dashboard compares two different evaluation styles.

### 4. Toxicity target simplification

The project collapses multiple toxicity endpoints into a single binary variable.
This is practical, but it removes detail and may hide endpoint-specific behavior.

### 5. Possible optimistic validation

Because the data is small and the models are trained on closely related descriptor spaces, the reported reference metrics may be optimistic.

### 6. Missing project packaging

There is no visible:

- `requirements.txt`
- `pyproject.toml`
- README-style setup guide

That makes reproducibility weaker than it should be.

## Recommended Next Improvements

### High priority

- add a proper `requirements.txt` or `pyproject.toml`
- create a `README.md` with setup and run instructions
- keep one consistent evaluation pipeline between `app.py` and `ml.py`
- add class distribution reporting directly in the dashboard
- report precision, recall, ROC-AUC, and confusion matrices for toxicity

### Modeling improvements

- increase the merged dataset size substantially
- reduce class imbalance or use more robust balancing strategies
- evaluate with grouped or more leakage-resistant validation if applicable
- consider probability calibration for toxicity risk ranking
- validate candidate ranking logic with domain-specific criteria

### Code quality improvements

- split `app.py` into modules such as data, models, explainability, and UI
- centralize constants shared by `app.py` and `ml.py`
- add tests for data loading, merge logic, and scoring logic

## How to Run

### Dashboard

```bash
streamlit run app.py
```

### Script pipeline

```bash
python ml.py
```

## Final Summary

This is a promising academic/demo-style XAI drug discovery project with a strong interactive dashboard and useful explainability features.
The most important limitation is not the UI or the code structure, but the tiny merged dataset and inconsistent evaluation approaches between `app.py` and `ml.py`.

If you want, the next useful step would be for me to also turn this into a cleaner `README.md` or generate a `requirements.txt` from the imports.
