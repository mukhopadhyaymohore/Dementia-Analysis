# 🧠 OASIS-2 Dementia Analysis — Conversion Risk Score

> A longitudinal dementia study using the OASIS-2 dataset, featuring a unique **Conversion Risk Score** that tracks how close a patient is to developing dementia over time — visit by visit.

---

## 📌 Project Overview

Most dementia classification notebooks ask a simple binary question: *does this patient have dementia or not?* This project asks a harder and more clinically meaningful question:

> **How close is a seemingly healthy patient to converting into dementia — and can we track that risk continuously over time?**

Using the OASIS-2 longitudinal MRI dataset, this notebook builds a Random Forest classifier, engineers brain-health features from multi-visit data, and produces a continuous **Conversion Risk Score** — a probability curve that rises as a patient's brain metrics deteriorate across visits. A counterfactual analysis then identifies which specific clinical feature, if improved, would reduce each high-risk patient's score the most.

---

## 📂 Dataset

**Source:** [OASIS-2 Longitudinal MRI Dataset — Kaggle](https://www.kaggle.com/datasets/shashwatwork/dementia-prediction-dataset)

**File:** `dementia_dataset.csv`

| Property | Value |
|---|---|
| Rows | 373 |
| Unique patients | 150 |
| Visits per patient | 2–5 (mean 2.49) |
| Features | 15 |
| Target classes | Nondemented, Converted, Demented |

### Column Reference

| Column | Description |
|---|---|
| `Subject ID` | Unique patient identifier |
| `MRI ID` | Unique scan identifier |
| `Group` | Target — Nondemented / Converted / Demented |
| `Visit` | Visit number (longitudinal index) |
| `MR Delay` | Days since first visit |
| `M/F` | Sex |
| `Age` | Age at scan |
| `EDUC` | Years of education |
| `SES` | Socioeconomic status (1=high, 5=low) |
| `MMSE` | Mini Mental State Exam (0–30, lower = worse) |
| `CDR` | Clinical Dementia Rating (0=none → 2=severe) |
| `eTIV` | Estimated total intracranial volume |
| `nWBV` | Normalised whole brain volume |
| `ASF` | Atlas scaling factor |

---

## 🗂️ Notebook Structure

```
dementia.ipynb
│
├── Cell 1  — Title & description
├── Cell 2  — Imports & data loading
├── Cell 3  — Data cleaning & encoding
├── Cell 4  — EDA: feature distributions by group
├── Cell 5  — Longitudinal trends (nWBV & MMSE over visits)
├── Cell 6  — Feature engineering
├── Cell 7  — Random Forest classifier & evaluation
├── Cell 8  — Feature importance
├── Cell 9  — 🌟 Conversion Risk Score distribution
├── Cell 10 — 🌟 Individual patient risk trajectories over time
├── Cell 11 — 🌟 Counterfactual analysis (which feature to improve?)
└── Cell 12 — UMAP embedding visualisation
```

---

## ⚙️ Feature Engineering

Five new features were engineered from the raw clinical data:

| Feature | Formula | Neuroscience Meaning |
|---|---|---|
| `nWBV_decline` | Δ nWBV / Δ days | Rate of brain volume loss per day |
| `MMSE_decline` | Δ MMSE / Δ days | Rate of cognitive decline per day |
| `atrophy_index` | nWBV / ASF | Brain volume corrected for head size |
| `cognitive_reserve` | EDUC × MMSE | Combined education + cognition score |
| `age_adj_nWBV` | nWBV / Age | Brain volume relative to age |

`cognitive_reserve` — an original engineered feature — ranked **2nd in feature importance** (0.114), outperforming raw MMSE alone (0.107). This validates that combining education and cognition captures something the individual features miss.

---

## 📊 Key Results

### Classifier Performance

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Nondemented | 0.86 | **1.00** | 0.93 |
| Converted | **1.00** | 0.12 | 0.22 |
| Demented | 0.97 | **1.00** | 0.98 |
| **Overall accuracy** | | | **91%** |

**Cross-validation:** 91.7% ± 1.7% (5-fold stratified)

### Feature Importance (Top 5)

| Rank | Feature | Importance |
|---|---|---|
| 1 | CDR | 0.232 |
| 2 | cognitive_reserve *(engineered)* | 0.114 |
| 3 | MMSE | 0.107 |
| 4 | age_adj_nWBV *(engineered)* | 0.073 |
| 5 | nWBV | 0.072 |

---

## 🌟 Unique Twist — Conversion Risk Score

Instead of predicting a single label per patient, the model outputs a **continuous risk probability** at every visit:

```
Risk Score = P(Converted) + P(Demented)
```

This score flows between 0 (definitely healthy) and 1 (definitely at risk), and is tracked across each patient's visits over time.

**What the risk trajectories reveal:**
- Converted patients start above 0.5 and climb toward 1.0 as visits progress
- Nondemented patients stay flat near 0.05–0.28 across all 2000 days of follow-up
- The separation between groups is clean and consistent over time

This is clinically far more actionable than a binary label — a rising risk score gives early warning before dementia is diagnosable.

---

## 🔬 Counterfactual Analysis

For each of the 172 high-risk patients (risk > 0.7), the analysis asks:

> *Which single feature, if improved by +0.5 standard deviations, would reduce this patient's risk the most?*

**Sample results:**

| Patient | Original Risk | Best Feature to Improve | Risk After | Reduction |
|---|---|---|---|---|
| 2 | 0.980 | eTIV | 0.910 | 0.070 |
| 3 | 0.803 | SES | 0.767 | 0.037 |
| 4 | 0.983 | eTIV | 0.900 | 0.083 |
| 10 | 0.980 | cognitive_reserve | 0.937 | 0.043 |
| 11 | 0.993 | nWBV | 0.963 | 0.030 |

**Key finding:** Different patients have different leverage points — eTIV for structural cases, SES for socioeconomic cases, cognitive_reserve for cognitive engagement cases. This suggests dementia risk is heterogeneous and one-size interventions miss the point.

---

## ⚠️ Known Limitations

| Limitation | Description |
|---|---|
| CDR leakage | CDR is a clinical dementia rating — partially encodes the target label |
| Subject leakage | Same patient appears across train/test splits in naive cross-validation |
| Converted recall | Only 12% recall on Converted class — 6 of 8 test patients missed |
| Small dataset | Only 37 Converted patients; results are statistically fragile |
| Circular imputation | MMSE filled using group median — uses target group to impute |
| OOF risk score | Risk score computed on full dataset including training rows |

---

## 🛠️ Setup & Requirements

```bash
# Create environment
python -m venv neuro_env
neuro_env\Scripts\activate        # Windows
source neuro_env/bin/activate     # Mac/Linux

# Install dependencies
pip install numpy==1.26.4 pandas==2.2.2 matplotlib==3.8.4 \
            seaborn==0.13.2 scikit-learn==1.4.2 umap-learn
```

### Folder Structure

```
21 days GFG/
├── datasets/
│   └── Day 3/
│       └── dementia_dataset.csv
├── notebooks/
│   └── dementia.ipynb          ← this notebook
└── outputs/
```

---

## 📚 References

- OASIS-2 Dataset: Marcus et al., 2010 — *Open Access Series of Imaging Studies*
- MMSE: Folstein et al., 1975 — *Mini-Mental State Examination*
- CDR: Hughes et al., 1982 — *Clinical Dementia Rating scale*
- UMAP: McInnes et al., 2018 — *UMAP: Uniform Manifold Approximation and Projection*

---
