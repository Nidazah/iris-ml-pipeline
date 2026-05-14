# Iris ML Pipeline

A complete, end-to-end machine learning pipeline built in Python that trains, evaluates, and compares three classification algorithms on the classic Iris dataset — with rich visualizations and built-in model analysis.

---

## Project Overview

This project implements a full supervised ML pipeline from scratch using scikit-learn. It loads the Iris flower dataset, preprocesses it, trains three models (Logistic Regression, Decision Tree, and KNN), evaluates their performance, and generates comparative visualizations including accuracy bar charts and confusion matrices. The pipeline also prints a structured analysis explaining *why* each model performs the way it does — making it as educational as it is functional.

**Pipeline Steps:**
```
Load Data → Train/Test Split → Scale Features → Train Models → Evaluate → Visualize → Analyze
```

---

## Problem It Solves

Learning ML theory is easy. Understanding *how models actually compare on real data* — and *why* the differences happen — is harder. This pipeline bridges that gap by:

- **Automating the full ML workflow** in a single script — no notebooks required
- **Comparing 3 algorithms side-by-side** so you can see how model choice impacts accuracy
- **Explaining performance differences** in plain language (not just printing numbers)
- **Enforcing best practices** like stratified splits and feature scaling inside sklearn `Pipeline` objects — the same pattern used in production ML code

---

## Tech Stack

| Library | Purpose |
|---|---|
| `scikit-learn` | ML models, Pipeline, StandardScaler, metrics |
| `numpy` | Numerical operations & data handling |
| `matplotlib` | Chart rendering |
| `seaborn` | Confusion matrix heatmaps & styled bar charts |

**Models Used:**
- Logistic Regression (with `StandardScaler`)
- Decision Tree Classifier
- K-Nearest Neighbors (with `StandardScaler`)

---

## How to Run

### Prerequisites
- Python 3.8+
- pip

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/Nidazah/iris-ml-pipeline.git
cd iris-ml-pipeline

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the pipeline
python pipeline.py
```

### Expected Output

**Console:**
```
Logistic Regression | Accuracy: 1.0000
Decision Tree       | Accuracy: 0.9667
KNN                 | Accuracy: 1.0000

Classification Report (Logistic Regression):
              precision    recall  f1-score   support
      setosa       1.00      1.00      1.00        10
  versicolor       1.00      1.00      1.00        10
   virginica       1.00      1.00      1.00        10

ANALYSIS & INSIGHTS:
...
```

**Plots:**
- Bar chart comparing accuracy across all 3 models
- 3 confusion matrix heatmaps side-by-side

---

## Future Improvements

- [ ] **Cross-Validation** — Replace single train/test split with k-fold CV for more reliable accuracy estimates
- [ ] **Hyperparameter Tuning** — Add `GridSearchCV` to find optimal parameters for each model
- [ ] **More Algorithms** — Extend to SVM, Random Forest, and Gradient Boosting for a fuller comparison
- [ ] **Custom Dataset Support** — Accept any CSV file via command-line argument, not just Iris
- [ ] **Jupyter Notebook Version** — Create an interactive `.ipynb` version with inline plots for presentation purposes
- [ ] **Model Export** — Save the best-performing model with `joblib` for reuse without retraining
- [ ] **Web Interface** — Build a simple Flask UI to input flower measurements and get a live prediction

---

## Author

**Nida** — [@Nidazah](https://github.com/Nidazah)

> Built as part of an AI/ML portfolio. Part of an ongoing series of end-to-end data science projects.
