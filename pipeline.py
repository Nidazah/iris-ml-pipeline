# DEPENDENCIES: pip install scikit-learn matplotlib seaborn numpy
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# STEP 1: Load Dataset
iris = load_iris()
X = iris["data"]  # type: ignore
y = iris["target"]  # type: ignore
feature_names = iris["feature_names"]  # type: ignore
class_names = iris["target_names"]  # type: ignore

# STEP 2: Train/Test Split (Stratified for balanced classes)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# STEP 3: Define Models in Pipelines (Scaling included for best practices)
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=200, random_state=42))
    ]),
    "Decision Tree": Pipeline([
        ("clf", DecisionTreeClassifier(random_state=42))
    ]),
    "KNN": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", KNeighborsClassifier())
    ])
}

# STEP 4 & 5: Train, Predict & Evaluate
results = {}
for name, pipeline in models.items():
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    acc = accuracy_score(y_test, preds)
    results[name] = {"accuracy": acc, "predictions": preds, "pipeline": pipeline}
    print(f"{name} | Accuracy: {acc:.4f}")

# STEP 6: Detailed Evaluation Report (for the best model)
best_model = max(results, key=lambda k: results[k]["accuracy"])
print(f"\nClassification Report ({best_model}):\n")
print(classification_report(y_test, results[best_model]["predictions"], target_names=class_names))

# VISUALIZATION 1: Accuracy Comparison
plt.figure(figsize=(10, 5))
model_names = list(results.keys())
accuracies = [results[m]["accuracy"] for m in model_names]
sns.barplot(x=model_names, y=accuracies, palette="viridis")
plt.title("Model Accuracy Comparison", fontsize=14, fontweight="bold")
plt.ylabel("Accuracy", fontsize=12)
plt.ylim(0.85, 1.0)
for i, v in enumerate(accuracies):
    plt.text(i, v + 0.005, f"{v:.3f}", ha='center', fontsize=12, fontweight="bold")
plt.tight_layout()
plt.show()

# VISUALIZATION 2: Confusion Matrices (All Models)
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for i, name in enumerate(model_names):
    cm = confusion_matrix(y_test, results[name]["predictions"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[i],
                xticklabels=class_names, yticklabels=class_names)
    axes[i].set_title(f"{name}\nAccuracy: {accuracies[i]:.3f}", fontsize=13, fontweight="bold")
    axes[i].set_xlabel("Predicted", fontsize=11)
    axes[i].set_ylabel("True", fontsize=11)
plt.tight_layout()
plt.show()

# STEP 7: WHY models performed differently
print("\nANALYSIS & INSIGHTS:")
print("="*50)
print(f"Best Model: {best_model} (Accuracy: {results[best_model]['accuracy']:.4f})")
print("\nWhy results vary:")
print("• Logistic Regression: Assumes linear decision boundaries. Iris classes are mostly linearly separable, so it performs strongly and generalizes well.")
print("• Decision Tree: Splits data using feature thresholds. Can overfit small datasets, but Iris is simple enough that it still scores highly.")
print("• KNN: Distance-based classifier. Highly sensitive to feature scale (fixed here via StandardScaler). Works well on Iris but struggles if 'k' is poorly chosen or data has noise.")
print("\nReal-World Takeaway: Always scale features for gradient/distance models. Compare multiple algorithms + validate with confusion matrices before deploying.")