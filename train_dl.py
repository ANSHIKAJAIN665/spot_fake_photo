import joblib
import numpy as np

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate
)

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# -------------------------
# Load embeddings
# -------------------------

X, y = joblib.load("embeddings.pkl")

print("Embeddings Loaded:", len(X))

# -------------------------
# Train/Test Split
# -------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# -------------------------
# Logistic Regression
# -------------------------

model = LogisticRegression(
    max_iter=5000,
    random_state=42
)

print("\nTraining Model...\n")

model.fit(X_train, y_train)

# -------------------------
# Test Set
# -------------------------

pred = model.predict(X_test)

print("=" * 60)
print("TEST RESULTS")
print("=" * 60)

print(f"\nAccuracy : {accuracy_score(y_test,pred):.4f}\n")

print(classification_report(y_test,pred))

print("Confusion Matrix")

print(confusion_matrix(y_test,pred))

# -------------------------
# Cross Validation
# -------------------------

print("\n" + "="*60)
print("5-FOLD CROSS VALIDATION")
print("="*60)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scores = cross_validate(
    model,
    X,
    y,
    cv=cv,
    scoring=["accuracy","precision","recall","f1"],
    n_jobs=-1
)

print("\nMean Metrics\n")

print(f"Accuracy : {scores['test_accuracy'].mean():.4f}")
print(f"Precision: {scores['test_precision'].mean():.4f}")
print(f"Recall   : {scores['test_recall'].mean():.4f}")
print(f"F1 Score : {scores['test_f1'].mean():.4f}")

print("\nFold Accuracies")

for i,s in enumerate(scores["test_accuracy"],1):
    print(f"Fold {i}: {s:.4f}")

print(f"\nStd Dev : {scores['test_accuracy'].std():.4f}")

joblib.dump(model,"model_dl.pkl")

print("\nSaved model_dl.pkl")