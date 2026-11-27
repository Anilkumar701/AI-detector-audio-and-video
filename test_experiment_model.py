import os
import numpy as np
import joblib

# Try to import sklearn metrics; if unavailable, define fallback stubs
try:
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
except Exception:
    # Simple fallback implementations
    def accuracy_score(y_true, y_pred):
        return (np.array(y_true) == np.array(y_pred)).mean()
    def classification_report(y_true, y_pred, labels=None, zero_division=0):
        return "Classification report not available (sklearn missing)."
    def confusion_matrix(y_true, y_pred, labels=None):
        return "Confusion matrix not available (sklearn missing)."

BASE = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE, "models", "personal_photo_experiment_model.joblib"
)

TEST_PATH = os.path.join(
    BASE, "models", "personal_photo_experiment_test_data.npz"
)

model = joblib.load(MODEL_PATH)

test_data = np.load(TEST_PATH)

X_test = test_data["X_test"]
y_test = test_data["y_test"]

predictions = model.predict(X_test)

print("\n===================================")
print("PERSONAL PHOTO MODEL TEST RESULTS")
print("===================================")

print("\nTest images:", len(y_test))

print(
    "\nAccuracy:",
    round(accuracy_score(y_test, predictions) * 100, 2),
    "%"
)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        labels=["real", "edited", "ai_generated"],
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        predictions,
        labels=["real", "edited", "ai_generated"]
    )
)