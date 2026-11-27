
import os
import numpy as np
import joblib

from collections import Counter

BASE = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE, "models", "personal_photo_experiment_model.joblib"
)

TEST_PATH = os.path.join(
    BASE, "models", "personal_photo_experiment_test_data.npz"
)

model = joblib.load(MODEL_PATH)
data = np.load(TEST_PATH)

X_test = data["X_test"]
y_test = data["y_test"]

predictions = model.predict(X_test)

print("\nMISCLASSIFICATION ANALYSIS")
print("---------------------------")

wrong = y_test != predictions

print("Total incorrect predictions:", np.sum(wrong))

print("\nIncorrect prediction details:")

for actual, predicted in Counter(
    zip(y_test[wrong], predictions[wrong])
).items():
    print(f"Actual: {actual[0]} -> Predicted: {actual[1]} : {predicted}")

print("\nAnalysis completed.")
