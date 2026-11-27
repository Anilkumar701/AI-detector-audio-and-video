
import os
import random
import joblib
import numpy as np

from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

from personal_photo_features import extract_personal_photo_features

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "dataset", "personal_photos", "experiment")
MODEL_DIR = os.path.join(BASE, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

X, y, groups = [], [], []
random.seed(42)

for category in ["real", "edited", "ai_generated"]:

    folder = os.path.join(DATA, category)

    files = sorted([
        f for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])

    # Select 1,140 edited images: 228 from each edit type
    if category == "edited":

        selected = []

        edit_types = [
            "not_smile_high",
            "old_high",
            "smile_high",
            "surprised",
            "young_high"
        ]

        for edit_type in edit_types:
            matching = [f for f in files if edit_type in f]
            selected.extend(matching[:228])

        files = selected

    else:
        random.shuffle(files)
        files = files[:1141]

    print(f"\nLoading {category}: {len(files)} images")

    for filename in files:

        try:
            with Image.open(os.path.join(folder, filename)) as image:
                features = extract_personal_photo_features(image)

            X.append(features)
            y.append(category)

            if category in ["real", "edited"]:
                identity = filename.split("_")[0]
                groups.append("celeb_" + identity)
            else:
                groups.append("ai_" + filename)

        except Exception as exc:
            print("Skipped:", filename, exc)

X = np.asarray(X, dtype=np.float32)
y = np.asarray(y)
groups = np.asarray(groups)

print("\nLoaded image counts:")

for category in ["real", "edited", "ai_generated"]:
    print(category, ":", np.sum(y == category))

splitter = GroupShuffleSplit(
    n_splits=100,
    test_size=0.25,
    random_state=42
)

for train_idx, test_idx in splitter.split(X, y, groups):

    if len(set(y[train_idx])) == 3 and len(set(y[test_idx])) == 3:
        break

else:
    raise ValueError("Could not create a valid train/test split.")

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

print("\nTraining images:", len(X_train))
print("Testing images:", len(X_test))

print("\nTraining balanced SVM model...")

model = make_pipeline(
    StandardScaler(),
    SVC(
        probability=True,
        class_weight="balanced",
        random_state=42
    )
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\nAccuracy:", round(accuracy_score(y_test, predictions), 3))

print("\nClassification report:")

print(classification_report(
    y_test,
    predictions,
    labels=["real", "edited", "ai_generated"],
    zero_division=0
))

model_path = os.path.join(
    MODEL_DIR,
    "personal_photo_balanced_model.joblib"
)

joblib.dump(model, model_path)

print("\nBalanced model saved:", model_path)
