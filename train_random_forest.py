
import os
import random
import joblib
import numpy as np

from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from personal_photo_features import extract_personal_photo_features

BASE = os.path.dirname(os.path.abspath(__file__))

DATA = os.path.join(
    BASE, "dataset", "personal_photos", "experiment"
)

MODEL_DIR = os.path.join(BASE, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

CLASSES = ["real", "edited", "ai_generated"]
SAMPLE_COUNT = 1141

X = []
y = []
groups = []

random.seed(42)

def load_images(category, filenames):

    folder = os.path.join(DATA, category)
    loaded = 0

    for filename in filenames:
        path = os.path.join(folder, filename)

        try:
            with Image.open(path) as image:
                features = extract_personal_photo_features(image)

            X.append(features)
            y.append(category)

            if category in ["real", "edited"]:
                identity = filename.split("_")[0]
                groups.append("celeb_" + identity)
            else:
                groups.append("ai_" + filename)

            loaded += 1

        except Exception as exc:
            print("Skipped:", filename, exc)

    print("Loaded", category, ":", loaded)


real_files = sorted([
    f for f in os.listdir(os.path.join(DATA, "real"))
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
])[:SAMPLE_COUNT]

edited_folder = os.path.join(DATA, "edited")

edited_files = [
    f for f in os.listdir(edited_folder)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

edited_by_identity = {}

for filename in edited_files:
    identity = filename.split("_")[0]
    edited_by_identity.setdefault(identity, []).append(filename)

selected_edited = []

for identity in sorted(edited_by_identity):
    selected_edited.append(
        random.choice(edited_by_identity[identity])
    )

selected_edited = selected_edited[:SAMPLE_COUNT]

ai_files = sorted([
    f for f in os.listdir(os.path.join(DATA, "ai_generated"))
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
])[:SAMPLE_COUNT]

for category, files in [
    ("real", real_files),
    ("edited", selected_edited),
    ("ai_generated", ai_files)
]:
    print("\nLoading", category, len(files), "images")
    load_images(category, files)

X = np.asarray(X, dtype=np.float32)
y = np.asarray(y)
groups = np.asarray(groups)

print("\nLoaded image counts:")
for category in CLASSES:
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
    raise ValueError("Could not create a split containing all classes.")

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

print("\nTraining images:", len(X_train))
print("Testing images:", len(X_test))

print("\nTraining Random Forest model...")

model = make_pipeline(
    StandardScaler(),
    RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\nRandom Forest held-out accuracy:",
      round(accuracy_score(y_test, predictions), 3))

print("\nClassification report:")
print(classification_report(
    y_test,
    predictions,
    labels=CLASSES,
    zero_division=0
))

model_path = os.path.join(
    MODEL_DIR, "personal_photo_random_forest.joblib"
)

joblib.dump(model, model_path)

print("\nRandom Forest model saved:", model_path)
