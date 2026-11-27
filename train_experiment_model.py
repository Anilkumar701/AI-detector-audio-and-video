
import os
import random
import numpy as np
import joblib

from PIL import Image
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import GroupShuffleSplit

from personal_photo_features import extract_personal_photo_features

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "dataset", "personal_photos", "experiment")
MODEL_DIR = os.path.join(BASE, "models")

os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH = os.path.join(
    MODEL_DIR, "personal_photo_experiment_model.joblib"
)

TEST_PATH = os.path.join(
    MODEL_DIR, "personal_photo_experiment_test_data.npz"
)

CLASSES = ["real", "edited", "ai_generated"]
SAMPLES_PER_CLASS = 1141
VALID_EXTENSIONS = (".jpg", ".jpeg", ".png")

random.seed(42)
np.random.seed(42)

X, y, groups = [], [], []


def load_images(label, filenames):
    folder = os.path.join(DATA, label)
    print(f"\nLoading {label}: {len(filenames)} images")

    for filename in filenames:
        path = os.path.join(folder, filename)

        try:
            with Image.open(path) as image:
                features = extract_personal_photo_features(image)

            X.append(features)
            y.append(label)

            if label in ("real", "edited"):
                groups.append("celeb_" + filename.split("_")[0])
            else:
                # AI images are split individually because this
                # dataset contains only one AI-image source.
                groups.append("ai_" + filename)

        except Exception as exc:
            print("Skipped:", filename, "-", exc)


# Select original images
real_folder = os.path.join(DATA, "real")
real_files = sorted([
    f for f in os.listdir(real_folder)
    if f.lower().endswith(VALID_EXTENSIONS)
])

real_files = real_files[:SAMPLES_PER_CLASS]

# Select one edited image per identity
edited_folder = os.path.join(DATA, "edited")
edited_by_identity = {}

for filename in os.listdir(edited_folder):
    if filename.lower().endswith(VALID_EXTENSIONS):
        identity = filename.split("_")[0]
        edited_by_identity.setdefault(identity, []).append(filename)

selected_edited = []

for identity in sorted(edited_by_identity):
    selected_edited.append(
        random.choice(edited_by_identity[identity])
    )

selected_edited = selected_edited[:SAMPLES_PER_CLASS]

# Select AI-generated images
ai_folder = os.path.join(DATA, "ai_generated")
ai_files = [
    f for f in os.listdir(ai_folder)
    if f.lower().endswith(VALID_EXTENSIONS)
]

random.shuffle(ai_files)
ai_files = ai_files[:SAMPLES_PER_CLASS]

for label, files in [
    ("real", real_files),
    ("edited", selected_edited),
    ("ai_generated", ai_files)
]:
    if len(files) < SAMPLES_PER_CLASS:
        raise SystemExit(f"Not enough images for {label}")

load_images("real", real_files)
load_images("edited", selected_edited)
load_images("ai_generated", ai_files)

X = np.asarray(X, dtype=np.float32)
y = np.asarray(y)
groups = np.asarray(groups)

print("\nLoaded image counts:")
for label in CLASSES:
    print(label, ":", int(np.sum(y == label)))

if len(X) != len(y) or len(y) != len(groups):
    raise SystemExit("Feature, label and group counts do not match.")

# Group split keeps the same CelebHQ identity out of both sets.
splitter = GroupShuffleSplit(
    n_splits=100,
    test_size=0.25,
    random_state=42
)

selected_split = None

for train_idx, test_idx in splitter.split(X, y, groups):
    if set(y[train_idx]) == set(CLASSES) and set(y[test_idx]) == set(CLASSES):
        selected_split = train_idx, test_idx
        break

if selected_split is None:
    raise SystemExit("Could not create a valid group-based split.")

train_idx, test_idx = selected_split

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

print("\nTraining images:", len(y_train))
print("Testing images:", len(y_test))

model = make_pipeline(
    StandardScaler(),
    SVC(
        kernel="rbf",
        probability=True,
        class_weight="balanced",
        random_state=42
    )
)

print("\nTraining model...")
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\nHeld-out test accuracy:",
      round(accuracy_score(y_test, predictions), 3))

print("\nClassification report:")
print(classification_report(
    y_test,
    predictions,
    labels=CLASSES,
    zero_division=0
))

# Save model and held-out test features/labels.
joblib.dump(model, MODEL_PATH)

np.savez_compressed(
    TEST_PATH,
    X_test=X_test,
    y_test=y_test
)

print("\nExperiment model saved:", MODEL_PATH)
print("Held-out test data saved:", TEST_PATH)
