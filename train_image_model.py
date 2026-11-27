
import os
import random
import numpy as np
import joblib

from PIL import Image
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import GroupShuffleSplit

from personal_photo_features import extract_personal_photo_features

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "dataset", "personal_photos")
MODEL_DIR = os.path.join(BASE, "models")

os.makedirs(MODEL_DIR, exist_ok=True)

CLASSES = ("real", "edited", "ai_generated")
MAX_IMAGES_PER_CLASS = 1000
VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

X, y, groups = [], [], []
random.seed(42)


def load_folder(label, folder):
    files = [
        f for f in os.listdir(folder)
        if f.lower().endswith(VALID_EXTENSIONS)
    ]

    random.shuffle(files)

    # Limit images for a manageable student-project experiment.
    files = files[:MAX_IMAGES_PER_CLASS]

    print(f"\nLoading {label}: {len(files)} images")

    for filename in files:
        path = os.path.join(folder, filename)

        try:
            with Image.open(path) as image:
                X.append(extract_personal_photo_features(image))
                y.append(label)

            # Group CelebHQ-FM photos by identity.
            if label in ("real", "edited"):
                if filename.startswith("part_"):
                    group = "downloaded_real_" + filename
                else:
                    identity = filename.split("_")[0]
                    group = "celeb_" + identity
            else:
                group = "ai_" + filename

            groups.append(group)

        except Exception as exc:
            print("Skipped:", filename, "-", exc)


for label in CLASSES:
    folder = os.path.join(DATA, label)

    if not os.path.isdir(folder):
        raise SystemExit(f"Missing folder: {folder}")

    load_folder(label, folder)


X = np.asarray(X)
y = np.asarray(y)
groups = np.asarray(groups)

print("\nLoaded images:")
for label in CLASSES:
    print(label, ":", int(np.sum(y == label)))

for label in CLASSES:
    if np.sum(y == label) < 10:
        raise SystemExit(f"Not enough images for {label}")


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

print("\nTest accuracy:",
      round(accuracy_score(y_test, predictions), 3))

print("\nClassification report:")
print(classification_report(y_test, predictions))

model_path = os.path.join(
    MODEL_DIR, "personal_photo_model.joblib"
)

joblib.dump(model, model_path)

print("\nModel saved successfully!")
print("Location:", model_path)
