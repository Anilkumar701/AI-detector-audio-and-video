"""
Train DeepGuard MFCC + GMM models (16 diagonal components).

Place files in:
  dataset/audio/genuine/   (or dataset/audio/real/)
  dataset/audio/cloned/    (or dataset/audio/fake/)
"""

import os
import pickle

import numpy as np
from sklearn.mixture import GaussianMixture

from audio_detector import extract_mfcc

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "dataset", "audio")
MODEL_DIR = os.path.join(BASE, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

AUDIO_EXTS = (".wav", ".mp3", ".flac", ".ogg", ".m4a")


def collect_folder(*relative_names):
    frames = []
    count = 0
    for name in relative_names:
        folder = os.path.join(DATA, name)
        if not os.path.isdir(folder):
            continue
        for filename in os.listdir(folder):
            if not filename.lower().endswith(AUDIO_EXTS):
                continue
            path = os.path.join(folder, filename)
            try:
                frames.append(extract_mfcc(path))
                count += 1
                print("Loaded:", name, filename)
            except Exception as exc:
                print("Skipped:", filename, "-", exc)
    if not frames:
        return np.empty((0, 20)), 0
    return np.vstack(frames), count


real_features, real_count = collect_folder("genuine", "real")
fake_features, fake_count = collect_folder("cloned", "fake")

if real_count < 5 or fake_count < 5:
    raise SystemExit(
        "Need at least 5 usable files in genuine/real AND cloned/fake under "
        "dataset/audio/. For a meaningful model, collect many more samples."
    )

print("Real frames:", real_features.shape, "from", real_count, "files")
print("Fake frames:", fake_features.shape, "from", fake_count, "files")

gmm_real = GaussianMixture(n_components=16, covariance_type="diag", random_state=42)
gmm_fake = GaussianMixture(n_components=16, covariance_type="diag", random_state=42)
gmm_real.fit(real_features)
gmm_fake.fit(fake_features)

real_path = os.path.join(MODEL_DIR, "gmm_real.pkl")
fake_path = os.path.join(MODEL_DIR, "gmm_fake.pkl")
with open(real_path, "wb") as handle:
    pickle.dump(gmm_real, handle)
with open(fake_path, "wb") as handle:
    pickle.dump(gmm_fake, handle)

print("Saved", real_path)
print("Saved", fake_path)
