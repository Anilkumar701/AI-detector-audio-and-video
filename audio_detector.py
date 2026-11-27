"""
Audio deepfake detection using DeepGuard MFCC + GMM.

Adapted from:
https://github.com/hemantmaurya17/Deep-Guard---DeepfakeAudio-Detection-System
(t1/backend_mfcc.py and t1/Untitled1.ipynb)

Feature extraction matches the original notebook:
n_mfcc=20, sr=16000, wrap-pad to at least 2 seconds.
Decision: higher GMM log-likelihood wins (fake vs real).
"""

import os
import pickle

import librosa
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
GMM_REAL_PATH = os.path.join(MODEL_DIR, "gmm_real.pkl")
GMM_FAKE_PATH = os.path.join(MODEL_DIR, "gmm_fake.pkl")

_gmm_real = None
_gmm_fake = None


def extract_mfcc(audio_path):
    y, sr = librosa.load(audio_path, sr=16000, mono=True)
    if len(y) < sr * 2:
        pad = sr * 2 - len(y)
        y = np.pad(y, (0, pad), mode="wrap")
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    return mfcc.T


def _load_gmms():
    global _gmm_real, _gmm_fake
    if _gmm_real is not None and _gmm_fake is not None:
        return True
    if not (os.path.exists(GMM_REAL_PATH) and os.path.exists(GMM_FAKE_PATH)):
        return False
    with open(GMM_REAL_PATH, "rb") as handle:
        _gmm_real = pickle.load(handle)
    with open(GMM_FAKE_PATH, "rb") as handle:
        _gmm_fake = pickle.load(handle)
    return True


def predict_audio(path):
    if not _load_gmms():
        return {
            "available": False,
            "label": "MODEL NOT TRAINED",
            "risk_score": None,
            "real_score": None,
            "fake_score": None,
            "model_used": "MFCC+GMM (DeepGuard)",
            "note": (
                "DeepGuard GMM models are missing. Add labelled genuine and "
                "cloned samples, then run: python train_audio_model.py"
            ),
        }

    features = extract_mfcc(path)
    score_real = float(_gmm_real.score(features))
    score_fake = float(_gmm_fake.score(features))
    is_fake = score_fake > score_real

    ll_max = max(score_real, score_fake)
    exp_r = np.exp(score_real - ll_max)
    exp_f = np.exp(score_fake - ll_max)
    total = exp_r + exp_f
    real_score = round(float(exp_r / total), 4)
    fake_score = round(float(exp_f / total), 4)
    risk_score = round(fake_score * 100, 1)

    if is_fake:
        label = "DEEPFAKE / CLONED VOICE DETECTED"
    else:
        label = "GENUINE VOICE"

    return {
        "available": True,
        "label": label,
        "risk_score": risk_score,
        "real_score": round(real_score * 100, 1),
        "fake_score": round(fake_score * 100, 1),
        "log_like_real": round(score_real, 4),
        "log_like_fake": round(score_fake, 4),
        "model_used": "MFCC+GMM (DeepGuard)",
        "note": (
            "DeepGuard MFCC+GMM log-likelihood scoring. "
            "Experimental estimate only — not forensic proof."
        ),
    }
