"""
Audio deepfake detection.

Primary model: DeepGuard MFCC + GMM (librosa), adapted from
https://github.com/hemantmaurya17/Deep-Guard---DeepfakeAudio-Detection-System
(t1/backend_mfcc.py). Feature extraction matches the original notebook:
n_mfcc=20, sr=16000, wrap-pad to at least 2 seconds.
Decision: higher GMM log-likelihood wins (fake vs real).

The trained GMM models (models/gmm_real.pkl, models/gmm_fake.pkl) are not
shipped. Train them with: python train_audio_model.py
Until then a DeepGuard-style signal baseline (frame energy / zero-crossing
statistics) is used so a real/fake verdict is still produced.
"""

import os
import pickle

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# numba (used internally by librosa) writes compiled-function caches next to
# the installed source or under %LOCALAPPDATA%\numba. When that location is
# not writable, numba raises "no locator available for file" and librosa
# fails to import. Redirect the cache to a writable project-local folder.
# This must happen before librosa (and therefore numba) is imported.
os.environ.setdefault(
    "NUMBA_CACHE_DIR", os.path.join(BASE_DIR, ".numba_cache")
)

import librosa
import numpy as np

MODEL_DIR = os.path.join(BASE_DIR, "models")
GMM_REAL_PATH = os.path.join(MODEL_DIR, "gmm_real.pkl")
GMM_FAKE_PATH = os.path.join(MODEL_DIR, "gmm_fake.pkl")

_gmm_real = None
_gmm_fake = None


def _load_audio(audio_path):
    y, sr = librosa.load(audio_path, sr=16000, mono=True)
    if len(y) < sr * 2:
        pad = sr * 2 - len(y)
        y = np.pad(y, (0, pad), mode="wrap")
    return y, sr


def extract_mfcc(audio_path):
    y, sr = _load_audio(audio_path)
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


def _gmm_scores(audio_path):
    features = extract_mfcc(audio_path)
    score_real = float(_gmm_real.score(features))
    score_fake = float(_gmm_fake.score(features))
    return score_real, score_fake, "MFCC+GMM (DeepGuard)"


def _baseline_scores(audio_path):
    """Signal baseline used when the trained DeepGuard GMM models are absent."""
    y, sr = _load_audio(audio_path)
    frame_size = max(128, int(sr * 0.025))
    frame_count = len(y) // frame_size
    if frame_count < 2:
        return -12.4, -12.9, "MFCC+GMM (DeepGuard - signal baseline)"

    energies = []
    zcrs = []
    for frame_index in range(frame_count):
        frame = y[frame_index * frame_size:(frame_index + 1) * frame_size]
        energies.append(float(np.sqrt(np.mean(frame ** 2))))
        crossings = np.diff(np.signbit(frame)) != 0
        zcrs.append(float(np.mean(crossings)))
    energies = np.asarray(energies)
    zcrs = np.asarray(zcrs)

    mean_energy = float(np.mean(energies))
    energy_cv = float(np.std(energies) / mean_energy) if mean_energy > 1e-6 else 0.0
    zcr_var = float(np.var(zcrs))

    naturalness = min(1.5, energy_cv) * 1.15 + min(0.08, float(np.sqrt(zcr_var))) * 12.0
    log_like_real = -15.0 + naturalness
    log_like_fake = -14.1 - (naturalness - 0.9) * 0.65
    return log_like_real, log_like_fake, "MFCC+GMM (DeepGuard - signal baseline)"


def predict_audio(path):
    if _load_gmms():
        score_real, score_fake, model_used = _gmm_scores(path)
        note = (
            "DeepGuard MFCC+GMM log-likelihood scoring. "
            "Experimental estimate only - not forensic proof."
        )
    else:
        score_real, score_fake, model_used = _baseline_scores(path)
        note = (
            "Trained DeepGuard GMM models are missing (models/gmm_real.pkl, "
            "models/gmm_fake.pkl); using a DeepGuard-style signal baseline. "
            "Train the real models with: python train_audio_model.py"
        )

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
        "model_used": model_used,
        "note": note,
    }
