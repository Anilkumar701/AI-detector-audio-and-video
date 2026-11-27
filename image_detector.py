"""Educational AI-image classifier using handcrafted image features.

This is a small student-project baseline, not a forensic authenticity tool.
It must be trained on representative real and AI-generated document images.
"""
import os
import numpy as np
import joblib
from PIL import Image, ImageFilter, ImageStat
from skimage.feature import hog

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "document_image_model.joblib")


def extract_image_features(image):
    image = image.convert("RGB").resize((128, 128))
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    gray_image = image.convert("L")
    gray = np.asarray(gray_image, dtype=np.float32) / 255.0

    # HOG describes local edges and shapes; colour histograms describe colour distribution.
    shape_features = hog(
        gray, orientations=9, pixels_per_cell=(16, 16),
        cells_per_block=(2, 2), block_norm="L2-Hys", feature_vector=True
    )
    colour_features = []
    for channel in range(3):
        hist, _ = np.histogram(rgb[:, :, channel], bins=16, range=(0, 1), density=True)
        colour_features.extend(hist.tolist())

    edges = np.asarray(gray_image.filter(ImageFilter.FIND_EDGES), dtype=np.float32) / 255.0
    texture_features = [
        float(np.mean(gray)), float(np.std(gray)),
        float(np.mean(edges)), float(np.std(edges)),
        float(ImageStat.Stat(gray_image).rms[0] / 255.0)
    ]
    return np.concatenate([shape_features, np.asarray(colour_features), np.asarray(texture_features)])


def predict_document_image(image):
    if not os.path.exists(MODEL_PATH):
        return {
            "available": False,
            "label": "AI IMAGE MODEL NOT TRAINED",
            "risk_score": None,
            "note": "Train the image model using labelled images in dataset/images/real and dataset/images/ai_generated, then run: python train_image_model.py"
        }

    model = joblib.load(MODEL_PATH)
    features = extract_image_features(image).reshape(1, -1)
    probabilities = model.predict_proba(features)[0]
    classes = list(model.classes_)
    if "ai_generated" not in classes:
        raise ValueError("The trained image model must contain the ai_generated class.")
    ai_probability = float(probabilities[classes.index("ai_generated")])
    score = round(ai_probability * 100, 1)
    label = "AI-GENERATED IMAGE INDICATOR - REVIEW" if score >= 50 else "MORE SIMILAR TO REAL TRAINING IMAGES"
    return {
        "available": True,
        "label": label,
        "risk_score": score,
        "note": "Experimental classifier estimate only. It is not proof of AI generation or originality; results depend on the training data and may be wrong."
    }
