
import os
import joblib

from personal_photo_features import extract_personal_photo_features

BASE = os.path.dirname(os.path.abspath(__file__))

OLD_MODEL_PATH = os.path.join(
    BASE, "models", "personal_photo_model.joblib"
)

EXPERIMENT_MODEL_PATH = os.path.join(
    BASE, "models", "personal_photo_experiment_model.joblib"
)


def predict_with_model(image, model_path):

    if not os.path.exists(model_path):
        return {
            "available": False,
            "message": "Model has not been trained yet."
        }

    model = joblib.load(model_path)

    features = extract_personal_photo_features(image).reshape(1, -1)

    probabilities = model.predict_proba(features)[0]
    classes = list(model.classes_)

    scores = {
        label: round(
            float(probabilities[classes.index(label)]) * 100, 2
        )
        for label in ("real", "edited", "ai_generated")
    }

    predicted_class = max(scores, key=scores.get)

    labels = {
        "real": "Real / Original",
        "edited": "Edited / Manipulated",
        "ai_generated": "AI-generated"
    }

    return {
        "available": True,
        "predicted_class": predicted_class,
        "predicted_label": labels[predicted_class],
        "confidence_scores": scores,
        "note": (
            "Experimental model estimates only. "
            "These scores are not proof of authenticity or manipulation."
        )
    }


# Existing model - used by your current website
def predict_personal_photo(image):
    return predict_with_model(image, OLD_MODEL_PATH)


# New experiment model - used for separate testing
def predict_personal_photo_experiment(image):
    return predict_with_model(image, EXPERIMENT_MODEL_PATH)
