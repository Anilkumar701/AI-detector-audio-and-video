
import os
import uuid
import joblib

from PIL import Image
from werkzeug.utils import secure_filename
from flask import Flask, render_template, request, flash

from document_checker import check_document
from audio_detector import predict_audio
from personal_photo_features import extract_personal_photo_features

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")

BALANCED_MODEL_PATH = os.path.join(
    BASE_DIR, "models", "personal_photo_balanced_model.joblib"
)

ALLOWED_DOCS = {"png", "jpg", "jpeg", "pdf"}
ALLOWED_AUDIO = {
    "wav", "mp3", "mpeg", "mpg", "flac", "ogg", "oga", "opus",
    "m4a", "aac", "mp4", "webm", "wma", "amr",
}
ALLOWED_PHOTOS = {"png", "jpg", "jpeg"}

MAX_UPLOAD_BYTES = 15 * 1024 * 1024

app = Flask(__name__)
app.secret_key = os.environ.get(
    "FLASK_SECRET_KEY",
    "student-demo-secret-change-before-deployment"
)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


def allowed(filename, extensions):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in extensions


def save_upload(file_storage):
    safe_name = secure_filename(file_storage.filename)
    extension = safe_name.rsplit(".", 1)[1].lower()
    unique_name = f"{uuid.uuid4().hex}.{extension}"
    path = os.path.join(UPLOAD_FOLDER, unique_name)
    file_storage.save(path)
    return path


def predict_personal_photo_balanced(image_path):
    if not os.path.exists(BALANCED_MODEL_PATH):
        raise FileNotFoundError(
            "Balanced personal-photo model not found. "
            "Check models/personal_photo_balanced_model.joblib."
        )

    model = joblib.load(BALANCED_MODEL_PATH)

    with Image.open(image_path) as image:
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
        "predicted_class": predicted_class,
        "predicted_label": labels[predicted_class],
        "confidence_scores": scores,
        "note": (
            "Experimental model estimates only. "
            "These scores are not proof of authenticity or manipulation."
        )
    }


@app.errorhandler(413)
def too_large(_error):
    flash("The selected file is too large. Please use a file smaller than 15 MB.")
    return render_template(
        "index.html", result=None, selected_mode="both"
    ), 413


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    selected_mode = "both"

    if request.method == "POST":
        selected_mode = request.form.get("scan_mode", "both")

        if selected_mode not in {
            "document", "audio", "both", "personal_photo"
        }:
            flash("Please select a valid scanning option.")
            return render_template(
                "index.html", result=None, selected_mode="both"
            )

        doc = request.files.get("document")
        audio = request.files.get("audio")
        photo = request.files.get("personal_photo")
        doc_type = request.form.get("document_type", "general")

        need_document = selected_mode in {"document", "both"}
        need_audio = selected_mode in {"audio", "both"}
        need_photo = selected_mode == "personal_photo"

        if need_document and (not doc or not doc.filename):
            flash("Please choose a document image or PDF.")
            return render_template(
                "index.html", result=None, selected_mode=selected_mode
            )

        if need_audio and (not audio or not audio.filename):
            flash("Please choose an audio recording.")
            return render_template(
                "index.html", result=None, selected_mode=selected_mode
            )

        if need_photo and (not photo or not photo.filename):
            flash("Please choose a personal photo.")
            return render_template(
                "index.html", result=None, selected_mode=selected_mode
            )

        if need_document and not allowed(doc.filename, ALLOWED_DOCS):
            flash("Document must be PNG, JPG, JPEG, or PDF.")
            return render_template(
                "index.html", result=None, selected_mode=selected_mode
            )

        if need_audio and not allowed(audio.filename, ALLOWED_AUDIO):
            flash("Audio must be a common audio file such as WAV, MP3, MPEG, FLAC, OGG, Opus, M4A or AAC.")
            return render_template(
                "index.html", result=None, selected_mode=selected_mode
            )

        if need_photo and not allowed(photo.filename, ALLOWED_PHOTOS):
            flash("Personal photo must be PNG, JPG, or JPEG.")
            return render_template(
                "index.html", result=None, selected_mode=selected_mode
            )

        result = {
            "mode": selected_mode,
            "document": None,
            "audio": None,
            "personal_photo": None
        }

        try:
            if need_document:
                doc_path = save_upload(doc)
                result["document"] = check_document(doc_path, doc_type)

            if need_audio:
                audio_path = save_upload(audio)
                try:
                    result["audio"] = predict_audio(audio_path)
                except Exception as exc:
                    raise ValueError(
                        "the audio file could not be decoded. Please convert "
                        "it to WAV or MP3 and upload it again."
                    ) from exc

            if need_photo:
                photo_path = save_upload(photo)
                result["personal_photo"] = (
                    predict_personal_photo_balanced(photo_path)
                )

        except Exception as exc:
            flash(f"The scan could not be completed: {exc}")
            result = None

    return render_template(
        "index.html",
        result=result,
        selected_mode=selected_mode
    )


if __name__ == "__main__":
    app.run(debug=True)
