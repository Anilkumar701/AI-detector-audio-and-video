import os, re, io
from PIL import Image, ImageChops, ImageEnhance
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
from image_detector import predict_document_image

# If Tesseract is not on PATH in Windows, uncomment and edit this line:
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

def load_image(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        import fitz  # PyMuPDF
        pdf = fitz.open(path)
        if len(pdf) == 0:
            raise ValueError("The PDF has no pages.")
        page = pdf[0]
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
        return Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
    return Image.open(path).convert("RGB")

def ela_hint(image):
    """A simple JPEG recompression difference clue, not proof of editing."""
    try:
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=90)
        buffer.seek(0)
        recompressed = Image.open(buffer).convert("RGB")
        diff = ImageChops.difference(image.convert("RGB"), recompressed)
        extrema = diff.getextrema()
        average = sum((lo + hi) / 2 for lo, hi in extrema) / 3
        return round(min(100, average * 3), 1)
    except Exception:
        return 0.0

def check_document(path, doc_type):
    image = load_image(path)
    image_result = predict_document_image(image)
    # OCR works better after increasing contrast and converting to grayscale.
    gray = image.convert("L")
    gray = ImageEnhance.Contrast(gray).enhance(1.6)
    text = pytesseract.image_to_string(gray, config="--psm 6")
    clean = re.sub(r"\s+", " ", text).strip()
    lower = clean.lower()

    requirements = {
        "marks_card": ["name", "marks"],
        "student_id": ["name", "student"],
        "personal_id": ["name", "date"],
        "general": ["name"]
    }
    expected = requirements.get(doc_type, requirements["general"])
    missing = [word for word in expected if word not in lower]

    score = 0
    reasons = []
    if len(clean) < 35:
        score += 35
        reasons.append("Very little readable text was found.")
    if missing:
        score += min(30, 10 * len(missing))
        reasons.append("Expected text/fields not clearly found: " + ", ".join(missing))
    if image.width < 500 or image.height < 300:
        score += 15
        reasons.append("Image resolution is low.")
    ela = ela_hint(image)
    if ela > 18:
        score += 10
        reasons.append("Image recompression differences are noticeable; inspect manually.")

    score = min(100, score)
    if score >= 50:
        label = "HIGH RISK - MANUAL REVIEW"
    elif score >= 25:
        label = "SUSPICIOUS - REVIEW"
    else:
        label = "LOW INDICATOR SCORE - NOT PROOF OF GENUINENESS"

    return {
        "label": label,
        "risk_score": score,
        "ocr_text": clean[:1800] if clean else "No text could be extracted.",
        "reasons": reasons or ["No basic warning indicators found."],
        "ela_hint": ela,
        "image_ai_detection": image_result,
        "note": "This is a student prototype. OCR and recompression clues do not prove authenticity. AI-image prediction is shown only when a separately trained image model is available; it can make mistakes."
    }
