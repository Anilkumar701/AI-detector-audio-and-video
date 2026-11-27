FAKE IDENTITY DOCUMENT + VOICE-CLONING SCREENING - UPDATED STUDENT MVP

WHAT IS NEW
- Choose Document Scan, Audio Scan, or Both Scan from the website.
- Document and audio can be scanned independently or in one submission.
- Document Risk Score and Audio Risk Score remain separate.
- Document results include OCR/basic consistency checks, a recompression clue,
  and an AI-generated-image screening section.
- The AI-image section works only after a separate image model is trained.

INSTALLATION (Windows / VS Code)
1. Use Python 3.11 or 3.12 where possible. Your existing Python 3.14 may not
   support every scientific/audio library version equally well.
2. Install Tesseract OCR separately. Typical executable path:
   C:\Program Files\Tesseract-OCR\tesseract.exe
3. Open this project folder in VS Code.
4. Activate the existing virtual environment, if you already created it:
   .venv\Scripts\Activate.ps1
   If you have not created it:
   python -m venv .venv
   .venv\Scripts\Activate.ps1
5. Install/update dependencies:
   python -m pip install --upgrade pip
   pip install -r requirements.txt
6. In document_checker.py, if needed, remove the # from the tesseract_cmd line
   and confirm the path points to your installed tesseract.exe.
7. Start the website:
   python app.py
8. Open http://127.0.0.1:5000 in your browser.

AI-GENERATED DOCUMENT IMAGE MODEL (NEW)
- Put labelled real document image examples in dataset/images/real/.
- Put labelled AI-generated document image examples in dataset/images/ai_generated/.
- Use PNG/JPG/JPEG/WEBP/BMP images. Keep labels correct and avoid duplicates.
- The training script requires at least 10 usable images in EACH folder just to
  run. This is only a minimum technical requirement, not enough for reliable
  real-world accuracy. Use many diverse images and test on separate documents.
- Train using:
    python train_image_model.py
- It saves:
    models/document_image_model.joblib
- Restart the Flask app and test with images not used in training.
- This is a small HOG/colour/texture + SVM baseline. It is not a forensic-grade
  detector and may misclassify scans, compressed images, edited images, or AI art.

VOICE MODEL TRAINING (DEEPGUARD MFCC + GMM)
- Audio detection uses the DeepGuard MFCC + GMM method from:
  https://github.com/hemantmaurya17/Deep-Guard---DeepfakeAudio-Detection-System
- Put consented genuine samples in dataset/audio/genuine/ (or dataset/audio/real/).
- Put labelled synthetic/cloned samples in dataset/audio/cloned/ (or dataset/audio/fake/).
- Minimum: 5 usable audio files in EACH class; many more varied samples are
  needed for meaningful evaluation.
- Train using:
    python train_audio_model.py
- It saves:
    models/gmm_real.pkl
    models/gmm_fake.pkl

SCANNING OPTIONS
- Document Scan: document required; audio is not required.
- Audio Scan: audio required; document is not required.
- Both Scan: both files are required.
- Each module shows its own result and risk indicator. The scores are not merged.

LIMITATIONS AND RESPONSIBLE USE
- OCR checks readable text/basic fields; it does not verify records with a
  university or government database.
- ELA/recompression differences are not proof of editing.
- AI-generated-image and DeepGuard voice predictions are experimental model
  estimates, not proof. Model quality depends on representative training data
  and testing.
- Do not use scores alone to reject a person or make legal/financial decisions.
- Use fictional documents or samples shared with consent for demonstrations.
- This local student prototype does not implement live microphone/call streaming.
