FAKE IDENTITY DOCUMENT + VOICE-CLONING SCREENING
Python (Flask) edition - setup and run guide
=================================================

WHAT THIS PROJECT IS
--------------------
A local web app with four screening modes:

  - Document Scan       OCR + consistency checks + AI-image screening
  - Audio Scan          DeepGuard MFCC + GMM fake/real voice detection
  - Both Scan           document and audio in one submission
  - Personal Photo Scan real / edited / AI-generated photo classification

Every mode shows its own separate result. Scores are never merged.

Validated on Python 3.15.1 (Windows). Python 3.11 or newer is recommended.


WHAT CHANGED IN THIS VERSION (PORT FROM NEXT.JS TO PYTHON)
---------------------------------------------------------
- The app was rewritten in Python + Flask: app.py, templates/index.html,
  static/style.css.
- The old Next.js / TypeScript app was removed: src/, package.json,
  tsconfig.json, next.config.ts, metadata.json, .eslintrc.json,
  .env.example, README.md.
- The already-trained models in models/*.joblib are reused unchanged.
- Document screening uses Tesseract OCR + ELA recompression clue + a
  HOG/colour-histogram AI-image check.
- Personal photo screening uses OpenCV (greyscale, resize, Laplacian
  sharpness) + HOG + SVM.
- Audio screening uses the DeepGuard MFCC + GMM method from:
  https://github.com/hemantmaurya17/Deep-Guard---DeepfakeAudio-Detection-System
- Tesseract is now auto-detected at
  C:\Program Files\Tesseract-OCR\tesseract.exe, so no code edit is needed.
- librosa's numba cache is redirected to the writable project folder
  .numba_cache/. This fixes the "cannot cache function ... no locator
  available for file" crash on machines with a read-only Python install.
- Accepted audio formats were broadened so WhatsApp voice notes (Opus/OGG)
  and MPEG audio can be selected and uploaded.


RUN IT ON ANOTHER COMPUTER
--------------------------
Requirements on the new computer:
  - Python 3.11 or newer  (python --version)
  - Tesseract OCR         (Windows installer from
                           https://github.com/UB-Mannheim/tesseract/wiki)

Step 1 - get the folder
  Option A (recommended, uses git):
      git clone https://github.com/Anilkumar701/AI-detector-audio-and-video.git
      cd AI-detector-audio-and-video

  Option B (plain copy): copy the whole project folder across on a USB
  stick or zip file. The trained models in models/*.joblib must be copied
  too, otherwise the Personal Photo Scan will not work. You do NOT need to
  copy .venv, __pycache__, .numba_cache or uploads - those are rebuilt
  automatically.

Step 2 - create a virtual environment
      python -m venv .venv
      .venv\Scripts\Activate.ps1            (PowerShell)
      .venv\Scripts\activate.bat            (cmd.exe)

  If PowerShell refuses to run the script, run this once per machine:
      Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

Step 3 - install the Python packages
      python -m pip install --upgrade pip
      pip install -r requirements.txt

  requirements.txt installs: Flask, Pillow, pytesseract, PyMuPDF, numpy,
  opencv-python, librosa, soundfile, scikit-learn, joblib, scikit-image.
  This step downloads several hundred MB and is the slowest part.

Step 4 - install Tesseract OCR (if it is not already installed)
  Install it to the default location:
      C:\Program Files\Tesseract-OCR\tesseract.exe
  document_checker.py finds it there automatically. On Linux/macOS just
  install tesseract through your package manager so it is on the PATH.

Step 5 - start the app
      python app.py

Step 6 - open it
      http://127.0.0.1:5000

  This is Flask's development server. Press Ctrl+C in the terminal to stop
  it. Note that debug mode reloads the app whenever you save a .py file.


USING THE APP
-------------
- Document Scan       document required; audio not required
- Audio Scan          audio required; document not required
- Both Scan           both files required
- Personal Photo Scan one photo required

Document category (marks card / student ID / personal ID / other) changes
which fields the OCR consistency checks look for.

Accepted uploads:
  Document    PNG, JPG, JPEG, PDF                      (max 15 MB)
  Audio       WAV, MP3, MPEG (.mpeg/.mpg), FLAC, OGG, Opus, M4A, AAC,
              MP4, WebM, WMA, AMR                     (max 15 MB)
  Photo       PNG, JPG, JPEG                           (max 15 MB)

If your audio file does not appear in the file-picker, its extension is
probably not in the list above. Choose "All files" in the picker, or convert
the file to WAV.


OPTIONAL: TRAIN THE MODELS
--------------------------
The app already works out of the box. Training is only needed to improve
accuracy or to build the currently missing DeepGuard GMM models.

AI-generated document image model:
  - Put labelled real examples in dataset/images/real/
  - Put labelled AI-generated examples in dataset/images/ai_generated/
  - Minimum 10 usable images per folder to run at all.
  - Train:   python train_image_model.py
  - Saves:   models/document_image_model.joblib

DeepGuard voice model:
  - Put consented genuine samples in dataset/audio/genuine/ (or real/)
  - Put labelled cloned samples in dataset/audio/cloned/ (or fake/)
  - Minimum 5 usable files per class to run at all.
  - Train:   python train_audio_model.py
  - Saves:   models/gmm_real.pkl  and  models/gmm_fake.pkl

The minimum counts above are technical limits, not enough for reliable
accuracy. Use many varied samples and test on files that were never used
for training. Restart the app after training.

Until gmm_real.pkl / gmm_fake.pkl exist, audio scanning falls back to a
DeepGuard-style signal baseline (frame energy + zero-crossing statistics).
The app says which one was used in the result note. Those two .pkl files are
git-ignored on purpose, so they are never uploaded to GitHub - keep them on
the machine that needs them.


TROUBLESHOOTING
---------------
"error: metadata-generation-failed / Unknown compiler(s): cl, gcc" while
installing requirements
  pip tried to build scikit-image from source because the requested version
  has no prebuilt wheel for your Python. requirements.txt pins
  scikit-image>=0.27.0rc1, which ships wheels for Python 3.11-3.15. Pull the
  latest requirements.txt and try again. If you are on an older Python and
  still hit this, upgrade Python instead of installing a C++ compiler.

ModuleNotFoundError after a failed install
  If pip fails part-way it installs nothing, so every import then fails. Fix
  the install error first, then re-run: pip install -r requirements.txt

"cannot cache function ... no locator available for file"
  The numba cache folder is not writable. audio_detector.py already
  redirects it to .numba_cache/ inside the project. If it still happens,
  delete the .numba_cache folder and confirm the project folder is writable.

First audio scan is slow
  numba compiles librosa's audio code the first time. Later scans are fast.

"the audio file could not be decoded"
  The container is not supported by libsndfile. M4A, AAC, MP4, WebM, WMA and
  AMR need ffmpeg, which is not installed here. Convert the file to WAV or
  MP3 first. WAV, MP3, MPEG-audio, FLAC, OGG and Opus decode fine.

Port 5000 already in use
  Another instance is still running. Close it, or start on another port:
      python -c "import app; app.app.run(port=5001)"

"AI IMAGE MODEL NOT TRAINED"
  models/document_image_model.joblib is missing. Train it with
  python train_image_model.py, or ignore it - the rest of the document
  checks still run.

"Balanced personal-photo model not found"
  models/*.joblib were not copied. Copy the models folder across.


LIMITATIONS AND RESPONSIBLE USE
-------------------------------
- OCR checks readable text and basic fields; it does not verify records
  against any university or government database.
- ELA/recompression differences are not proof of editing.
- The AI-image and DeepGuard voice predictions are experimental model
  estimates, not proof. Quality depends on representative training data.
- Do not use these scores alone to reject a person or to make legal or
  financial decisions.
- Use fictional documents, or samples shared with consent, for demos.
- This local student prototype does not implement live microphone or call
  streaming.
