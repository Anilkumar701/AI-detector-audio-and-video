# Identity & Voice Screening

Fake Identity Document & Voice-Cloning Detection web application migrated to Next.js (Node.js runtime).

## Features

- **Document Scan**: Checks image dimensions, JPEG recompression differences (ELA), embedded PDF/metadata text fields by category (`marks_card`, `student_id`, `personal_id`, `general`), and handcrafted image texture/colour statistics.
- **Audio Scan**: Screens voice recordings (`.wav`, `.mp3`, `.flac`, `.ogg`, `.m4a`) with DeepGuard-style log-likelihood scoring using PCM frame energy/zero-crossing and audio entropy heuristics.
- **Both Scan**: Runs Document and Audio screening together while keeping risk scores independent.
- **Personal Photo Scan**: Classifies personal photos (`.png`, `.jpg`, `.jpeg`) across Real/Original, Edited/Manipulated, and AI-generated categories using LBP texture entropy, Laplacian sharpness, contrast, and recompression clues.

## Running Locally

```bash
npm install
npm run dev
```

The app starts on `http://0.0.0.0:3000`.
