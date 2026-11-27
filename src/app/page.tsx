"use client";

import { FormEvent, useRef, useState } from "react";
import type { DocumentType, ScanMode, ScanResult } from "@/lib/types";

export default function HomePage() {
  const [selectedMode, setSelectedMode] = useState<ScanMode>("both");
  const [documentType, setDocumentType] = useState<DocumentType>("marks_card");
  const [messages, setMessages] = useState<string[]>([]);
  const [result, setResult] = useState<ScanResult | null>(null);
  const [isScanning, setIsScanning] = useState(false);

  const documentInputRef = useRef<HTMLInputElement>(null);
  const audioInputRef = useRef<HTMLInputElement>(null);
  const photoInputRef = useRef<HTMLInputElement>(null);

  const showDocument = selectedMode === "document" || selectedMode === "both";
  const showAudio = selectedMode === "audio" || selectedMode === "both";
  const showPhoto = selectedMode === "personal_photo";

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setMessages([]);
    setResult(null);

    const formData = new FormData();
    formData.append("scan_mode", selectedMode);
    formData.append("document_type", documentType);

    if (showDocument && documentInputRef.current?.files?.[0]) {
      formData.append("document", documentInputRef.current.files[0]);
    }
    if (showAudio && audioInputRef.current?.files?.[0]) {
      formData.append("audio", audioInputRef.current.files[0]);
    }
    if (showPhoto && photoInputRef.current?.files?.[0]) {
      formData.append("personal_photo", photoInputRef.current.files[0]);
    }

    setIsScanning(true);
    try {
      const response = await fetch("/api/scan", {
        method: "POST",
        body: formData,
      });

      const payload = (await response.json()) as {
        result?: ScanResult;
        error?: string;
      };

      if (!response.ok || payload.error) {
        setMessages([
          payload.error ?? "The scan could not be completed. Please try again.",
        ]);
        return;
      }

      if (payload.result) {
        setResult(payload.result);
      }
    } catch {
      setMessages([
        "The scan could not be completed due to a network or server error.",
      ]);
    } finally {
      setIsScanning(false);
    }
  }

  return (
    <div className="container">
      <header className="hero">
        <div className="eyebrow">AI-POWERED SCREENING • STUDENT PROJECT</div>
        <h1>Fake Identity Document &amp; Voice-Cloning Detection</h1>
        <p className="sub">
          Choose one module or scan a document and audio recording together.
          Each module produces its own result.
        </p>
      </header>

      {messages.length > 0 && (
        <div className="message" role="alert">
          {messages.map((m, idx) => (
            <p key={idx}>{m}</p>
          ))}
        </div>
      )}

      <form
        method="POST"
        encType="multipart/form-data"
        id="scanForm"
        onSubmit={handleSubmit}
      >
        <h2>Choose Scanning Option</h2>

        <div className="mode-grid">
          <label className="mode-card document-card">
            <input
              type="radio"
              name="scan_mode"
              value="document"
              checked={selectedMode === "document"}
              onChange={() => setSelectedMode("document")}
            />
            <span className="mode-icon">▤</span>
            <strong>Document Scan</strong>
            <small>Check a document image or PDF</small>
          </label>

          <label className="mode-card audio-card">
            <input
              type="radio"
              name="scan_mode"
              value="audio"
              checked={selectedMode === "audio"}
              onChange={() => setSelectedMode("audio")}
            />
            <span className="mode-icon">♫</span>
            <strong>Audio Scan</strong>
            <small>Check a voice recording</small>
          </label>

          <label className="mode-card both-card">
            <input
              type="radio"
              name="scan_mode"
              value="both"
              checked={selectedMode === "both"}
              onChange={() => setSelectedMode("both")}
            />
            <span className="mode-icon">＋</span>
            <strong>Both Scan</strong>
            <small>Check document and audio</small>
          </label>

          <label className="mode-card">
            <input
              type="radio"
              name="scan_mode"
              value="personal_photo"
              checked={selectedMode === "personal_photo"}
              onChange={() => setSelectedMode("personal_photo")}
            />
            <span className="mode-icon">📷</span>
            <strong>Personal Photo Scan</strong>
            <small>Check real, edited and AI-generated photos</small>
          </label>
        </div>

        {/* DOCUMENT MODULE */}
        <section
          className="upload-panel"
          id="documentPanel"
          hidden={!showDocument}
        >
          <div className="panel-heading">
            <span className="panel-icon green">▤</span>
            <div>
              <h2>Document Module</h2>
              <p>OCR, consistency checks and AI-image screening</p>
            </div>
          </div>

          <label htmlFor="document_type">Document category</label>

          <select
            name="document_type"
            id="document_type"
            value={documentType}
            onChange={(e) => setDocumentType(e.target.value as DocumentType)}
          >
            <option value="marks_card">Marks card</option>
            <option value="student_id">Student ID card</option>
            <option value="personal_id">Personal ID card</option>
            <option value="general">Other document</option>
          </select>

          <label htmlFor="document">Upload document image / PDF</label>

          <input
            ref={documentInputRef}
            type="file"
            name="document"
            id="document"
            accept=".png,.jpg,.jpeg,.pdf"
            required={showDocument}
          />

          <small className="help">
            Supported: PNG, JPG, JPEG and PDF. Maximum 15 MB.
          </small>
        </section>

        {/* AUDIO MODULE */}
        <section className="upload-panel" id="audioPanel" hidden={!showAudio}>
          <div className="panel-heading">
            <span className="panel-icon purple">♫</span>
            <div>
              <h2>Audio Module</h2>
              <p>DeepGuard MFCC + GMM deepfake audio detection</p>
            </div>
          </div>

          <label htmlFor="audio">Upload voice recording</label>

          <input
            ref={audioInputRef}
            type="file"
            name="audio"
            id="audio"
            accept=".wav,.mp3,.flac,.ogg,.m4a"
            required={showAudio}
          />

          <small className="help">
            Supported: WAV, MP3, FLAC, OGG and M4A. Maximum 15 MB.
          </small>
        </section>

        {/* PERSONAL PHOTO MODULE */}
        <section className="upload-panel" id="photoPanel" hidden={!showPhoto}>
          <div className="panel-heading">
            <span className="panel-icon green">📷</span>
            <div>
              <h2>Personal Photo Module</h2>
              <p>Real, edited and AI-generated photo classification</p>
            </div>
          </div>

          <label htmlFor="personal_photo">Upload personal photo</label>

          <input
            ref={photoInputRef}
            type="file"
            name="personal_photo"
            id="personal_photo"
            accept=".png,.jpg,.jpeg"
            required={showPhoto}
          />

          <small className="help">
            Supported: PNG, JPG and JPEG. Maximum 15 MB.
          </small>
        </section>

        <button type="submit" className="scan-button" disabled={isScanning}>
          {isScanning ? "Scanning..." : "Start Selected Scan"}
        </button>
      </form>

      {/* SCREENING RESULTS */}
      {result && (
        <section className="results" aria-live="polite">
          <h2>Screening Results</h2>

          {/* DOCUMENT RESULTS */}
          {result.document && (
            <article className="result-card document-result">
              <h3>Document Risk Assessment</h3>

              <p className="status">{result.document.label}</p>

              <p>
                <b>Document Risk Score:</b> {result.document.risk_score}/100
              </p>

              <h4>OCR and consistency review</h4>

              <ul>
                {result.document.reasons.map((reason, idx) => (
                  <li key={idx}>{reason}</li>
                ))}
              </ul>

              <h4>AI-generated image screening</h4>

              <p>
                <b>{result.document.image_ai_detection.label}</b>
              </p>

              {result.document.image_ai_detection.risk_score !== null && (
                <p>
                  <b>AI-generated image indicator:</b>{" "}
                  {result.document.image_ai_detection.risk_score}%
                </p>
              )}

              <p className="note">
                {result.document.image_ai_detection.note}
              </p>

              <p>
                <b>Image recompression clue:</b> {result.document.ela_hint}
              </p>

              <details>
                <summary>View OCR extracted text</summary>
                <pre>{result.document.ocr_text}</pre>
              </details>

              <p className="note">{result.document.note}</p>
            </article>
          )}

          {/* AUDIO RESULTS */}
          {result.audio && (
            <article className="result-card audio-result">
              <h3>Audio Risk Assessment</h3>

              <p className="status">{result.audio.label}</p>

              {result.audio.risk_score !== null && (
                <>
                  <p>
                    <b>Audio Risk Score (fake likelihood):</b>{" "}
                    {result.audio.risk_score}%
                  </p>
                  <p>
                    <b>Genuine likelihood:</b> {result.audio.real_score}%
                    &nbsp;·&nbsp;
                    <b>Deepfake likelihood:</b> {result.audio.fake_score}%
                  </p>
                  <p>
                    <b>Model:</b> {result.audio.model_used}
                  </p>
                </>
              )}

              <p className="note">{result.audio.note}</p>
            </article>
          )}

          {/* PERSONAL PHOTO RESULTS */}
          {result.personal_photo && (
            <article className="result-card">
              <h3>Personal Photo Detection Results</h3>

              <p className="status">
                Predicted Category: {result.personal_photo.predicted_label}
              </p>

              <h4>Confidence Scores</h4>

              <p>
                <b>Real / Original:</b>{" "}
                {result.personal_photo.confidence_scores.real}%
              </p>

              <p>
                <b>Edited / Manipulated:</b>{" "}
                {result.personal_photo.confidence_scores.edited}%
              </p>

              <p>
                <b>AI-generated:</b>{" "}
                {result.personal_photo.confidence_scores.ai_generated}%
              </p>

              <p className="note">{result.personal_photo.note}</p>
            </article>
          )}

          <p className="warning">
            These are experimental screening indicators, not proof of fraud or
            authenticity. Review the original material independently.
          </p>
        </section>
      )}

      {/* PROJECT INFORMATION */}
      <section className="info">
        <h2>How the System Works</h2>

        <div className="workflow">
          <span>Upload selected input</span>
          <b>→</b>
          <span>Detection module</span>
          <b>→</b>
          <span>Separate risk assessment</span>
          <b>→</b>
          <span>Results dashboard</span>
        </div>

        <ul>
          <li>
            Document checks use OCR, basic field checks and image clues.
          </li>
          <li>
            Audio checks use DeepGuard MFCC + GMM log-likelihood scoring.
          </li>
          <li>
            Personal photo checks classify real, edited and AI-generated photos.
          </li>
          <li>
            Document and audio risk scores are independent and never combined.
          </li>
          <li>
            Do not upload real people&apos;s identity documents or photos
            without permission.
          </li>
        </ul>
      </section>
    </div>
  );
}
