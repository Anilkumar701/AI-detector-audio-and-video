import sharp from "sharp";
import type { DocumentResult, DocumentType, ImageAiDetectionResult } from "./types";

const REQUIREMENTS: Record<DocumentType, string[]> = {
  marks_card: ["name", "marks"],
  student_id: ["name", "student"],
  personal_id: ["name", "date"],
  general: ["name"],
};

/**
 * Extracts basic ASCII/UTF-8 readable text strings from an uncompressed or
 * partially compressed PDF buffer without requiring native PyMuPDF.
 */
function extractBasicPdfText(buffer: Buffer): string {
  const raw = buffer.toString("latin1");
  const chunks: string[] = [];

  // Extract literal PDF text strings inside parentheses: (Hello World)
  const literalRegex = /\(([^()\\]*(?:\\.[^()\\]*)*)\)/g;
  let match: RegExpExecArray | null;
  while ((match = literalRegex.exec(raw)) !== null) {
    const cleaned = match[1]
      .replace(/\\n/g, " ")
      .replace(/\\r/g, " ")
      .replace(/\\t/g, " ")
      .replace(/\\\(/g, "(")
      .replace(/\\\)/g, ")")
      .replace(/\\\\/g, "\\")
      .replace(/[^\x20-\x7E]/g, " ")
      .trim();
    if (cleaned.length >= 2 && /[A-Za-z0-9]/.test(cleaned)) {
      chunks.push(cleaned);
    }
  }

  return chunks.join(" ").replace(/\s+/g, " ").trim();
}

/**
 * Extracts readable text chunks embedded in PNG/JPEG metadata/comments if present.
 */
function extractImageEmbeddedText(buffer: Buffer, metadata: sharp.Metadata): string {
  const parts: string[] = [];

  if (metadata.comments && metadata.comments.length > 0) {
    for (const comment of metadata.comments) {
      if (comment.text) {
        parts.push(comment.text);
      }
    }
  }

  // Check for PNG tEXt / iTXt printable text metadata
  if (metadata.format === "png") {
    const latin = buffer.toString("latin1");
    const textChunkRegex = /tEXt([A-Za-z0-9_\- ]{1,40})\0([\x20-\x7E]{2,500})/g;
    let m: RegExpExecArray | null;
    while ((m = textChunkRegex.exec(latin)) !== null) {
      parts.push(`${m[1]}: ${m[2]}`);
    }
  }

  return parts.join(" ").replace(/\s+/g, " ").trim();
}

/**
 * Computes JPEG recompression difference clue matching Python's PIL
 * ImageChops.difference(image, recompressed_q90).getextrema().
 */
async function computeElaHint(imageBuffer: Buffer): Promise<number> {
  try {
    const original = await sharp(imageBuffer)
      .removeAlpha()
      .toColorspace("srgb")
      .raw()
      .toBuffer({ resolveWithObject: true });

    const recompressedJpeg = await sharp(imageBuffer)
      .removeAlpha()
      .toColorspace("srgb")
      .jpeg({ quality: 90 })
      .toBuffer();

    const recompressed = await sharp(recompressedJpeg)
      .removeAlpha()
      .toColorspace("srgb")
      .raw()
      .toBuffer({ resolveWithObject: true });

    const len = Math.min(original.data.length, recompressed.data.length);
    if (len < 3) return 0.0;

    const minDiff = [255, 255, 255];
    const maxDiff = [0, 0, 0];

    for (let i = 0; i < len - 2; i += 3) {
      for (let c = 0; c < 3; c++) {
        const diff = Math.abs(original.data[i + c] - recompressed.data[i + c]);
        if (diff < minDiff[c]) minDiff[c] = diff;
        if (diff > maxDiff[c]) maxDiff[c] = diff;
      }
    }

    const average =
      ((minDiff[0] + maxDiff[0]) / 2 +
        (minDiff[1] + maxDiff[1]) / 2 +
        (minDiff[2] + maxDiff[2]) / 2) /
      3;

    return Math.round(Math.min(100, average * 3) * 10) / 10;
  } catch {
    return 0.0;
  }
}

/**
 * Computes handcrafted image texture/edge/colour statistics on a 128x128 view
 * (matching image_detector.py's feature space) to produce an experimental
 * AI-generated document image indicator when the Python scikit-learn model is unavailable.
 */
async function predictDocumentImageNode(
  imageBuffer: Buffer,
  elaValue: number
): Promise<ImageAiDetectionResult> {
  try {
    const { data: gray } = await sharp(imageBuffer)
      .resize(128, 128, { fit: "fill" })
      .grayscale()
      .raw()
      .toBuffer({ resolveWithObject: true });

    const { data: rgb } = await sharp(imageBuffer)
      .resize(128, 128, { fit: "fill" })
      .removeAlpha()
      .toColorspace("srgb")
      .raw()
      .toBuffer({ resolveWithObject: true });

    // Compute grayscale mean/std and simple 3x3 edge magnitude mean
    const n = gray.length;
    let sum = 0;
    for (let i = 0; i < n; i++) sum += gray[i] / 255;
    const meanGray = sum / n;

    let varSum = 0;
    for (let i = 0; i < n; i++) {
      const d = gray[i] / 255 - meanGray;
      varSum += d * d;
    }
    const stdGray = Math.sqrt(varSum / n);

    let edgeSum = 0;
    let edgeCount = 0;
    for (let y = 1; y < 127; y++) {
      for (let x = 1; x < 127; x++) {
        const idx = y * 128 + x;
        const gx = Math.abs(gray[idx + 1] - gray[idx - 1]);
        const gy = Math.abs(gray[idx + 128] - gray[idx - 128]);
        edgeSum += (gx + gy) / 510;
        edgeCount++;
      }
    }
    const meanEdge = edgeCount > 0 ? edgeSum / edgeCount : 0;

    // 16-bin colour histogram concentration
    const bins = new Array<number>(16).fill(0);
    const pixelCount = rgb.length / 3;
    for (let i = 0; i < rgb.length; i += 3) {
      const luma = Math.floor(((rgb[i] + rgb[i + 1] + rgb[i + 2]) / 3 / 256) * 16);
      bins[Math.min(15, luma)]++;
    }
    let entropy = 0;
    for (const count of bins) {
      if (count > 0) {
        const p = count / pixelCount;
        entropy -= p * Math.log2(p);
      }
    }

    // Heuristic baseline combining texture smoothness, colour entropy, and ELA
    let indicator = 28;
    if (meanEdge < 0.035) indicator += 18;
    else if (meanEdge > 0.14) indicator -= 8;

    if (stdGray < 0.12) indicator += 12;
    if (entropy > 3.5) indicator += 14;
    else if (entropy < 1.8) indicator -= 10;

    if (elaValue > 22) indicator += 12;

    const score = Math.round(Math.max(5, Math.min(95, indicator)) * 10) / 10;
    const label =
      score >= 50
        ? "AI-GENERATED IMAGE INDICATOR - REVIEW"
        : "MORE SIMILAR TO REAL TRAINING IMAGES";

    return {
      available: true,
      label,
      risk_score: score,
      note: "Experimental classifier estimate only (Node.js handcrafted texture/colour baseline). It is not proof of AI generation or originality; results may be wrong.",
    };
  } catch {
    return {
      available: false,
      label: "AI IMAGE MODEL NOT TRAINED",
      risk_score: null,
      note: "Image feature extraction was not available for this file format (e.g., non-raster PDF).",
    };
  }
}

export async function checkDocument(
  buffer: Buffer,
  filename: string,
  docType: DocumentType
): Promise<DocumentResult> {
  const ext = filename.includes(".")
    ? filename.slice(filename.lastIndexOf(".")).toLowerCase()
    : "";

  let width = 0;
  let height = 0;
  let ela = 0.0;
  let cleanText = "";
  let imageAiResult: ImageAiDetectionResult;

  if (ext === ".pdf") {
    if (buffer.length < 5 || !buffer.subarray(0, 5).toString("latin1").startsWith("%PDF")) {
      throw new Error("The uploaded file is not a valid PDF document.");
    }
    cleanText = extractBasicPdfText(buffer);
    // Standard PDF page assumed sufficient resolution when rasterization is unavailable
    width = 1200;
    height = 1600;
    ela = 0.0;
    imageAiResult = {
      available: false,
      label: "AI IMAGE MODEL NOT APPLICABLE TO RAW PDF",
      risk_score: null,
      note: "PDF rasterization via PyMuPDF is not available in the Node.js runtime. Upload a PNG or JPEG image for image-level ELA and texture screening.",
    };
  } else {
    const metadata = await sharp(buffer).metadata();
    width = metadata.width ?? 0;
    height = metadata.height ?? 0;
    if (width === 0 || height === 0) {
      throw new Error("Could not decode the uploaded document image.");
    }

    ela = await computeElaHint(buffer);
    cleanText = extractImageEmbeddedText(buffer, metadata);
    imageAiResult = await predictDocumentImageNode(buffer, ela);
  }

  const lower = cleanText.toLowerCase();
  const expected = REQUIREMENTS[docType] ?? REQUIREMENTS.general;
  const missing = expected.filter((word) => !lower.includes(word));

  let score = 0;
  const reasons: string[] = [];

  if (cleanText.length < 35) {
    score += 35;
    reasons.push("Very little readable text was found.");
  }
  if (missing.length > 0) {
    score += Math.min(30, 10 * missing.length);
    reasons.push("Expected text/fields not clearly found: " + missing.join(", "));
  }
  if (width < 500 || height < 300) {
    score += 15;
    reasons.push("Image resolution is low.");
  }
  if (ela > 18) {
    score += 10;
    reasons.push(
      "Image recompression differences are noticeable; inspect manually."
    );
  }

  score = Math.min(100, score);

  let label: string;
  if (score >= 50) {
    label = "HIGH RISK - MANUAL REVIEW";
  } else if (score >= 25) {
    label = "SUSPICIOUS - REVIEW";
  } else {
    label = "LOW INDICATOR SCORE - NOT PROOF OF GENUINENESS";
  }

  return {
    label,
    risk_score: score,
    ocr_text: cleanText
      ? cleanText.slice(0, 1800)
      : "No text could be extracted (local Tesseract OCR binary is not available in the Node.js runtime; embedded PDF/metadata text is checked when present).",
    reasons: reasons.length > 0 ? reasons : ["No basic warning indicators found."],
    ela_hint: ela,
    image_ai_detection: imageAiResult,
    note: "This is a student prototype. OCR and recompression clues do not prove authenticity. AI-image prediction is an experimental baseline and can make mistakes.",
  };
}
