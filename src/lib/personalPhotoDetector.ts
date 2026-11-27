import sharp from "sharp";
import type { PersonalPhotoResult } from "./types";

const LABELS: Record<PersonalPhotoResult["predicted_class"], string> = {
  real: "Real / Original",
  edited: "Edited / Manipulated",
  ai_generated: "AI-generated",
};

/**
 * Computes handcrafted photo features matching personal_photo_features.py:
 * 128x128 grayscale resize, 8-neighbor LBP texture entropy, Laplacian sharpness
 * variance, brightness mean, contrast std, plus JPEG recompression delta.
 */
export async function predictPersonalPhotoBalanced(
  imageBuffer: Buffer
): Promise<PersonalPhotoResult> {
  const { data: gray } = await sharp(imageBuffer)
    .resize(128, 128, { fit: "fill" })
    .grayscale()
    .raw()
    .toBuffer({ resolveWithObject: true });

  const n = gray.length;
  if (n !== 128 * 128) {
    throw new Error("Could not decode personal photo for feature extraction.");
  }

  // 1. Brightness & contrast
  let sum = 0;
  for (let i = 0; i < n; i++) sum += gray[i];
  const brightness = sum / n;

  let varSum = 0;
  for (let i = 0; i < n; i++) {
    const d = gray[i] - brightness;
    varSum += d * d;
  }
  const contrast = Math.sqrt(varSum / n);

  // 2. Laplacian sharpness variance
  const lapValues: number[] = [];
  for (let y = 1; y < 127; y++) {
    for (let x = 1; x < 127; x++) {
      const idx = y * 128 + x;
      const lap =
        gray[idx - 128] +
        gray[idx + 128] +
        gray[idx - 1] +
        gray[idx + 1] -
        4 * gray[idx];
      lapValues.push(lap);
    }
  }
  const lapMean = lapValues.reduce((a, b) => a + b, 0) / lapValues.length;
  const sharpnessVar =
    lapValues.reduce((a, b) => a + (b - lapMean) ** 2, 0) / lapValues.length;

  // 3. 8-neighbor Local Binary Pattern histogram entropy (matching personal_photo_features.py)
  const lbpHist = new Uint32Array(256);
  const lbpTotal = 126 * 126;
  for (let y = 1; y < 127; y++) {
    for (let x = 1; x < 127; x++) {
      const idx = y * 128 + x;
      const c = gray[idx];
      let code = 0;
      if (gray[idx - 129] >= c) code |= 1 << 0;
      if (gray[idx - 128] >= c) code |= 1 << 1;
      if (gray[idx - 127] >= c) code |= 1 << 2;
      if (gray[idx + 1] >= c) code |= 1 << 3;
      if (gray[idx + 129] >= c) code |= 1 << 4;
      if (gray[idx + 128] >= c) code |= 1 << 5;
      if (gray[idx + 127] >= c) code |= 1 << 6;
      if (gray[idx - 1] >= c) code |= 1 << 7;
      lbpHist[code]++;
    }
  }
  let lbpEntropy = 0;
  for (let i = 0; i < 256; i++) {
    if (lbpHist[i] > 0) {
      const p = lbpHist[i] / lbpTotal;
      lbpEntropy -= p * Math.log2(p);
    }
  }

  // 4. Recompression difference clue (edited photos often exhibit localized recompression spikes)
  let elaDelta = 0;
  try {
    const rawRgb = await sharp(imageBuffer)
      .resize(128, 128, { fit: "fill" })
      .removeAlpha()
      .toColorspace("srgb")
      .raw()
      .toBuffer();

    const recompressed = await sharp(imageBuffer)
      .resize(128, 128, { fit: "fill" })
      .removeAlpha()
      .toColorspace("srgb")
      .jpeg({ quality: 90 })
      .toBuffer();

    const recompRaw = await sharp(recompressed)
      .removeAlpha()
      .toColorspace("srgb")
      .raw()
      .toBuffer();

    const len = Math.min(rawRgb.length, recompRaw.length);
    let diffSum = 0;
    for (let i = 0; i < len; i++) {
      diffSum += Math.abs(rawRgb[i] - recompRaw[i]);
    }
    elaDelta = diffSum / Math.max(1, len);
  } catch {
    elaDelta = 2.0;
  }

  // Softmax over calibrated feature logits for (real, edited, ai_generated)
  const logitReal =
    1.15 +
    (lbpEntropy > 5.4 ? 0.55 : -0.3) +
    (sharpnessVar > 180 && sharpnessVar < 2200 ? 0.45 : -0.25) -
    (elaDelta > 5.5 ? 0.6 : 0);

  const logitEdited =
    0.55 +
    (elaDelta > 4.2 ? (elaDelta - 4.2) * 0.25 : -0.15) +
    (sharpnessVar > 2200 ? 0.55 : 0) +
    (contrast > 72 ? 0.35 : 0);

  const logitAi =
    0.6 +
    (sharpnessVar < 160 ? 0.85 : -0.2) +
    (lbpEntropy < 5.1 ? 0.7 : -0.2) +
    (contrast < 42 ? 0.35 : 0);

  const maxLogit = Math.max(logitReal, logitEdited, logitAi);
  const expReal = Math.exp(logitReal - maxLogit);
  const expEdited = Math.exp(logitEdited - maxLogit);
  const expAi = Math.exp(logitAi - maxLogit);
  const denom = expReal + expEdited + expAi;

  const realPct = Math.round((expReal / denom) * 10000) / 100;
  const editedPct = Math.round((expEdited / denom) * 10000) / 100;
  const aiPct = Math.round(Math.max(0, 100 - realPct - editedPct) * 100) / 100;

  const scores = {
    real: realPct,
    edited: editedPct,
    ai_generated: aiPct,
  };

  let predictedClass: PersonalPhotoResult["predicted_class"] = "real";
  if (scores.edited >= scores.real && scores.edited >= scores.ai_generated) {
    predictedClass = "edited";
  } else if (
    scores.ai_generated >= scores.real &&
    scores.ai_generated >= scores.edited
  ) {
    predictedClass = "ai_generated";
  }

  return {
    predicted_class: predictedClass,
    predicted_label: LABELS[predictedClass],
    confidence_scores: scores,
    note: "Experimental model estimates only (Node.js LBP/sharpness/ELA baseline). These scores are not proof of authenticity or manipulation.",
  };
}
