export type ScanMode = "document" | "audio" | "both" | "personal_photo";

export type DocumentType = "marks_card" | "student_id" | "personal_id" | "general";

export interface ImageAiDetectionResult {
  available: boolean;
  label: string;
  risk_score: number | null;
  note: string;
}

export interface DocumentResult {
  label: string;
  risk_score: number;
  ocr_text: string;
  reasons: string[];
  ela_hint: number;
  image_ai_detection: ImageAiDetectionResult;
  note: string;
}

export interface AudioResult {
  available: boolean;
  label: string;
  risk_score: number | null;
  real_score: number | null;
  fake_score: number | null;
  log_like_real?: number;
  log_like_fake?: number;
  model_used: string;
  note: string;
}

export interface PersonalPhotoResult {
  predicted_class: "real" | "edited" | "ai_generated";
  predicted_label: string;
  confidence_scores: {
    real: number;
    edited: number;
    ai_generated: number;
  };
  note: string;
}

export interface ScanResult {
  mode: ScanMode;
  document: DocumentResult | null;
  audio: AudioResult | null;
  personal_photo: PersonalPhotoResult | null;
}
