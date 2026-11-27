import { NextRequest, NextResponse } from "next/server";
import { checkDocument } from "@/lib/documentChecker";
import { predictAudio } from "@/lib/audioDetector";
import { predictPersonalPhotoBalanced } from "@/lib/personalPhotoDetector";
import type { DocumentType, ScanMode, ScanResult } from "@/lib/types";

const ALLOWED_DOCS = new Set(["png", "jpg", "jpeg", "pdf"]);
const ALLOWED_AUDIO = new Set(["wav", "mp3", "flac", "ogg", "m4a"]);
const ALLOWED_PHOTOS = new Set(["png", "jpg", "jpeg"]);
const VALID_MODES = new Set<ScanMode>([
  "document",
  "audio",
  "both",
  "personal_photo",
]);
const VALID_DOC_TYPES = new Set<DocumentType>([
  "marks_card",
  "student_id",
  "personal_id",
  "general",
]);

const MAX_UPLOAD_BYTES = 15 * 1024 * 1024;

function allowedExtension(filename: string, extensions: Set<string>): boolean {
  const dotIdx = filename.lastIndexOf(".");
  if (dotIdx === -1) return false;
  const ext = filename.slice(dotIdx + 1).toLowerCase();
  return extensions.has(ext);
}

export async function POST(request: NextRequest) {
  try {
    const contentLengthHeader = request.headers.get("content-length");
    if (contentLengthHeader) {
      const contentLength = Number(contentLengthHeader);
      if (Number.isFinite(contentLength) && contentLength > MAX_UPLOAD_BYTES * 2) {
        return NextResponse.json(
          {
            error:
              "The selected file is too large. Please use a file smaller than 15 MB.",
          },
          { status: 413 }
        );
      }
    }

    const formData = await request.formData();
    const rawMode = String(formData.get("scan_mode") ?? "both");

    if (!VALID_MODES.has(rawMode as ScanMode)) {
      return NextResponse.json(
        { error: "Please select a valid scanning option." },
        { status: 400 }
      );
    }

    const selectedMode = rawMode as ScanMode;
    const rawDocType = String(formData.get("document_type") ?? "general");
    const docType: DocumentType = VALID_DOC_TYPES.has(rawDocType as DocumentType)
      ? (rawDocType as DocumentType)
      : "general";

    const docFile = formData.get("document");
    const audioFile = formData.get("audio");
    const photoFile = formData.get("personal_photo");

    const doc = docFile instanceof File && docFile.name ? docFile : null;
    const audio = audioFile instanceof File && audioFile.name ? audioFile : null;
    const photo = photoFile instanceof File && photoFile.name ? photoFile : null;

    const needDocument = selectedMode === "document" || selectedMode === "both";
    const needAudio = selectedMode === "audio" || selectedMode === "both";
    const needPhoto = selectedMode === "personal_photo";

    if (needDocument && !doc) {
      return NextResponse.json(
        { error: "Please choose a document image or PDF." },
        { status: 400 }
      );
    }

    if (needAudio && !audio) {
      return NextResponse.json(
        { error: "Please choose an audio recording." },
        { status: 400 }
      );
    }

    if (needPhoto && !photo) {
      return NextResponse.json(
        { error: "Please choose a personal photo." },
        { status: 400 }
      );
    }

    if (needDocument && doc && doc.size > MAX_UPLOAD_BYTES) {
      return NextResponse.json(
        {
          error:
            "The selected file is too large. Please use a file smaller than 15 MB.",
        },
        { status: 413 }
      );
    }

    if (needAudio && audio && audio.size > MAX_UPLOAD_BYTES) {
      return NextResponse.json(
        {
          error:
            "The selected file is too large. Please use a file smaller than 15 MB.",
        },
        { status: 413 }
      );
    }

    if (needPhoto && photo && photo.size > MAX_UPLOAD_BYTES) {
      return NextResponse.json(
        {
          error:
            "The selected file is too large. Please use a file smaller than 15 MB.",
        },
        { status: 413 }
      );
    }

    if (needDocument && doc && !allowedExtension(doc.name, ALLOWED_DOCS)) {
      return NextResponse.json(
        { error: "Document must be PNG, JPG, JPEG, or PDF." },
        { status: 400 }
      );
    }

    if (needAudio && audio && !allowedExtension(audio.name, ALLOWED_AUDIO)) {
      return NextResponse.json(
        { error: "Audio must be WAV, MP3, FLAC, OGG, or M4A." },
        { status: 400 }
      );
    }

    if (needPhoto && photo && !allowedExtension(photo.name, ALLOWED_PHOTOS)) {
      return NextResponse.json(
        { error: "Personal photo must be PNG, JPG, or JPEG." },
        { status: 400 }
      );
    }

    const result: ScanResult = {
      mode: selectedMode,
      document: null,
      audio: null,
      personal_photo: null,
    };

    if (needDocument && doc) {
      const docBuffer = Buffer.from(await doc.arrayBuffer());
      result.document = await checkDocument(docBuffer, doc.name, docType);
    }

    if (needAudio && audio) {
      const audioBuffer = Buffer.from(await audio.arrayBuffer());
      result.audio = predictAudio(audioBuffer, audio.name);
    }

    if (needPhoto && photo) {
      const photoBuffer = Buffer.from(await photo.arrayBuffer());
      result.personal_photo = await predictPersonalPhotoBalanced(photoBuffer);
    }

    return NextResponse.json({ result });
  } catch (err) {
    const message =
      err instanceof Error ? err.message : "Unexpected screening error.";
    return NextResponse.json(
      { error: `The scan could not be completed: ${message}` },
      { status: 500 }
    );
  }
}
