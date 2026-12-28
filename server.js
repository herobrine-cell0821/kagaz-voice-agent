import "dotenv/config";
import cors from "cors";
import express from "express";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { GoogleGenAI } from "@google/genai";
import { EdgeTTS } from "node-edge-tts";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = process.env.PORT || 3000;
const PACK_PATH = path.join(__dirname, "pack.json");
const PUBLIC_DIR = path.join(__dirname, "public");
const ALLOWED_STATUSES = new Set(["ALL GOOD", "NEEDS ATTENTION", "REFUSAL"]);

const app = express();
app.use(cors());
app.use(express.json());
app.use(express.static(PUBLIC_DIR));

const GEMINI_MODEL = "gemini-helium";
const EDGE_TTS_VOICE_EN = "en-IN-NeerjaNeural";
const EDGE_TTS_VOICE_HINGLISH = "hi-IN-SwaraNeural";
const EDGE_TTS_FORMAT = "audio-24khz-48kbitrate-mono-mp3";
const RESPONSE_SCHEMA = {
  type: "object",
  properties: {
    status: {
      type: "string",
      enum: ["ALL GOOD", "NEEDS ATTENTION", "REFUSAL"],
    },
    summary: {
      type: "string",
    },
    missingDocs: {
      type: "array",
      items: { type: "string" },
    },
    nextStep: {
      type: "string",
    },
    isEmergency: {
      type: "boolean",
    },
  },
  required: ["status", "summary", "missingDocs", "nextStep", "isEmergency"],
};

const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  httpOptions: { apiVersion: "v1beta" },
});

function redactSensitiveNumbers(text) {
  return String(text || "")
    .replace(/\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b/g, "[ID REDACTED]")
    .replace(/\b[A-Za-z]\d{7}\b/g, "[ID REDACTED]")
    .replace(/\b[A-Za-z]{5}\d{4}[A-Za-z]\b/g, "[ID REDACTED]")
    .replace(/\b\d{9,}\b/g, "[ID REDACTED]");
}

function buildNormalizedResponse(raw, fallbackLang) {
  const isHinglish = fallbackLang === "hinglish";
  const status = ALLOWED_STATUSES.has(raw?.status) ? raw.status : "REFUSAL";
  const summary =
    typeof raw?.summary === "string" && raw.summary.trim()
      ? raw.summary.trim()
      : isHinglish
        ? "Maaf kijiye, main is request ko abhi check nahi kar paaya."
        : "Sorry, I could not verify that request right now.";
  const missingDocs = Array.isArray(raw?.missingDocs)
    ? raw.missingDocs.filter((item) => typeof item === "string" && item.trim())
    : [];
  const nextStep =
    typeof raw?.nextStep === "string" && raw.nextStep.trim()
      ? raw.nextStep.trim()
      : isHinglish
        ? "Kripya official portal par jaakar requirements check karein."
        : "Please check the official portal for full requirements.";
  const isEmergency = Boolean(raw?.isEmergency);

  return {
    status,
    summary,
    missingDocs,
    nextStep,
    isEmergency,
  };
}

function buildSystemPrompt(checklist, needKey, lang) {
  const languageInstruction =
    lang === "hinglish"
      ? 'Respond in simple, friendly Hinglish written ONLY in English script (Roman Hindi + simple English words). Do NOT use Devanagari script.'
      : "Respond in simple, clear, friendly English.";

  return [
    "You are a helpful Scholarship & Passport Voice Assistant for India.",
    languageInstruction,
    "",
    "Strict rules:",
    "1. Never ask for, repeat, echo, or store Aadhaar numbers, passport numbers, PAN numbers, bank account numbers, or any other ID numbers.",
    "2. Never guarantee eligibility, approval, or scholarship/passport issuance.",
    "3. If the user mentions an emergency (such as a lost or stolen passport, police matter, medical emergency, or urgent travel/crisis), set isEmergency to true and give a calm, clear urgent next step.",
    "4. If the user's request is out of scope (not related to the selected scholarship or passport document checklist), set status to \"REFUSAL\", leave missingDocs as [], and briefly explain that you only help with scholarship and passport document checklists.",
    "5. Compare what the user says they have against the required items in the checklist below. List only missing or unclear required documents (and relevant optional ones only if the user explicitly asks about them) in missingDocs.",
    "6. If all required documents appear ready and it is not out of scope, set status to \"ALL GOOD\" and missingDocs to []. If any required document is missing or unclear, set status to \"NEEDS ATTENTION\".",
    "7. Keep summary short and spoken-friendly (1-2 brief sentences suitable for text-to-speech).",
    "8. Always include the official URL in nextStep when helpful.",
    "",
    `Selected service key: ${needKey}`,
    "Official checklist JSON:",
    JSON.stringify(checklist, null, 2),
    "",
    "Return ONLY valid JSON with these exact keys and nothing else:",
    "{",
    '  "status": "ALL GOOD" | "NEEDS ATTENTION" | "REFUSAL",',
    '  "summary": "short spoken-friendly sentence",',
    '  "missingDocs": ["document name"],',
    '  "nextStep": "clear actionable next step",',
    '  "isEmergency": false',
    "}",
  ].join("\n");
}

app.post("/api/check-docs", async (req, res) => {
  try {
    const { need, userText, lang } = req.body ?? {};
    const normalizedLang = lang === "hinglish" ? "hinglish" : "en";
    const needKey = String(need || "").trim().toLowerCase();

    if (!process.env.GEMINI_API_KEY) {
      return res.status(500).json({
        error: "GEMINI_API_KEY is not configured in .env.",
      });
    }

    const packRaw = await readFile(PACK_PATH, "utf-8");
    const pack = JSON.parse(packRaw);
    const checklist = pack[needKey];

    if (!checklist) {
      return res.json(
        buildNormalizedResponse(
          {
            status: "REFUSAL",
            summary:
              normalizedLang === "hinglish"
                ? "Main sirf scholarship aur passport documents ke baare mein madad kar sakta hoon."
                : "I can only help check documents for scholarship and passport applications.",
            missingDocs: [],
            nextStep:
              normalizedLang === "hinglish"
                ? "Kripya scholarship ya passport select karke dobara poochein."
                : "Please select either scholarship or passport and try again.",
            isEmergency: false,
          },
          normalizedLang,
        ),
      );
    }

    const safeUserText = redactSensitiveNumbers(userText).trim();
    if (!safeUserText) {
      return res.json(
        buildNormalizedResponse(
          {
            status: "NEEDS ATTENTION",
            summary:
              normalizedLang === "hinglish"
                ? "Kripya batayein ki aapke paas abhi kaun se documents hain."
                : "Please tell me which documents you currently have.",
            missingDocs: [],
            nextStep:
              normalizedLang === "hinglish"
                ? `Official checklist dekhne ke liye ${checklist.url} visit karein.`
                : `Visit ${checklist.url} to view the official checklist.`,
            isEmergency: false,
          },
          normalizedLang,
        ),
      );
    }

    const interaction = await ai.interactions.create({
      model: GEMINI_MODEL,
      system_instruction: buildSystemPrompt(checklist, needKey, normalizedLang),
      input: safeUserText,
      store: false,
      response_format: {
        type: "text",
        mime_type: "application/json",
        schema: RESPONSE_SCHEMA,
      },
    });

    const content = interaction.output_text || "{}";
    const parsed = JSON.parse(content);
    const result = buildNormalizedResponse(parsed, normalizedLang);

    return res.json(result);
  } catch (error) {
    console.error("Error in /api/check-docs:", error?.message || error);
    return res.status(500).json({
      error: "Failed to check documents. Please try again.",
    });
  }
});

function sanitizeTextForSpeech(text) {
  return redactSensitiveNumbers(text)
    .replace(/https?:\/\/[^\s<>()]+?(?=[.,;!?]*(?:\s|$))/gi, "")
    .replace(/[*•#`~_]+/g, " ")
    .replace(/\s+([.,;!?])/g, "$1")
    .replace(/\s{2,}/g, " ")
    .trim()
    .slice(0, 1200);
}

app.post("/api/tts", async (req, res) => {
  const startedAt = Date.now();
  try {
    const { text, lang } = req.body ?? {};
    const normalizedLang = lang === "hinglish" ? "hinglish" : "en";
    const safeText = sanitizeTextForSpeech(text);

    if (!safeText) {
      return res.status(400).json({
        error: "Text is required for text-to-speech.",
      });
    }

    const voice =
      normalizedLang === "hinglish" ? EDGE_TTS_VOICE_HINGLISH : EDGE_TTS_VOICE_EN;
    const edgeLang = normalizedLang === "hinglish" ? "hi-IN" : "en-IN";

    const tts = new EdgeTTS({
      voice,
      lang: edgeLang,
      outputFormat: EDGE_TTS_FORMAT,
      timeout: 15000,
    });

    const audioChunks = [];
    for await (const chunk of tts.streamAudio(safeText)) {
      if (Buffer.isBuffer(chunk)) {
        audioChunks.push(chunk);
      }
    }

    const mp3Buffer = Buffer.concat(audioChunks);
    if (mp3Buffer.length === 0) {
      return res.status(502).json({
        error: "No audio data returned from TTS service.",
      });
    }

    const elapsedMs = Date.now() - startedAt;
    console.log(
      `TTS node-edge-tts (${voice}) ok in ${elapsedMs}ms (${mp3Buffer.length} bytes)`,
    );

    res.setHeader("Content-Type", "audio/mpeg");
    res.setHeader("Content-Length", String(mp3Buffer.length));
    res.setHeader("Cache-Control", "no-store");
    return res.status(200).send(mp3Buffer);
  } catch (error) {
    console.error("Error in /api/tts:", error?.message || error);
    return res.status(500).json({
      error: "Failed to synthesize speech. Please try again.",
    });
  }
});

app.get("/", (req, res) => {
  res.sendFile(path.join(__dirname, "public", "voice_agent.html"));
});

app.get("/health", (req, res) => {
  res.json({ ok: true });
});

app.listen(PORT, "0.0.0.0", () => {
  console.log(`Server listening on 0.0.0.0:${PORT}`);
});
