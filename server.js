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
const ALLOWED_SOURCE_TYPES = new Set(["web", "document", "database", "api"]);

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

function sanitizeHttpUrl(rawUrl) {
  if (typeof rawUrl !== "string") {
    return undefined;
  }
  const trimmed = rawUrl.trim();
  if (!trimmed) {
    return undefined;
  }
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol === "http:" || parsed.protocol === "https:") {
      return parsed.href;
    }
  } catch {
    return undefined;
  }
  return undefined;
}

function sanitizeSources(rawSources) {
  if (!Array.isArray(rawSources)) {
    return [];
  }
  const sanitized = [];
  for (let i = 0; i < rawSources.length; i += 1) {
    const item = rawSources[i];
    if (!item || typeof item !== "object") {
      continue;
    }
    const title = typeof item.title === "string" ? item.title.trim() : "";
    if (!title) {
      continue;
    }
    const id =
      typeof item.id === "string" && item.id.trim()
        ? item.id.trim()
        : `source-${i + 1}`;
    const sourceType = ALLOWED_SOURCE_TYPES.has(item.sourceType)
      ? item.sourceType
      : "document";
    const safeUrl = sanitizeHttpUrl(item.url);
    const entry = {
      id,
      title,
      sourceType,
    };
    if (safeUrl) {
      entry.url = safeUrl;
    }
    if (typeof item.snippet === "string" && item.snippet.trim()) {
      entry.snippet = item.snippet.trim();
    }
    if (typeof item.section === "string" && item.section.trim()) {
      entry.section = item.section.trim();
    }
    if (typeof item.page === "string" && item.page.trim()) {
      entry.page = item.page.trim();
    } else if (typeof item.page === "number" && Number.isFinite(item.page)) {
      entry.page = String(item.page);
    }
    if (
      typeof item.score === "number" &&
      Number.isFinite(item.score) &&
      item.score >= 0 &&
      item.score <= 1
    ) {
      entry.score = Math.round(item.score * 100) / 100;
    }
    sanitized.push(entry);
  }
  return sanitized;
}

function computeChecklistMatchScore(checklist, userText) {
  const items = Array.isArray(checklist?.required) ? checklist.required : [];
  const lowerText = String(userText || "").toLowerCase();
  if (items.length === 0 || !lowerText.trim()) {
    return 0.75;
  }
  const stopWords = new Set([
    "the",
    "and",
    "for",
    "from",
    "with",
    "your",
    "have",
    "only",
    "proof",
    "document",
    "accepted",
    "official",
    "applicable",
    "current",
  ]);
  let matchedCount = 0;
  for (const item of items) {
    const words = String(item?.name || "")
      .toLowerCase()
      .replace(/[^a-z0-9\s]/g, " ")
      .split(/\s+/)
      .filter((w) => w.length >= 4 && !stopWords.has(w));
    if (words.some((w) => lowerText.includes(w))) {
      matchedCount += 1;
    }
  }
  if (matchedCount === 0) {
    return 0.72;
  }
  return Math.min(0.99, Math.round((0.72 + (matchedCount / items.length) * 0.27) * 100) / 100);
}

function buildSourcesForChecklist(checklist, needKey, { status, missingDocs, userText } = {}) {
  if (!checklist || status === "REFUSAL") {
    return [];
  }

  const sources = [];
  const safeUrl = sanitizeHttpUrl(checklist.url);
  if (safeUrl) {
    sources.push({
      id: `${needKey}-official-portal`,
      title: checklist.title || needKey,
      url: safeUrl,
      section: checklist.office || "Official Government Portal",
      snippet: checklist.note || "Verify exact requirements directly on the official portal.",
      sourceType: "web",
      score: 1.0,
    });
  }

  const allItems = Array.isArray(checklist.required) ? checklist.required : [];
  const mandatoryCount = allItems.filter((item) => Boolean(item?.required)).length;
  const optionalCount = allItems.length - mandatoryCount;
  const missingList = Array.isArray(missingDocs) ? missingDocs.filter(Boolean) : [];
  const snippetParts = [
    `Checked against ${mandatoryCount} mandatory and ${optionalCount} optional checklist items.`,
  ];
  if (missingList.length > 0) {
    snippetParts.push(`Flagged missing/unclear: ${missingList.slice(0, 3).join(", ")}${missingList.length > 3 ? "…" : ""}.`);
  }

  sources.push({
    id: `${needKey}-kb-checklist`,
    title: `Kagaz AI Knowledge Base — ${checklist.title || needKey} Checklist`,
    section: `pack.json › ${needKey}.required`,
    snippet: snippetParts.join(" "),
    sourceType: "document",
    score: computeChecklistMatchScore(checklist, userText),
  });

  return sanitizeSources(sources);
}

function buildFallbackKnowledgeBaseSources(pack) {
  const entries = [];
  for (const [key, checklist] of Object.entries(pack || {})) {
    const safeUrl = sanitizeHttpUrl(checklist?.url);
    if (!safeUrl) {
      continue;
    }
    entries.push({
      id: `kb-${key}`,
      title: checklist?.title || key,
      url: safeUrl,
      section: checklist?.office || "Official Portal",
      snippet: checklist?.note || "Official reference portal.",
      sourceType: "web",
    });
  }
  return sanitizeSources(entries);
}

function buildNormalizedResponse(raw, fallbackLang, sources = []) {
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
    sources: sanitizeSources(sources),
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
          [],
        ),
      );
    }

    const safeUserText = redactSensitiveNumbers(userText).trim();
    if (!safeUserText) {
      const promptSources = buildSourcesForChecklist(checklist, needKey, {
        status: "NEEDS ATTENTION",
        missingDocs: [],
        userText: "",
      });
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
          promptSources,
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
    const normalized = buildNormalizedResponse(parsed, normalizedLang);
    const sources = buildSourcesForChecklist(checklist, needKey, {
      status: normalized.status,
      missingDocs: normalized.missingDocs,
      userText: safeUserText,
    });

    return res.json({
      ...normalized,
      sources,
    });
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

app.get("/api/sources", async (req, res) => {
  try {
    const packRaw = await readFile(PACK_PATH, "utf-8");
    const pack = JSON.parse(packRaw);
    return res.json({
      sources: buildFallbackKnowledgeBaseSources(pack),
    });
  } catch (error) {
    console.error("Error in /api/sources:", error?.message || error);
    return res.status(500).json({
      sources: [],
      error: "Failed to load knowledge base references.",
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
