import crypto from 'crypto';
import {GoogleGenAI, Type} from '@google/genai';
import dotenv from 'dotenv';
import express from 'express';
import type {NextFunction, Request, Response} from 'express';
import fs from 'fs';
import path from 'path';
import {fileURLToPath} from 'url';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const IS_PROD = process.env.NODE_ENV === 'production';

function getApiClients() {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) return null;
  const ai = new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {'User-Agent': 'aistudio-build'},
    },
  });
  const ttsAi = new GoogleGenAI({
    apiKey,
    apiVersion: 'v1beta',
    httpOptions: {
      headers: {'User-Agent': 'aistudio-build'},
    },
  });
  return {ai, ttsAi};
}

const clients = getApiClients();

// Bounded in-memory cache for generated WAV audio (no disk writes, no PII)
const TTS_CACHE_MAX = 500;
const ttsCache = new Map<string, string>();
let liteTtsCooldownUntil = 0;

function isQuotaError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err ?? '');
  return msg.includes('429') || msg.includes('RESOURCE_EXHAUSTED') || msg.toLowerCase().includes('quota');
}

function setCache(key: string, base64Wav: string) {
  if (ttsCache.size >= TTS_CACHE_MAX) {
    const oldestKey = ttsCache.keys().next().value;
    if (oldestKey) ttsCache.delete(oldestKey);
  }
  ttsCache.set(key, base64Wav);
}

// Lightweight sliding-window rate limiter per IP
const rateBuckets = new Map<string, {count: number; resetAt: number}>();
const RATE_WINDOW_MS = 60_000;
const RATE_MAX_REQ = 45;

function apiRateLimiter(req: Request, res: Response, next: NextFunction) {
  const ip = req.ip || 'local';
  const now = Date.now();
  const bucket = rateBuckets.get(ip);
  if (!bucket || now > bucket.resetAt) {
    rateBuckets.set(ip, {count: 1, resetAt: now + RATE_WINDOW_MS});
    next();
    return;
  }
  if (bucket.count >= RATE_MAX_REQ) {
    res.status(429).json({
      error: 'Troppe richieste audio ravvicinate. Attendi qualche secondo e riprova.',
    });
    return;
  }
  bucket.count += 1;
  next();
}

const ALLOWED_AUDIO_MIME_BASES = new Set([
  'audio/webm',
  'audio/ogg',
  'audio/mp4',
  'audio/wav',
  'audio/mpeg',
  'audio/mp3',
]);

function normalizeAudioMime(raw: unknown): string | null {
  if (typeof raw !== 'string') return null;
  const base = raw.split(';')[0].trim().toLowerCase();
  if (!ALLOWED_AUDIO_MIME_BASES.has(base)) return null;
  return base === 'audio/mp3' ? 'audio/mpeg' : base;
}

interface DialogueTurnInput {
  voiceRole: 'A' | 'B';
  text: string;
}

// Ephemeral in-memory store for direct device-to-device progress handoff (no DB, no disk, 10-min TTL, single-use)
const TRANSFER_TTL_MS = 10 * 60 * 1000;
const MAX_ACTIVE_TRANSFERS = 500;
const TRANSFER_ALPHABET = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789';
const VALID_KNOWLEDGE_LEVELS = new Set(['da_zero', 'principiante', 'intermedio', 'padronanza']);
const VALID_PRONUNCIATION_OUTCOMES = new Set(['corretta', 'migliorabile', 'da_ripetere']);

interface TransferEntry {
  payload: Record<string, unknown>;
  cancelToken: string;
  expiresAt: number;
}

const transferStore = new Map<string, TransferEntry>();
const transferRateBuckets = new Map<string, {count: number; resetAt: number}>();

function transferRateLimiter(req: Request, res: Response, next: NextFunction) {
  const ip = req.ip || 'local';
  const now = Date.now();
  const bucket = transferRateBuckets.get(ip);
  if (!bucket || now > bucket.resetAt) {
    transferRateBuckets.set(ip, {count: 1, resetAt: now + 60_000});
    next();
    return;
  }
  if (bucket.count >= 15) {
    res.status(429).json({
      error: 'Troppi tentativi di trasferimento ravvicinati. Attendi un minuto e riprova.',
    });
    return;
  }
  bucket.count += 1;
  next();
}

function purgeExpiredTransfers(now: number = Date.now()) {
  for (const [key, entry] of transferStore.entries()) {
    if (entry.expiresAt <= now) {
      transferStore.delete(key);
    }
  }
}

function generateTransferCode(): string {
  let raw = '';
  for (let i = 0; i < 8; i++) {
    raw += TRANSFER_ALPHABET[crypto.randomInt(0, TRANSFER_ALPHABET.length)];
  }
  return `${raw.slice(0, 4)}-${raw.slice(4)}`;
}

function normalizeTransferCode(raw: unknown): string | null {
  if (typeof raw !== 'string') return null;
  const cleaned = raw.toUpperCase().replace(/[^A-Z0-9]/g, '');
  if (cleaned.length !== 8) return null;
  for (const ch of cleaned) {
    if (!TRANSFER_ALPHABET.includes(ch)) return null;
  }
  return `${cleaned.slice(0, 4)}-${cleaned.slice(4)}`;
}

function sanitizeTransferProgress(input: unknown): Record<string, unknown> | null {
  if (!input || typeof input !== 'object' || Array.isArray(input)) return null;
  const obj = input as Record<string, unknown>;

  const safeSrs: Record<string, unknown> = {};
  if (obj.srs && typeof obj.srs === 'object' && !Array.isArray(obj.srs)) {
    let count = 0;
    for (const [key, val] of Object.entries(obj.srs as Record<string, unknown>)) {
      if (count >= 500) break;
      if (typeof key !== 'string' || key.length > 64 || !/^[a-zA-Z0-9_-]+$/.test(key)) continue;
      if (key === '__proto__' || key === 'constructor' || key === 'prototype') continue;
      if (!val || typeof val !== 'object' || Array.isArray(val)) continue;
      const r = val as Record<string, unknown>;
      const level = VALID_KNOWLEDGE_LEVELS.has(String(r.level)) ? String(r.level) : 'da_zero';
      const entry: Record<string, unknown> = {
        itemId: key,
        level,
        repetitions: typeof r.repetitions === 'number' && Number.isFinite(r.repetitions) ? Math.max(0, Math.min(999, Math.round(r.repetitions))) : 0,
        easeFactor: typeof r.easeFactor === 'number' && Number.isFinite(r.easeFactor) ? Math.max(1.3, Math.min(3.0, Number(r.easeFactor.toFixed(2)))) : 2.5,
        intervalDays: typeof r.intervalDays === 'number' && Number.isFinite(r.intervalDays) ? Math.max(0, Math.min(3650, Math.round(r.intervalDays))) : 0,
        nextReviewAt: typeof r.nextReviewAt === 'number' && Number.isFinite(r.nextReviewAt) ? Math.max(0, Math.round(r.nextReviewAt)) : 0,
        lastReviewedAt: typeof r.lastReviewedAt === 'number' && Number.isFinite(r.lastReviewedAt) ? Math.max(0, Math.round(r.lastReviewedAt)) : 0,
        seenDiscovery: Boolean(r.seenDiscovery),
        lapseCount: typeof r.lapseCount === 'number' && Number.isFinite(r.lapseCount) ? Math.max(0, Math.min(999, Math.round(r.lapseCount))) : 0,
      };
      if (typeof r.lastPronunciationOutcome === 'string' && VALID_PRONUNCIATION_OUTCOMES.has(r.lastPronunciationOutcome)) {
        entry.lastPronunciationOutcome = r.lastPronunciationOutcome;
      }
      safeSrs[key] = entry;
      count += 1;
    }
  }

  const completedDialogues = Array.isArray(obj.completedDialogues)
    ? obj.completedDialogues
        .filter((d): d is string => typeof d === 'string' && d.length <= 64 && /^[a-zA-Z0-9_-]+$/.test(d))
        .slice(0, 200)
    : [];

  const cyrillicMasteredIds = Array.isArray(obj.cyrillicMasteredIds)
    ? obj.cyrillicMasteredIds
        .filter((c): c is string => typeof c === 'string' && c.length <= 64 && /^[a-zA-Z0-9_-]+$/.test(c))
        .slice(0, 100)
    : [];

  const rawPrefs =
    obj.preferences && typeof obj.preferences === 'object' && !Array.isArray(obj.preferences)
      ? (obj.preferences as Record<string, unknown>)
      : {};

  return {
    version: 1,
    packId: 'it-sr',
    initialLevelSet: Boolean(obj.initialLevelSet),
    startingLevel: VALID_KNOWLEDGE_LEVELS.has(String(obj.startingLevel))
      ? String(obj.startingLevel)
      : 'da_zero',
    srs: safeSrs,
    completedDialogues,
    cyrillicMasteredIds,
    preferences: {
      theme: rawPrefs.theme === 'paper_light' ? 'paper_light' : 'crt_dark',
      alwaysShowCyrillic: Boolean(rawPrefs.alwaysShowCyrillic),
      autoPlayAudio: Boolean(rawPrefs.autoPlayAudio),
      slowAudioDefault: Boolean(rawPrefs.slowAudioDefault),
      activePackId: 'it-sr',
    },
  };
}

async function startServer() {
  const app = express();
  app.set('trust proxy', 1);

  // Baseline security headers (preserving iframe compatibility for AI Studio preview)
  app.use((_req, res, next) => {
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('Referrer-Policy', 'same-origin');
    res.setHeader('Permissions-Policy', 'camera=(), geolocation=(), microphone=(self)');
    next();
  });

  // Scoped CORS for Capacitor standalone APK origins calling remote /api endpoints
  app.use('/api', (req: Request, res: Response, next: NextFunction) => {
    const origin = typeof req.headers.origin === 'string' ? req.headers.origin : '';
    const appOrigin = process.env.APP_URL ? process.env.APP_URL.replace(/\/+$/, '') : '';
    const isAllowedOrigin =
      /^https?:\/\/localhost(:\d+)?$/.test(origin) ||
      origin === 'capacitor://localhost' ||
      origin === 'ionic://localhost' ||
      (appOrigin !== '' && origin === appOrigin);

    if (isAllowedOrigin) {
      res.setHeader('Access-Control-Allow-Origin', origin);
      res.setHeader('Vary', 'Origin');
      res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
      res.setHeader('Access-Control-Allow-Headers', 'Content-Type');
    }

    if (req.method === 'OPTIONS') {
      res.status(204).end();
      return;
    }
    next();
  });

  app.use('/api', express.json({limit: '4mb'}));
  app.use('/api', apiRateLimiter);

  app.get('/api/health', (_req, res) => {
    res.json({
      ok: true,
      speechAvailable: Boolean(clients),
    });
  });

  app.post('/api/transfer', transferRateLimiter, (req: Request, res: Response) => {
    purgeExpiredTransfers();
    if (transferStore.size >= MAX_ACTIVE_TRANSFERS) {
      const oldest = transferStore.keys().next().value;
      if (oldest) transferStore.delete(oldest);
    }

    const body = req.body as Record<string, unknown> | undefined;
    const sanitized = sanitizeTransferProgress(body?.progress);
    if (!sanitized) {
      res.status(400).json({error: 'Dati di salvataggio non validi.'});
      return;
    }

    if (JSON.stringify(sanitized).length > 250_000) {
      res.status(413).json({error: 'Salvataggio troppo grande per il trasferimento rapido.'});
      return;
    }

    let code = generateTransferCode();
    while (transferStore.has(code)) {
      code = generateTransferCode();
    }

    const cancelToken = crypto.randomBytes(16).toString('hex');
    const expiresAt = Date.now() + TRANSFER_TTL_MS;
    transferStore.set(code, {
      payload: sanitized,
      cancelToken,
      expiresAt,
    });

    res.json({code, expiresAt, cancelToken});
  });

  app.post('/api/transfer/claim', transferRateLimiter, (req: Request, res: Response) => {
    purgeExpiredTransfers();
    const body = req.body as Record<string, unknown> | undefined;
    const code = normalizeTransferCode(body?.code);
    if (!code) {
      res.status(400).json({error: 'Formato codice non valido. Inserisci gli 8 caratteri.'});
      return;
    }

    const entry = transferStore.get(code);
    if (!entry || entry.expiresAt <= Date.now()) {
      transferStore.delete(code);
      res.status(404).json({
        error: 'Codice non trovato, già utilizzato oppure scaduto. Generane uno nuovo dal primo dispositivo.',
      });
      return;
    }

    // Single-use burn-after-read
    transferStore.delete(code);
    res.json({progress: entry.payload});
  });

  app.post('/api/transfer/cancel', transferRateLimiter, (req: Request, res: Response) => {
    purgeExpiredTransfers();
    const body = req.body as Record<string, unknown> | undefined;
    const code = normalizeTransferCode(body?.code);
    const cancelToken = typeof body?.cancelToken === 'string' ? body.cancelToken : '';
    if (!code || !cancelToken) {
      res.status(400).json({ok: false});
      return;
    }

    const entry = transferStore.get(code);
    if (entry) {
      const a = Buffer.from(entry.cancelToken, 'utf8');
      const b = Buffer.from(cancelToken, 'utf8');
      if (a.length === b.length && crypto.timingSafeEqual(a, b)) {
        transferStore.delete(code);
      }
    }
    res.json({ok: true});
  });

  app.post('/api/audio/tts', async (req: Request, res: Response) => {
    if (!clients) {
      res.status(503).json({
        error: 'Servizio vocale server non configurato. L’app userà la voce locale del dispositivo.',
      });
      return;
    }

    const body = req.body as Record<string, unknown> | undefined;
    if (!body || typeof body !== 'object') {
      res.status(400).json({error: 'Richiesta audio non valida.'});
      return;
    }

    const slow = Boolean(body.slow);
    const rawText = typeof body.text === 'string' ? body.text.trim() : '';
    const rawTurns = Array.isArray(body.turns) ? body.turns : null;

    try {
      if (rawTurns && rawTurns.length >= 2 && rawTurns.length <= 6) {
        const turns: DialogueTurnInput[] = [];
        for (const t of rawTurns) {
          if (!t || typeof t !== 'object') {
            res.status(400).json({error: 'Turno di dialogo non valido.'});
            return;
          }
          const rec = t as Record<string, unknown>;
          const text = typeof rec.text === 'string' ? rec.text.trim() : '';
          const voiceRole = rec.voiceRole === 'B' ? 'B' : 'A';
          if (!text || text.length > 260) {
            res.status(400).json({error: 'Testo del dialogo non valido o troppo lungo.'});
            return;
          }
          turns.push({voiceRole, text});
        }

        const cacheKey = `dlg:${slow ? 'slow' : 'norm'}:${turns.map((t) => `${t.voiceRole}:${t.text}`).join('|')}`;
        const cached = ttsCache.get(cacheKey);
        if (cached) {
          res.json({audioBase64: cached, mimeType: 'audio/wav'});
          return;
        }

        const speedNote = slow
          ? 'Speak clearly at a slow, deliberate learner pace in natural Serbian (Ekavian).'
          : 'Speak naturally and clearly in Serbian (Ekavian).';

        const parts = turns.map((t) => ({
          text: `${t.voiceRole === 'A' ? 'SpeakerA' : 'SpeakerB'}: ${t.text}`,
          speechMetadata: {
            speaker: t.voiceRole === 'A' ? 'SpeakerA' : 'SpeakerB',
            style: speedNote,
          },
        }));

        const response = await clients.ttsAi.models.generateContent({
          model: 'gemini-3.8-flash-tts',
          contents: [{role: 'user', parts}],
          config: {
            responseModalities: ['AUDIO'],
            speechConfig: {
              multiSpeakerVoiceConfig: {
                speakerVoiceConfigs: [
                  {
                    speaker: 'SpeakerA',
                    voiceConfig: {prebuiltVoiceConfig: {voiceName: 'Puck'}},
                  },
                  {
                    speaker: 'SpeakerB',
                    voiceConfig: {prebuiltVoiceConfig: {voiceName: 'Kore'}},
                  },
                ],
              },
            },
          },
        });

        const base64Audio = response.candidates?.[0]?.content?.parts?.[0]?.inlineData?.data;
        if (!base64Audio) {
          res.status(502).json({error: 'Audio del dialogo non disponibile al momento.'});
          return;
        }
        setCache(cacheKey, base64Audio);
        res.json({audioBase64: base64Audio, mimeType: 'audio/wav'});
        return;
      }

      if (!rawText || rawText.length > 400) {
        res.status(400).json({error: 'Testo da pronunciare non valido (1-400 caratteri).'});
        return;
      }

      const cacheKey = `single:${slow ? 'slow' : 'norm'}:${rawText}`;
      const cached = ttsCache.get(cacheKey);
      if (cached) {
        res.json({audioBase64: cached, mimeType: 'audio/wav'});
        return;
      }

      const requestSingleTts = async (model: string): Promise<string | undefined> => {
        const response = await clients.ttsAi.models.generateContent({
          model,
          contents: [
            {
              role: 'user',
              parts: [
                {
                  text: rawText,
                  speechMetadata: {
                    style: slow
                      ? 'Speak very clearly and slowly in standard Serbian (Ekavian) for a language beginner.'
                      : 'Speak clearly and naturally in standard Serbian (Ekavian).',
                  },
                },
              ],
            },
          ],
          config: {
            responseModalities: ['AUDIO'],
            speechConfig: {
              voiceConfig: {
                prebuiltVoiceConfig: {voiceName: 'Kore'},
              },
            },
          },
        });
        return response.candidates?.[0]?.content?.parts?.[0]?.inlineData?.data;
      };

      let base64Audio: string | undefined;
      if (Date.now() >= liteTtsCooldownUntil) {
        try {
          base64Audio = await requestSingleTts('gemini-3.8-flash-lite-tts');
        } catch (liteErr) {
          if (isQuotaError(liteErr)) {
            liteTtsCooldownUntil = Date.now() + 30 * 60 * 1000;
          } else {
            console.warn('Lite TTS error, trying fallback model:', liteErr instanceof Error ? liteErr.message : 'Unknown');
          }
        }
      }

      if (!base64Audio) {
        base64Audio = await requestSingleTts('gemini-3.8-flash-tts');
      }

      if (!base64Audio) {
        res.status(502).json({error: 'Generazione audio non riuscita.'});
        return;
      }
      setCache(cacheKey, base64Audio);
      res.json({audioBase64: base64Audio, mimeType: 'audio/wav'});
    } catch (err) {
      console.error('TTS route error:', err instanceof Error ? err.message : 'Unknown error');
      if (isQuotaError(err)) {
        res.status(429).json({
          quotaExceeded: true,
          error: 'Quota giornaliera audio esaurita sul server. Uso della voce locale del dispositivo se disponibile.',
        });
        return;
      }
      res.status(502).json({
        error: 'Errore temporaneo nel servizio audio. Usa la sintesi vocale locale oppure riprova.',
      });
    }
  });

  app.post('/api/audio/pronunciation', async (req: Request, res: Response) => {
    if (!clients) {
      res.status(503).json({
        error: 'Verifica vocale server non configurata. Puoi saltare questo esercizio vocale.',
      });
      return;
    }

    const body = req.body as Record<string, unknown> | undefined;
    if (!body || typeof body !== 'object') {
      res.status(400).json({error: 'Dati audio mancanti.'});
      return;
    }

    const mimeType = normalizeAudioMime(body.mimeType);
    const audioBase64 = typeof body.audioBase64 === 'string' ? body.audioBase64.trim() : '';
    const targetSrLatin = typeof body.targetSrLatin === 'string' ? body.targetSrLatin.trim() : '';
    const targetMeaning = typeof body.targetMeaning === 'string' ? body.targetMeaning.trim() : '';

    if (!mimeType) {
      res.status(400).json({error: 'Formato audio non supportato.'});
      return;
    }
    if (!audioBase64 || audioBase64.length > 3_500_000 || !/^[A-Za-z0-9+/=]+$/.test(audioBase64)) {
      res.status(400).json({error: 'Registrazione audio non valida o troppo lunga.'});
      return;
    }
    if (!targetSrLatin || targetSrLatin.length > 200 || !targetMeaning || targetMeaning.length > 200) {
      res.status(400).json({error: 'Frase di riferimento non valida.'});
      return;
    }

    try {
      const response = await clients.ai.models.generateContent({
        model: 'gemini-4-hydrogen',
        contents: {
          parts: [
            {
              inlineData: {
                mimeType,
                data: audioBase64,
              },
            },
            {
              text: `Valuta la pronuncia serba di uno studente italiano principiante.
Frase bersaglio (serbo latino): "${targetSrLatin}"
Significato italiano: "${targetMeaning}"

Ascolta attentamente l'audio registrato:
1. Trascrivi ciò che hai sentito (in alfabeto latino serbo o descrizione se è silenzio/rumore).
2. Stabilisci se la pronuncia è "corretta" (chiara e comprensibile da un parlante serbo), "migliorabile" (comprensibile ma con suono incerto su consonanti come č/ć/š/ž/đ/h/r), oppure "da_ripetere" (parola diversa, silenzio o incomprensibile).
3. Scrivi un feedback breve, concreto e incoraggiante in italiano (max 2 frasi) e un consiglio fonetico pratico per italofoni (max 1 frase), senza alcun punteggio numerico.`,
            },
          ],
        },
        config: {
          responseMimeType: 'application/json',
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              outcome: {
                type: Type.STRING,
                enum: ['corretta', 'migliorabile', 'da_ripetere'],
                description: 'Esito complessivo della pronuncia.',
              },
              heardText: {
                type: Type.STRING,
                description: 'Trascrizione fedele di ciò che è stato pronunciato.',
              },
              feedbackIt: {
                type: Type.STRING,
                description: 'Valutazione breve in italiano.',
              },
              phoneticTipIt: {
                type: Type.STRING,
                description: 'Suggerimento articolatorio specifico per chi parla italiano.',
              },
            },
            required: ['outcome', 'heardText', 'feedbackIt', 'phoneticTipIt'],
          },
        },
      });

      const text = (response.text ?? '').trim();
      if (!text) {
        res.status(502).json({error: 'Nessun riscontro ricevuto dall’analisi vocale.'});
        return;
      }
      const parsed = JSON.parse(text) as {
        outcome: string;
        heardText: string;
        feedbackIt: string;
        phoneticTipIt: string;
      };
      const outcome =
        parsed.outcome === 'corretta' || parsed.outcome === 'migliorabile' || parsed.outcome === 'da_ripetere'
          ? parsed.outcome
          : 'migliorabile';

      res.json({
        outcome,
        heardText: String(parsed.heardText || ''),
        feedbackIt: String(parsed.feedbackIt || ''),
        phoneticTipIt: String(parsed.phoneticTipIt || ''),
      });
    } catch (err) {
      console.error('Pronunciation route error:', err instanceof Error ? err.message : 'Unknown error');
      res.status(502).json({
        error: 'Analisi della pronuncia non riuscita al momento. Puoi riprovare o saltare l’esercizio.',
      });
    }
  });

  if (!IS_PROD) {
    const {createServer: createViteServer} = await import('vite');
    const vite = await createViteServer({
      server: {middlewareMode: true},
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    if (fs.existsSync(distDir)) {
      app.use(express.static(distDir));
      app.get('*', (_req, res) => {
        res.sendFile(path.join(distDir, 'index.html'));
      });
    }
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Putnik SR server running on http://localhost:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
