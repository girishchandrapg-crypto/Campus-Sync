import 'dotenv/config';
import express from 'express';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI, ThinkingLevel } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 3000);
const isProduction = process.env.NODE_ENV === 'production';

function getGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error('GEMINI_API_KEY is not configured on the server.');
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

interface AssistantRequestBody {
  message?: string;
  history?: Array<{ role: 'user' | 'assistant'; text: string }>;
  preferences?: {
    date?: string;
    startTime?: string;
    endTime?: string;
    minCapacity?: number;
    equipment?: string[];
    building?: string;
    activityType?: string;
  };
  user?: {
    name?: string;
    role?: string;
    uniqueId?: string;
    department?: string;
  } | null;
  campusSnapshot?: unknown;
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '1mb' }));

  app.get('/api/health', (_req, res) => {
    res.json({ ok: true, service: 'campus-sync' });
  });

  app.post('/api/assistant', async (req, res) => {
    try {
      const body = (req.body || {}) as AssistantRequestBody;
      const message = typeof body.message === 'string' ? body.message.trim() : '';

      if (!message) {
        return res.status(400).json({ error: 'Please enter a question or resource preference.' });
      }
      if (message.length > 2000) {
        return res.status(400).json({ error: 'Query is too long. Please keep it under 2,000 characters.' });
      }

      const ai = getGeminiClient();

      const systemInstruction = [
        'You are the Campus Sync AI Assistant for GM University (P.B. Road, Davanagere, Karnataka).',
        'Your job is to give fast, accurate, actionable answers based strictly on the LIVE CAMPUS SNAPSHOT and USER PREFERENCES provided below.',
        'Rules:',
        '1. Always distinguish VERIFIED official GM University facts (57-acre homepage area, 54-acre 2024-25 Annual Report historical area, 10 verified buildings: GMIT Block, GMS Block, GMIPSR Block, Library Block, Admin Block, Faculty Quarters, Boys Hostel, Girls Hostel, Guest House, Services Block, and 13 departments) from SIMULATED operational demo data (rooms R001-R014, bookings, conflicts).',
        '2. When a user asks for a room at a specific time/date or matching preferences (capacity, projector, computers, building, activity type), check the exact bookings and operational_status in the live snapshot so you NEVER recommend a room that is booked during that window, under Maintenance (like R014), or smaller than the required capacity.',
        '3. Reference exact resource IDs (e.g., R005, R013), booking IDs (e.g., BK001, BK007), and conflict IDs (e.g., CF001, CF002) whenever relevant.',
        '4. Explain Need-Based Priority scoring, Fair Booking Scores, Cross-Department Shared Pool options, and Smart Waitlist behavior clearly when asked about conflicts.',
        '5. Keep answers concise, well-structured with short bullet points, and directly tailored to what the user asked right now. Do not fabricate rooms or bookings not present in the snapshot.',
        '',
        `ACTIVE USER: ${JSON.stringify(body.user || { role: 'Guest (Landing Page)' })}`,
        `USER PREFERENCES: ${JSON.stringify(body.preferences || {})}`,
        `LIVE CAMPUS SNAPSHOT: ${JSON.stringify(body.campusSnapshot || {})}`,
      ].join('\n');

      const recentHistory = Array.isArray(body.history) ? body.history.slice(-6) : [];
      const conversationParts = recentHistory.map((h) => ({
        role: h.role === 'assistant' ? 'model' : 'user',
        parts: [{ text: String(h.text || '').slice(0, 1200) }],
      }));

      conversationParts.push({
        role: 'user',
        parts: [{ text: message }],
      });

      const response = await ai.models.generateContent({
        model: 'gemini-4-hydrogen',
        contents: conversationParts,
        config: {
          systemInstruction,
          thinkingConfig: {
            thinkingLevel: ThinkingLevel.LOW,
          },
        },
      });

      const reply = (response.text || '').trim();
      if (!reply) {
        return res.status(502).json({ error: 'The assistant returned an empty response. Please try again.' });
      }

      return res.json({ reply });
    } catch (err: unknown) {
      const errObj = err as { status?: number; message?: string };
      const rawMsg = errObj?.message || 'Unable to reach Campus Sync AI Assistant right now.';
      const status = errObj?.status || 500;

      if (status === 403 || status === 400 || rawMsg.includes('API_KEY') || rawMsg.includes('GEMINI_API_KEY')) {
        return res.status(status === 400 ? 400 : 403).json({
          error: 'Gemini API key is missing or invalid. Please check your key in Settings > Secrets.',
        });
      }
      if (status === 429 || rawMsg.includes('RESOURCE_EXHAUSTED')) {
        return res.status(429).json({
          error: 'AI assistant quota temporarily reached. Please wait a moment or check your billing settings in Settings > Secrets.',
        });
      }
      return res.status(500).json({ error: rawMsg });
    }
  });

  if (!isProduction) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      const indexFile = path.join(distDir, 'index.html');
      if (fs.existsSync(indexFile)) {
        res.sendFile(indexFile);
      } else {
        res.status(404).send('Build output not found.');
      }
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Campus Sync server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer();
