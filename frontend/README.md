# TeluguSpeech-AI frontend

The React 19 + TypeScript + Vite workspace is the modern interface for the
existing Starlette Telugu speech transcription service. It supports English,
తెలుగు (Telugu), and हिन्दी (Hindi) interface text; the ASR capability remains
Telugu speech recognition.

The interface includes dynamic audio-format guidance, the existing 15 MB upload
limit, editable Telugu transcripts, TXT download, copy, transcription metadata,
and persisted system/light/dark theme and interface-language preferences. The original
Jinja interface remains available at `/classic`.

From this directory:

```bash
npm run dev       # Vite on :5173; proxies API requests to Starlette on :8000
npm run typecheck # strict TypeScript check
npm run test      # Vitest + React Testing Library
npm run build     # production files in dist/, served by Starlette at /
```
