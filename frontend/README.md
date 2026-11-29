# TeluguSpeech-AI frontend

The React 19 + TypeScript + Vite workspace is the modern interface for the
existing Starlette Telugu speech transcription service. It supports English,
తెలుగు (Telugu), and हिन्दी (Hindi) interface text; the ASR capability remains
Telugu speech recognition.

The interface includes dynamic audio-format guidance, the existing 15 MiB upload
limit, editable transcripts, TXT download, copy, transcription metadata,
transcription and translation cancellation controls, 17 interface locales,
native-script editing and persisted system/light/dark theme preferences.
Translation exposes 21 user-facing target options; `mni-mtei` and `sat` are
excluded from selectors while retained in the canonical backend registry.
The original Jinja interface remains available at `/classic`.

From this directory:

```bash
npm run dev       # Vite on :5173; proxies API requests to Starlette on :8000
npm run typecheck # strict TypeScript check
npm run test      # Vitest + React Testing Library
npm run build     # production files in dist/, served by Starlette at /
```
