# Troubleshooting

Verified guidance based on actual application behavior. Nothing here disables security checks or model integrity verification.

## Missing FFmpeg/FFprobe

M4A/AAC/OPUS require FFmpeg. The backend probes at startup; `/health` reports `ffmpeg_available` and the UI shows a localized warning. WAV, FLAC, OGG Vorbis and MP3 may still work via soundfile. Install FFmpeg on the host through the owner's normal system package process (not performed by the application).

## Missing ASR model artifacts

`BaselineASR.load` fails when the pinned Whisper checkpoint is absent; `/health` reports `model_loaded: false` and `load_error`. Reacquire the `vasista22/whisper-telugu-small` revision in `backend/configs/baseline.json` into the local cache. The app does not download weights at runtime (`local_files_only=true`).

## Missing translation environment or model artifacts

`/health` reports `translation.environment_available`, `worker_script_available` and per-artifact availability. Missing pieces make translation unavailable without disabling ASR. Create the separate environment and acquire the pinned IndicTrans2 safetensors plus the external acquisition manifest; the worker verifies all hashes before loading.

## Incomplete translation acquisition

`python scripts/acquire_indictrans2.py --models-dir <path> --verify-only` verifies an existing installation without network access. If it reports a missing file, checksum mismatch or missing manifest, rerun acquisition after confirming gated access with `hf auth login`; do not weaken worker integrity checks or overwrite weights manually.

## Translation unavailable

`POST /api/translate` returns `TRANSLATION_UNAVAILABLE` (503) when readiness checks fail. Check `/api/languages.translation_runtime` and `/health.translation` for the exact cause. Do not set `weights_only=False` or allowlist additional classes to bypass integrity checks.

## Unsupported audio

The app returns `UNSUPPORTED_FORMAT` (400) for unsupported containers or undecodable content. Check the container, the `/api/formats` list and FFmpeg availability. Invalid audio content is rejected before inference.

## Oversized uploads

Bodies above 15 MB are rejected by the ASGI middleware with a structured `413` JSON body `{"error_code":"TOO_LARGE",...}` (no request ID at middleware level). The frontend displays the localized "too large" message. Some HTTP clients may see a connection reset because the server rejects before the whole body is received; this is expected client-side behavior, not a server defect.

## Audio duration limits

Audio longer than 300 s returns `TOO_LONG` (400). Valid long recordings up to the limit are segmented into ≤30 s chunks and report `segment_count > 1`.

## Slow CPU inference

CPU-only ASR is not real-time. Long audio takes proportionally longer; the worker holds the shared inference gate, so ASR and translation do not overlap. Reduce clip length where possible and check CPU thread settings. Do not change decoding or scoring to improve latency.

## Missing fonts

Santali interface localization is unavailable because Ol Chiki glyphs did not render in the tested environment. Other enabled locales render with installed system fonts. Font installation is outside this project's current scope.

## Unsupported saved locale preference

Unknown or stale `teluguspeech-language` values fall back to English on load. Select a supported locale from the interface selector.

## Port already in use

Change the Uvicorn port, for example `--port 8001`, and use the corresponding localhost URL. For frontend development, Vite uses port 5173 and proxies `/api`, `/transcribe`, `/health` and `/formats` to the configured backend.

## Translation input errors

`400 INVALID_TRANSLATION_INPUT` indicates empty text, wrong field types, unexpected fields, malformed JSON, overlong text (>8,000 characters) or an unsupported language pair. `413 TOO_LARGE` indicates a translation body above 64 KiB. `404`-style unknown routes are not defined; only the documented endpoints exist.
