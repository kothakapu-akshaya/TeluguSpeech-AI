# Model and dataset attribution

This document records observed provenance and licensing obligations. It is not legal advice. The project does not redistribute model weights or raw datasets.

| Artifact | Role | Observed provenance / license | Redistribution note |
|---|---|---|---|
| `vasista22/whisper-telugu-small`, revision `717212f9…` | Production ASR | Pretrained multilingual Whisper-derived checkpoint used by Transformers; see upstream model card | Verify model-card terms before redistribution; weights are not in this repository |
| `ai4bharat/indictrans2-indic-en-dist-200M`, revision `d66a2122…` | Indic→English translation | AI4Bharat IndicTrans2; MIT model/code tags | Weights are local-only; do not redistribute without review |
| `ai4bharat/indictrans2-indic-indic-dist-320M`, revision `ffb7582b…` | Indic→Indic translation | AI4Bharat IndicTrans2; MIT model/code tags | Weights are local-only |
| IndicXlit v1.0 checkpoint | Deferred phonetic research | AI4Bharat IndicXlit, MIT code and models; release v1.0 | Acquired for research only; no production component |
| Aksharantar Telugu subset | Lexicon phonetic research | AI4Bharat Aksharantar; CC-BY for manually collected data, CC0 for mined/existing sources | Do not redistribute raw data without honoring per-source terms |
| SLR66 | ASR evaluation | CC BY-SA 4.0; attribution and ShareAlike obligations | Manifests are publishable; audio and references are excluded |
| Google FLEURS | Evaluation subset and noise pilot | CC BY 4.0 per dataset card; `te_in` test revision `70bb2e84…` | Audio and references are excluded from the repository; the 24-recording exploratory noise pilot is aggregate-only |
| Common Voice | Acquisition documentation only | CC0-1.0 plus platform restrictions against re-hosting | No dataset redistributed |
| Microsoft Speech Corpus | Acquisition documentation only | Research-only, non-commercial with attribution | Not used in production |
| Transformers, PyTorch, safetensors, Starlette, Uvicorn, React, Vite, TypeScript | Runtime/build dependencies | Their respective upstream open-source licenses | Follow each package's license |

The repository's own `LICENSE` is MIT for project source only. It does not grant rights to third-party weights, datasets or model outputs. The experimental LoRA adapter is not enabled in production and adapter redistribution is deferred pending licensing clarification. Dataset licenses, ShareAlike scope and platform restrictions remain owner-review items before publication.
