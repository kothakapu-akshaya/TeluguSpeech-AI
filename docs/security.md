# Security notes

This document records the Stage I.2.1 dependency assessment. Reachability was assessed by code inspection, **not exploitation testing**.

## Dependency advisories (deduplicated)

| Environment | Package / version | Severity | Advisory group | Functionality | Assessed reachability |
|---|---|---|---|---|---|
| ASR | torch 2.11.0 | LOW | `GHSA-rrmf-rvhw-rf47` | `torch.jit.script` memory corruption | Not used by application |
| ASR | transformers 5.5.0 | HIGH | `GHSA-x9r9-c232-4q39` / `PYSEC-2026-4174` | Custom generation code downloaded before trust consent | Pinned local checkpoint, `local_files_only=true`, no custom generation code; not reachable by evidence, library-level path still uncertain |
| ASR | transformers 5.5.0 | HIGH | `GHSA-xrqw-3rrv-vx5w` / `PYSEC-2026-3929` | `save_pretrained` chat-template path traversal | `save_pretrained` not called with untrusted names |
| ASR (dev) | pytest 8.4.2 | MODERATE | `GHSA-6w46-j5rx-g56g` / `PYSEC-2026-1845` | tmpdir handling | Dev-only, fixed in 9.0.3 |
| Translation | transformers 4.38.2 | HIGH | `CVE-2026-4372` | `_attn_implementation_internal` config injection | Trusted pinned config; mitigated by shared trusted inventory, previously uncertain |
| Translation | transformers 4.38.2 | HIGH | `CVE-2026-5241` | LightGlue nested config | Model is IndicTrans2 seq2seq; not reachable |
| Translation | transformers 4.38.2 | HIGH | `CVE-2024-11394/11392/11393` | Trax/MobileViTV2/MaskFormer deserialization | Model types unused; not reachable |
| Translation | transformers 4.38.2 | HIGH | `CVE-2026-9856` | `save_pretrained` path traversal | Not called; not reachable |
| Translation | transformers 4.38.2 | 11 MODERATE, 1 LOW, 8 unspecified | 20 further groups | various | Not individually exploited; version pinned for compatibility |

Frontend `npm audit` reported zero vulnerabilities. Torch in the translation environment and other runtime packages had no advisories in the archived OSV queries.

## Mitigations and limits

- Local inference, pinned revisions, safetensors-only weight loading, local-files-only, authoritative LFS SHA-256 for weights, and a shared trusted artifact inventory for all non-LFS files.
- Research ASR weight files must match an independently recorded pin by model ID and commit revision. An unpinned weight file is rejected before the cache path is read, so a caller cannot make an arbitrary pickle acceptable by supplying a matching hash. Safetensors headers are structurally validated but tensor bytes are not authenticated by the header.
- Bounded JSON-over-stdio translation worker, explicit environment allowlist, credentials stripped, no shell, request validation, shared inference gate.
- Translation readiness separately reports artifact presence and successful trusted-inventory verification. A present weight is not treated as verified until file inventory, sizes and SHA-256 values pass.
- Translation artifact verification rejects symbolic links and unexpected nested directories or files. The acquisition utility uses independently recorded historical inventory hashes, not hashes freshly computed from an unverified local cache.
- The pinned Whisper snapshot remains pinned by model ID and commit revision. This project has not established a separate authoritative ASR weight checksum provenance; hashes computed only from the existing cache are not presented as upstream authentication.
- Socket blocking and environment isolation are defense-in-depth. They are not an OS-level security sandbox.
- **Local inference does not eliminate all security risks.**
- Internet-facing production deployment is **not supported or validated**; use localhost only.

## Unresolved items

Known dependency advisories remain unresolved; existing versions are retained pending compatibility testing in disposable environments. Candidate patched versions include torch 2.13.0, transformers 5.10.0 (ASR) and 4.48.0/5.3.0/5.5.0 for specific translation advisories, but these risk breaking the pinned Whisper/IndicTrans2 model code. Owner risk acceptance remains pending. Users must acquire only the approved verified model artifacts via `scripts/acquire_indictrans2.py`.

The NumPy/SciPy conflict is separately confirmed: NumPy 2.5.2 is incompatible
with SciPy 1.15.3. NumPy 2.4.4 passed an isolated ASR test matrix and actual
synthetic pinned-model inference, but the original ASR environment was not
switched. No translated-model upgrade was adopted.

Do not interpret this document as a claim that the application is vulnerability-free or that the owner has accepted the residual risks.
