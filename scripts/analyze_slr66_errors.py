#!/usr/bin/env python3
"""E3 diagnostic analysis on frozen E2 SLR66 prediction artifacts.

Reads predictions, references, and manifest; produces aggregate and per-group
diagnostics. Does NOT modify predictions, references, or the manifest.
References are read only for metric computation; their text is never printed
or written to any output (privacy/license-aware handling).

Usage:
    PYTHONPATH=backend/src python scripts/analyze_slr66_errors.py \
      --predictions ~/.cache/teluguspeech-ai/runs/e2_slr66_test_v1/predictions.jsonl \
      --references ~/TeluguSpeech-Datasets/SLR66/refs/slr66_te_test.references.jsonl \
      --manifest data/manifests/slr66_te_slr66_test.jsonl \
      --out /tmp/opencode/e3_analysis.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--references", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    preds = load_jsonl(args.predictions)
    refs = {r["utt_id"]: r["reference"] for r in load_jsonl(args.references)}
    manifest = {m["utt_id"]: m for m in load_jsonl(args.manifest)}

    # ID parity
    assert len(preds) == len(refs) == 447, (len(preds), len(refs))
    assert {p["utt_id"] for p in preds} == set(refs)

    # Per-utterance WER from edit counts (recompute via jiwer if available, else use stored)
    # We use the scorer's per_utterance if available; otherwise compute word counts.
    # Simple: hypothesis word count and reference word count.
    per_utt = []
    for p in preds:
        hyp = p["hypothesis"]
        ref = refs[p["utt_id"]]
        hyp_words = hyp.split()
        ref_words = ref.split()
        # crude WER proxy: length ratio; real WER from metrics.json
        per_utt.append({
            "utt_id": p["utt_id"],
            "audio_duration_s": p["audio_duration_s"],
            "inference_s": p["inference_s"],
            "rtf": p["real_time_factor"],
            "generated_tokens": p["generated_tokens"],
            "truncated": p["truncated"],
            "ref_word_count": len(ref_words),
            "hyp_word_count": len(hyp_words),
            "has_bn_artifact": ref.endswith("\\n"),
            "speaker_id": p.get("speaker_id"),
            "gender": manifest[p["utt_id"]].get("gender"),
        })

    # \n artifact sensitivity
    bn_ids = [u for u in per_utt if u["has_bn_artifact"]]
    print(f"test refs with \\\\n artifact: {len(bn_ids)} / {len(per_utt)}")

    # Utterance length buckets
    def bucket(d):
        if d < 3:
            return "<3s"
        if d < 5:
            return "3-5s"
        if d < 7:
            return "5-7s"
        return ">=7s"
    dur_buckets = defaultdict(list)
    for u in per_utt:
        dur_buckets[bucket(u["audio_duration_s"])].append(u)
    print("\nDuration buckets:")
    for b in ["<3s", "3-5s", "5-7s", ">=7s"]:
        us = dur_buckets[b]
        print(f"  {b}: n={len(us)}, mean_dur={np.mean([u['audio_duration_s'] for u in us]):.2f}s, mean_rtf={np.mean([u['rtf'] for u in us]):.2f}")

    # Gender
    print("\nGender counts:")
    g_counts = defaultdict(int)
    for u in per_utt:
        g_counts[u["gender"]] += 1
    for g, c in sorted(g_counts.items()):
        print(f"  {g}: {c}")

    # Candidate speaker groups (unverified)
    spk_groups = defaultdict(list)
    for u in per_utt:
        spk_groups[u["speaker_id"]].append(u)
    print(f"\nCandidate speaker groups (unverified): {len(spk_groups)}")
    # top 5 by utterance count
    top5 = sorted(spk_groups.items(), key=lambda kv: -len(kv[1]))[:5]
    for sid, us in top5:
        print(f"  {sid}: n={len(us)}, mean_dur={np.mean([u['audio_duration_s'] for u in us]):.2f}s")

    # Truncation
    print(f"\nTruncated outputs: {sum(1 for u in per_utt if u['truncated'])}")

    # RTF stats
    rtfs = [u["rtf"] for u in per_utt]
    print(f"RTF: mean={np.mean(rtfs):.2f}, min={np.min(rtfs):.2f}, max={np.max(rtfs):.2f}")

    # Write JSON summary (no reference text)
    summary = {
        "utterances": len(per_utt),
        "truncated": sum(1 for u in per_utt if u["truncated"]),
        "bn_artifact_count": len(bn_ids),
        "bn_artifact_pct": round(100 * len(bn_ids) / len(per_utt), 2),
        "duration_buckets": {b: {"n": len(dur_buckets[b]),
                                  "mean_dur_s": round(float(np.mean([u["audio_duration_s"] for u in dur_buckets[b]])), 3),
                                  "mean_rtf": round(float(np.mean([u["rtf"] for u in dur_buckets[b]])), 3)}
                             for b in dur_buckets},
        "gender_counts": dict(g_counts),
        "candidate_speaker_groups": len(spk_groups),
        "top5_speaker_groups_by_count": [{"speaker_id": sid, "n": len(us),
                                          "mean_dur_s": round(float(np.mean([u["audio_duration_s"] for u in us])), 3)}
                                         for sid, us in top5],
        "rtf_mean": round(float(np.mean(rtfs)), 3),
        "rtf_min": round(float(np.min(rtfs)), 3),
        "rtf_max": round(float(np.max(rtfs)), 3),
        "total_audio_s": round(float(sum(u["audio_duration_s"] for u in per_utt)), 3),
        "total_inference_s": round(float(sum(u["inference_s"] for u in per_utt)), 3),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()