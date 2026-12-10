#############################################################################
# Script Name: compare_models_quick.py                                      #
# Description: Pooled WER of several Whisper models on one dataset split, or #
#              on a fixed random subset of it. The WER follows the rules of   #
#              the paper (wer_rules.py), not those of the training eval.      #
#              Reports overall + per-corpus.                                  #
#############################################################################

import os
import glob
import re
import csv
import argparse
import numpy as np
import torch
from datasets import load_from_disk
from transformers import (LogitsProcessorList, WhisperForConditionalGeneration,
                          WhisperProcessor)

from wer_rules import limit_repeats, pooled_wer


def latest_checkpoint(model_dir):
    cks = glob.glob(os.path.join(model_dir, "checkpoint-*"))
    if not cks:
        return model_dir
    return max(cks, key=lambda p: int(re.search(r"checkpoint-(\d+)", p).group(1)))


def corpus_of(path):
    b = os.path.splitext(os.path.basename(path))[0]
    return "ESLO" if b.startswith("ESLO") else "LangAge"


def transcribe(model_path, audios, processor, batch_size, device, max_repeats=0):
    """max_repeats: when set, no token sequence is written more often in a row."""
    extra = {}
    if max_repeats:
        extra["logits_processor"] = LogitsProcessorList(
            [lambda ids, scores: limit_repeats(ids, scores, max_repeats)])
    model = WhisperForConditionalGeneration.from_pretrained(
        model_path, torch_dtype=torch.float16).to(device).eval()
    preds = []
    for i in range(0, len(audios), batch_size):
        batch = audios[i:i + batch_size]
        feats = processor(batch, sampling_rate=16000, return_tensors="pt").input_features
        feats = feats.to(device, dtype=torch.float16)
        with torch.no_grad():
            # the generate call of the paper (scripts/retranscribe.py of the paper repository)
            ids = model.generate(feats, language="fr", task="transcribe",
                                 max_length=448, **extra)
        preds.extend(processor.batch_decode(ids, skip_special_tokens=True))
    del model
    torch.cuda.empty_cache()
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/ESLOLangAgeDataSet_v3_holdout")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=1000, help="Sample size; 0 = the whole split.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-repeats", type=int, default=0,
                    help="Longest run of one repeated token sequence in decoding; 0 = no limit.")
    ap.add_argument("--out", default="results/v3_comparison_holdout.csv")
    ap.add_argument("--model", action="append", metavar="NAME=PATH",
                    help="Model to compare (hub id, model folder or checkpoint folder); "
                         "repeat for several. Default: Whisper Large V3 and FrWhisper V1 to V3.")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.model:
        if not all("=" in m for m in args.model):
            ap.error("--model needs NAME=PATH")
        # A run folder resolves to its latest checkpoint; a checkpoint folder
        # or a hub id is used as given.
        models = {name: latest_checkpoint(path)
                  for name, path in (m.split("=", 1) for m in args.model)}
    else:
        models = {
            "large-v3": "openai/whisper-large-v3",
            "v1": latest_checkpoint("FrisperWhisper/ESLOLangAgeCombined"),
            "v2": "FrisperWhisper/largeV3-v2.2/checkpoint-2500",
            "v3": "FrisperWhisper/largeV3-v3/checkpoint-2000",
        }
    print("Models:")
    for k, v in models.items():
        print(f"  {k}: {v}")

    ds = load_from_disk(args.dataset)[args.split]
    rng = np.random.RandomState(args.seed)
    if args.n > 0:
        idx = sorted(rng.choice(ds.num_rows, size=min(args.n, ds.num_rows), replace=False).tolist())
        sub = ds.select(idx)
    else:
        sub = ds
    audios = [np.asarray(a["array"], dtype=np.float32) for a in sub["audio"]]
    refs = list(sub["sentence"])
    corp = [corpus_of(p) for p in sub["path"]]
    print(f"Evaluating on {len(sub)} {args.split} segments "
          f"(ESLO={corp.count('ESLO')}, LangAge={corp.count('LangAge')})")

    processor = WhisperProcessor.from_pretrained("openai/whisper-large-v3")

    def score(preds, corpus=None):
        pairs = [(r, p) for r, p, c in zip(refs, preds, corp) if corpus in (None, c)]
        return pooled_wer([r for r, _ in pairs], [p for _, p in pairs])

    rows = []
    transcripts = {}  # model name -> one raw transcript per segment
    for name, path in models.items():
        print(f"\n=== {name} ===")
        preds = transcribe(path, audios, processor, args.batch_size, device, args.max_repeats)
        transcripts[name] = preds
        ow, ew, lw = score(preds), score(preds, "ESLO"), score(preds, "LangAge")
        rows.append({"model": name, "path": path, "WER_all": round(ow, 2),
                     "WER_ESLO": round(ew, 2), "WER_LangAge": round(lw, 2)})
        print(f"  WER all={ow:.2f}  ESLO={ew:.2f}  LangAge={lw:.2f}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"\nWrote {args.out}")
    # The raw transcripts per segment, so that the WER can be computed again by other rules.
    seg_out = os.path.splitext(args.out)[0] + "_segments.csv"
    ids = [k for k in ("path", "client_id", "segment") if k in sub.column_names]
    with open(seg_out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(ids + ["sentence"] + list(transcripts))
        w.writerows(zip(*(sub[k] for k in ids), sub["sentence"], *transcripts.values()))
    print(f"Wrote {seg_out}")
    print(f"\n{'model':28} {'WER_all':>8} {'WER_ESLO':>9} {'WER_LangAge':>12}")
    for r in rows:
        print(f"{r['model']:28} {r['WER_all']:>8} {r['WER_ESLO']:>9} {r['WER_LangAge']:>12}")


if __name__ == "__main__":
    main()
