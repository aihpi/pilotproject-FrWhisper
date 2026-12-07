#############################################################################
# Script Name: compare_models_quick.py                                      #
# Description: Quick WER/CER comparison of several Whisper models on a fixed #
#              random subset of the corrected test split                     #
#              (data/ESLOLangAgeDataSet_v2["test"]). Reuses the exact WER     #
#              normalisation from finetune_whisper_from_LogMEL.py so numbers  #
#              are comparable to training eval. Reports overall + per-corpus. #
#############################################################################

import os
import glob
import re
import csv
import string
import argparse
import numpy as np
import torch
import evaluate
from datasets import load_from_disk
from transformers import WhisperProcessor, WhisperForConditionalGeneration


def normalize_text_for_wer(text):
    """Identical to finetune_whisper_from_LogMEL.py."""
    if not text:
        return ""
    text = text.lower().replace(",", "")
    return text.rstrip(string.punctuation + " ")


def latest_checkpoint(model_dir):
    cks = glob.glob(os.path.join(model_dir, "checkpoint-*"))
    if not cks:
        return model_dir
    return max(cks, key=lambda p: int(re.search(r"checkpoint-(\d+)", p).group(1)))


def corpus_of(path):
    b = os.path.splitext(os.path.basename(path))[0]
    return "ESLO" if b.startswith("ESLO") else "LangAge"


def transcribe(model_path, audios, processor, batch_size, device):
    model = WhisperForConditionalGeneration.from_pretrained(
        model_path, torch_dtype=torch.bfloat16).to(device).eval()
    preds = []
    for i in range(0, len(audios), batch_size):
        batch = audios[i:i + batch_size]
        feats = processor(batch, sampling_rate=16000, return_tensors="pt").input_features
        feats = feats.to(device, dtype=torch.bfloat16)
        with torch.no_grad():
            ids = model.generate(feats, language="fr", task="transcribe",
                                 max_new_tokens=225)
        preds.extend(processor.batch_decode(ids, skip_special_tokens=True))
    del model
    torch.cuda.empty_cache()
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/ESLOLangAgeDataSet_v2")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=1000, help="Sample size; 0 = the whole split.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out", default="results/v2_preliminary_comparison.csv")
    ap.add_argument("--model", action="append", metavar="NAME=PATH",
                    help="Model to compare (hub id, model folder or checkpoint folder); "
                         "repeat for several. Default: the three models of the V2 comparison.")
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
            "base_large-v3": "openai/whisper-large-v3",
            "old_ESLOLangAgeCombined": latest_checkpoint("FrisperWhisper/ESLOLangAgeCombined"),
            "new_largeV3-v2.2": latest_checkpoint("FrisperWhisper/largeV3-v2.2"),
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
    refs = [normalize_text_for_wer(s) for s in sub["sentence"]]
    corp = [corpus_of(p) for p in sub["path"]]
    print(f"Evaluating on {len(sub)} {args.split} segments "
          f"(ESLO={corp.count('ESLO')}, LangAge={corp.count('LangAge')})")

    wer = evaluate.load("wer"); cer = evaluate.load("cer")
    processor = WhisperProcessor.from_pretrained("openai/whisper-large-v3")

    def score(preds, mask=None):
        p = [normalize_text_for_wer(x) for x in preds]
        if mask is not None:
            p = [x for x, m in zip(p, mask) if m]
            r = [x for x, m in zip(refs, mask) if m]
        else:
            r = refs
        if not r:  # the evaluated set has no segment of this corpus
            return float("nan"), float("nan")
        return (100 * wer.compute(predictions=p, references=r),
                100 * cer.compute(predictions=p, references=r))

    rows = []
    transcripts = {}  # model name -> one raw transcript per segment
    for name, path in models.items():
        print(f"\n=== {name} ===")
        preds = transcribe(path, audios, processor, args.batch_size, device)
        transcripts[name] = preds
        ow, oc = score(preds)
        ew, ec = score(preds, [c == "ESLO" for c in corp])
        lw, lc = score(preds, [c == "LangAge" for c in corp])
        rows.append({"model": name, "path": path,
                     "WER_all": round(ow, 2), "CER_all": round(oc, 2),
                     "WER_ESLO": round(ew, 2), "WER_LangAge": round(lw, 2),
                     "CER_ESLO": round(ec, 2), "CER_LangAge": round(lc, 2)})
        print(f"  WER all={ow:.2f}  ESLO={ew:.2f}  LangAge={lw:.2f}  | "
              f"CER all={oc:.2f}  ESLO={ec:.2f}  LangAge={lc:.2f}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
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
    print(f"\n{'model':28} {'WER_all':>8} {'WER_ESLO':>9} {'WER_LangAge':>12} {'CER_all':>8}")
    for r in rows:
        print(f"{r['model']:28} {r['WER_all']:>8} {r['WER_ESLO']:>9} {r['WER_LangAge']:>12} {r['CER_all']:>8}")


if __name__ == "__main__":
    main()
