#############################################################################
# Script Name: extract_verification_clips.py                                #
# Description: Export a handful of short WAV clips from                       #
#              data/ESLOLangAgeDataSet so the corruption can be verified by  #
#              ear in VS Code. For each ESLO2 segment it writes the clip      #
#              BOTH as the dataset labels it (16 kHz -> plays slow/deep) and  #
#              at the file's TRUE sample rate (natural pitch), plus a few     #
#              correct ESLO1/LangAge control clips. Writes an index.txt.      #
# Author: Hanno Müller                                                       #
# Date: 2026-06-02                                                           #
#############################################################################

import os
import argparse
import numpy as np
import soundfile as sf
from datasets import load_from_disk


def basename_id(path):
    return os.path.splitext(os.path.basename(path))[0]


def category(path):
    b = basename_id(path)
    if b.startswith("ESLO2"):
        return "ESLO2"
    if b.startswith("ESLO1"):
        return "ESLO1"
    return "LangAge"


def true_source_sr(source_file, eslo_dir):
    """Header sample rate of the genuine original (44.1/48 kHz for ESLO2)."""
    p = os.path.join(eslo_dir, source_file + ".wav")
    if os.path.exists(p):
        return sf.info(p).samplerate
    return None


def main():
    ap = argparse.ArgumentParser(
        description="Export verification WAV clips from the dataset.")
    ap.add_argument("-i", "--input", default="data/ESLOLangAgeDataSet")
    ap.add_argument("--split", default="train")
    ap.add_argument("--eslo-dir", default="data/ESLO",
                    help="Dir with the genuine ESLO originals (for true SR).")
    ap.add_argument("-o", "--output", default="publication/verification_clips")
    ap.add_argument("--min-words", type=int, default=5,
                    help="Skip very short transcripts.")
    ap.add_argument("--n-eslo2", type=int, default=4)
    ap.add_argument("--n-eslo1", type=int, default=2)
    ap.add_argument("--n-langage", type=int, default=1)
    args = ap.parse_args()

    os.makedirs(args.output, exist_ok=True)
    ds = load_from_disk(args.input)[args.split]

    # Cheap pass to choose rows: distinct source files per category.
    paths = ds["path"]
    sentences = ds["sentence"]
    want = {"ESLO2": args.n_eslo2, "ESLO1": args.n_eslo1, "LangAge": args.n_langage}
    chosen = {"ESLO2": [], "ESLO1": [], "LangAge": []}
    seen_files = {"ESLO2": set(), "ESLO1": set(), "LangAge": set()}
    for i, (p, s) in enumerate(zip(paths, sentences)):
        c = category(p)
        if len(chosen[c]) >= want[c]:
            continue
        if len((s or "").split()) < args.min_words:
            continue
        f = basename_id(p)
        if f in seen_files[c]:  # spread across different recordings
            continue
        seen_files[c].add(f)
        chosen[c].append(i)
        if all(len(chosen[k]) >= want[k] for k in want):
            break

    all_idx = chosen["ESLO2"] + chosen["ESLO1"] + chosen["LangAge"]
    rows = ds.select(all_idx)

    index_lines = []
    n = 0
    for row in rows:
        n += 1
        c = category(row["path"])
        src = basename_id(row["path"])
        seg = row["segment"]
        arr = np.asarray(row["audio"]["array"], dtype=np.float32)
        labelled_sr = row["audio"]["sampling_rate"]  # always 16000 in the dataset
        sent = row["sentence"]

        if c == "ESLO2":
            # As stored in the dataset (what training/publication actually use):
            broken = os.path.join(args.output,
                                  f"{n:02d}_{c}_{src}_seg{seg}_AS-IN-DATASET_16k.wav")
            sf.write(broken, arr, 16000, subtype="PCM_16")
            # Same samples at the true original rate -> natural pitch/speed:
            tsr = true_source_sr(src, args.eslo_dir) or 44100
            fixed = os.path.join(args.output,
                                 f"{n:02d}_{c}_{src}_seg{seg}_TRUE-SR_{tsr}.wav")
            sf.write(fixed, arr, tsr, subtype="PCM_16")
            index_lines.append(
                f"{n:02d} [{c}] {src} seg {seg}\n"
                f"     transcript: {sent}\n"
                f"     AS-IN-DATASET (16k, should sound SLOW/DEEP): {os.path.basename(broken)}\n"
                f"     TRUE-SR ({tsr} Hz, natural pitch; words may not match the "
                f"transcript due to the slicing offset): {os.path.basename(fixed)}\n")
        else:
            ok = os.path.join(args.output, f"{n:02d}_{c}_{src}_seg{seg}_OK_16k.wav")
            sf.write(ok, arr, 16000, subtype="PCM_16")
            index_lines.append(
                f"{n:02d} [{c}] {src} seg {seg}  (control, should sound NORMAL)\n"
                f"     transcript: {sent}\n"
                f"     file: {os.path.basename(ok)}\n")

    header = (
        "FrWhisper dataset — audio verification clips\n"
        f"source: {args.input} [{args.split}]\n\n"
        "ESLO2 clips are written twice: '_AS-IN-DATASET_16k' is exactly what the\n"
        "dataset/model/publication contain (plays ~2.76x too slow and low because\n"
        "44.1kHz audio is mislabeled as 16kHz); '_TRUE-SR' plays the same samples at\n"
        "their real rate so you can hear they are genuine speech, just mis-rated.\n"
        "ESLO1 and LangAge clips are controls and should sound normal.\n\n")
    with open(os.path.join(args.output, "index.txt"), "w", encoding="utf-8") as f:
        f.write(header + "\n".join(index_lines) + "\n")

    print(f"Wrote {n} entries to {args.output}/ (see index.txt)")


if __name__ == "__main__":
    main()
