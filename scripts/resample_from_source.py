#############################################################################
# Script Name: resample_from_source.py                                      #
# Description: Robust resampler that reads from a trusted SOURCE directory   #
#              (genuine originals) and writes 16 kHz mono PCM_16 WAVs to a   #
#              separate DEST directory. Unlike resample44k16k.py it never     #
#              trusts an existing header, always downmixes to mono, and       #
#              resamples by the source file's true sample rate. This fixes    #
#              the ESLO2 corruption (stereo 44.1/48 kHz files that were       #
#              relabeled to 16 kHz without being resampled).                 #
# Author: Hanno Müller                                                       #
# Date: 2026-06-02                                                           #
#############################################################################

import os
import glob
import argparse
import multiprocessing
from functools import partial
import numpy as np
import soundfile as sf
import librosa


def process_one(src_path, dest_dir, target_sr):
    name = os.path.basename(src_path)
    dest_path = os.path.join(dest_dir, name)
    try:
        audio, src_sr = sf.read(src_path, dtype="float32")
        # Downmix to mono (originals can be stereo) BEFORE resampling so the
        # time axis is unambiguous.
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if src_sr != target_sr:
            audio = librosa.resample(audio, orig_sr=src_sr, target_sr=target_sr)
        sf.write(dest_path, audio, target_sr, subtype="PCM_16")
        return (name, src_sr, "ok")
    except Exception as e:  # noqa: BLE001
        return (name, None, f"ERROR: {e}")


def main():
    ap = argparse.ArgumentParser(
        description="Resample originals -> 16 kHz mono into a separate dir.")
    ap.add_argument("-i", "--source-dir", required=True,
                    help="Directory with genuine original .wav files.")
    ap.add_argument("-o", "--dest-dir", required=True,
                    help="Output directory for 16 kHz mono .wav files.")
    ap.add_argument("--target-sr", type=int, default=16000)
    ap.add_argument("-p", "--processes", type=int, default=None,
                    help="Parallel processes (default: min(8, cores)).")
    ap.add_argument("--pattern", default="*.wav")
    args = ap.parse_args()

    os.makedirs(args.dest_dir, exist_ok=True)
    src_files = sorted(glob.glob(os.path.join(args.source_dir, args.pattern)))
    if not src_files:
        print(f"No files matching {args.pattern} in {args.source_dir}")
        return

    cores = multiprocessing.cpu_count()
    nproc = min(8, cores) if args.processes is None else min(args.processes, cores)
    print(f"Resampling {len(src_files)} file(s) {args.source_dir} -> {args.dest_dir} "
          f"@ {args.target_sr} Hz mono, using {nproc} process(es)")

    func = partial(process_one, dest_dir=args.dest_dir, target_sr=args.target_sr)
    with multiprocessing.Pool(processes=nproc) as pool:
        results = pool.map(func, src_files)

    ok = [r for r in results if r[2] == "ok"]
    errs = [r for r in results if r[2] != "ok"]
    bysr = {}
    for _, sr, _ in ok:
        bysr[sr] = bysr.get(sr, 0) + 1
    print(f"Done: {len(ok)} ok, {len(errs)} errors. Source rates resampled: {bysr}")
    for name, _, msg in errs:
        print(f"  {name}: {msg}")
    if errs:
        # A missing copy becomes a broken link and a recording that the dataset lacks.
        raise SystemExit(1)


if __name__ == "__main__":
    main()
