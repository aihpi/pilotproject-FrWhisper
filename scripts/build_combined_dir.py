#############################################################################
# Script Name: build_combined_dir.py                                        #
# Description: Build a v2 combined ESLO+LangAge directory by mirroring an    #
#              existing combined dir of symlinks, but repointing the ESLO    #
#              .wav links to a corrected 16 kHz ESLO dir. TextGrids, .trs    #
#              and LangAge audio keep their original (correct) targets.      #
# Author: Hanno Müller                                                       #
# Date: 2026-06-02                                                           #
#############################################################################

import os
import argparse


def main():
    ap = argparse.ArgumentParser(
        description="Mirror a combined dir, repointing ESLO .wav to a fixed dir.")
    ap.add_argument("--reference", default="data/ESLOLangAgeCombined16kHz",
                    help="Existing combined dir (all symlinks) to mirror.")
    ap.add_argument("--eslo-wav-dir", default="data/ESLO16kHz_v2",
                    help="Dir with corrected ESLO 16 kHz .wav files.")
    ap.add_argument("-o", "--output", default="data/ESLOLangAgeCombined16kHz_v2")
    args = ap.parse_args()

    os.makedirs(args.output, exist_ok=True)
    eslo_link_dir = os.path.basename(os.path.normpath(args.eslo_wav_dir))  # e.g. ESLO16kHz_v2

    n_eslo_wav = n_other = 0
    for name in sorted(os.listdir(args.reference)):
        ref_path = os.path.join(args.reference, name)
        dest_path = os.path.join(args.output, name)
        if os.path.islink(dest_path) or os.path.exists(dest_path):
            os.remove(dest_path)

        is_eslo_wav = name.startswith("ESLO") and name.endswith(".wav")
        if is_eslo_wav:
            # repoint to the corrected ESLO dir (sibling of output, same depth)
            target = f"../{eslo_link_dir}/{name}"
            n_eslo_wav += 1
        else:
            # keep the original link target (relative paths still resolve: the
            # output dir is a sibling of the reference at the same depth)
            target = os.readlink(ref_path) if os.path.islink(ref_path) else \
                os.path.relpath(os.path.realpath(ref_path), args.output)
            n_other += 1
        os.symlink(target, dest_path)

    # sanity: count broken links
    broken = [n for n in os.listdir(args.output)
              if not os.path.exists(os.path.join(args.output, n))]
    print(f"Built {args.output}: {n_eslo_wav} ESLO .wav repointed to {eslo_link_dir}, "
          f"{n_other} other entries mirrored.")
    if broken:
        print(f"WARNING: {len(broken)} broken symlinks, e.g. {broken[:5]}")
    else:
        print("All symlinks resolve.")


if __name__ == "__main__":
    main()
