#############################################################################
# Script Name: make_splits.py                                               #
# Description: Split one built dataset (raw or log-Mel, with the columns     #
#              path, client_id, segment) into:                               #
#              held-out   = all segments of the recordings in the list,      #
#              validation = the segments of the V2 test split (random per    #
#                           segment) outside the held-out recordings,        #
#              training   = all other segments.                              #
#              A V2 test segment is found again by recording, speaker and    #
#              interval number. Where a corrected TextGrid has other         #
#              interval numbers, the number can name another utterance; the  #
#              segment stays a validation segment, and the script reports    #
#              these cases (text of the segment differs from V2).            #
# Author: Hanno Müller                                                       #
# Date: 2026-12-01                                                           #
#############################################################################

import os
import argparse
from collections import Counter

ID_COLUMNS = ["path", "client_id", "segment"]


def recording_of(path):
    """'data/x/a061a.TextGrid' -> 'a061a'."""
    return os.path.splitext(os.path.basename(path))[0]


def speaker_group(recording):
    """Recordings of one speaker share a group, so that they stay together.

    LangAge ids are <wave letter><3-digit speaker><part letter> (a061a, b061a:
    the same speaker in two waves). An ESLO recording is its own group.
    """
    if recording.startswith("ESLO"):
        return recording
    return "LangAge_" + recording[1:4]


def segment_key(path, client_id, segment):
    return (recording_of(path), client_id, str(segment))


def assign(keys, v2_test_keys, holdout):
    """Row indices per output. keys: one (recording, client_id, segment) per row."""
    out = {name: [] for name in ("train", "validation", "holdout")}
    for i, key in enumerate(keys):
        if key[0] in holdout:
            out["holdout"].append(i)
        else:
            out["validation" if key in v2_test_keys else "train"].append(i)
    return out


def changed_text(keys, sentences, v2_test_sentences):
    """Per recording: segments whose text differs from the V2 test segment with the same key.

    A corrected transcript, or an interval number that names another utterance than in V2.
    """
    return Counter(key[0] for key, sentence in zip(keys, sentences)
                   if v2_test_sentences.get(key, sentence) != sentence)


def check_list(recordings, holdout):
    """Stop on a list that names an unknown recording or splits a speaker."""
    unknown = holdout - recordings
    assert not unknown, f"not in the dataset: {sorted(unknown)}"
    bucket = {}
    for rec in sorted(recordings):
        name = "holdout" if rec in holdout else "train"
        other = bucket.setdefault(speaker_group(rec), (name, rec))
        assert other[0] == name, f"speaker split: {other[1]} is {other[0]}, {rec} is {name}"


def read_list(path):
    with open(path, encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip() and not line.startswith("#")}


def load_keys(dataset):
    ids = dataset.select_columns(ID_COLUMNS)
    return [segment_key(p, c, s) for p, c, s in
            zip(ids["path"], ids["client_id"], ids["segment"])]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-i", "--input", required=True, help="DatasetDict built by the pipeline.")
    ap.add_argument("--holdout-file", required=True, help="Recording ids, one per line.")
    ap.add_argument("--v2-dataset", default="data/ESLOLangAgeDataSet_v2",
                    help="Its test split defines the validation segments.")
    ap.add_argument("--out-split",
                    help="Output folder for training (train) and validation (test).")
    ap.add_argument("--out-validation",
                    help="Output folder for the validation segments alone (test).")
    ap.add_argument("--out-holdout", help="Output folder for the held-out set (test).")
    args = ap.parse_args()

    from datasets import DatasetDict, concatenate_datasets, load_from_disk

    dataset_dict = load_from_disk(args.input)
    dataset = concatenate_datasets([dataset_dict[name] for name in sorted(dataset_dict)])
    keys = load_keys(dataset)

    holdout = read_list(args.holdout_file)
    check_list({key[0] for key in keys}, holdout)
    v2_test = load_from_disk(args.v2_dataset)["test"]
    v2_test_sentences = dict(zip(load_keys(v2_test), v2_test["sentence"]))
    idx = assign(keys, set(v2_test_sentences), holdout)
    for name, rows in idx.items():
        print(f"{name}: {len(rows)} segments, {len({keys[i][0] for i in rows})} recordings")
        assert rows, f"{name} is empty"
    # For the log: a V2 test segment that the V3 dataset no longer holds (overlap rule) is in no split.
    expected = {key for key in v2_test_sentences if key[0] not in holdout}
    print(f"V2 test segments outside the held-out set: {len(expected)}, "
          f"found again as validation: {len(idx['validation'])}")

    validation = dataset.select(idx["validation"])
    changed = changed_text(load_keys(validation), validation["sentence"], v2_test_sentences)
    print(f"Validation segments with another text than in V2: {sum(changed.values())} "
          f"in {dict(changed.most_common())}")

    # The trainer and the comparison read the evaluation data from the split "test".
    outputs = (
        (args.out_split, {"train": "train", "test": "validation"}),
        (args.out_validation, {"test": "validation"}),
        (args.out_holdout, {"test": "holdout"}),
    )
    for out_dir, splits in outputs:
        if out_dir:
            DatasetDict({split: dataset.select(idx[name]) for split, name in splits.items()}
                        ).save_to_disk(out_dir)
            print(f"Saved {out_dir}")


if __name__ == "__main__":
    main()
