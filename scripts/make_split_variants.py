#############################################################################
# Script Name: make_split_variants.py                                       #
# Description: Split one built dataset (raw or log-Mel, with the columns     #
#              path, client_id, segment) into the V3 variants:               #
#              A = the V2 split (random per segment) without the held-out    #
#                  recordings,                                               #
#              B = a recording-disjoint split (train / validation),          #
#              held-out = recordings that neither variant sees.              #
#              With --draw-lists it draws the two recording lists instead.   #
# Author: Hanno Müller                                                       #
# Date: 2026-12-01                                                           #
#############################################################################

import os
import random
import argparse
from collections import defaultdict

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


def corpus_of(recording):
    return "ESLO" if recording.startswith("ESLO") else "LangAge"


def segment_key(path, client_id, segment):
    return (recording_of(path), client_id, str(segment))


def assign(keys, v2_test_keys, holdout, val):
    """Row indices per output. keys: one (recording, client_id, segment) per row."""
    out = {name: [] for name in ("a_train", "a_test", "b_train", "b_test", "holdout")}
    for i, key in enumerate(keys):
        rec = key[0]
        if rec in holdout:
            out["holdout"].append(i)
            continue
        out["a_test" if key in v2_test_keys else "a_train"].append(i)
        out["b_test" if rec in val else "b_train"].append(i)
    return out


def draw_lists(segments_per_recording, exclude, holdout_frac, val_frac, seed):
    """Draw held-out and validation recordings: whole speaker groups, per corpus.

    A group with an excluded recording (truncated audio) is never drawn, so the
    evaluation sets hold complete recordings only.
    """
    rng = random.Random(seed)
    holdout, val = set(), set()
    for corpus in ("ESLO", "LangAge"):
        groups = defaultdict(list)
        for rec in sorted(segments_per_recording):
            if corpus_of(rec) == corpus:
                groups[speaker_group(rec)].append(rec)
        total = sum(segments_per_recording[r] for g in groups.values() for r in g)
        names = sorted(g for g in groups if not set(groups[g]) & set(exclude))
        rng.shuffle(names)

        def take(target, into):
            got = 0
            while names and got < target:
                for rec in groups[names.pop()]:
                    into.add(rec)
                    got += segments_per_recording[rec]
            return got

        n_holdout = take(holdout_frac * total, holdout)
        take(val_frac * (total - n_holdout), val)
    return sorted(holdout), sorted(val)


def check_lists(recordings, holdout, val):
    """Stop on a list that names an unknown recording or splits a speaker."""
    unknown = (holdout | val) - recordings
    assert not unknown, f"not in the dataset: {sorted(unknown)}"
    assert not holdout & val, f"in both lists: {sorted(holdout & val)}"
    bucket = {}
    for rec in sorted(recordings):
        name = "holdout" if rec in holdout else "val" if rec in val else "train"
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
    ap.add_argument("--val-file", required=True, help="Recording ids, one per line.")
    ap.add_argument("--v2-dataset", default="data/ESLOLangAgeDataSet_v2",
                    help="Its test split defines the test segments of variant A.")
    ap.add_argument("--out-a", help="Output folder for variant A (train, test).")
    ap.add_argument("--out-b", help="Output folder for variant B (train, test).")
    ap.add_argument("--out-holdout", help="Output folder for the held-out set (test).")
    ap.add_argument("--test-only", action="store_true",
                    help="Write only the test split of A and B (raw dataset for the comparison).")
    ap.add_argument("--draw-lists", action="store_true",
                    help="Write --holdout-file and --val-file instead of splitting.")
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="--draw-lists: recordings that must not be drawn (truncated audio).")
    ap.add_argument("--holdout-frac", type=float, default=0.05)
    ap.add_argument("--val-frac", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from datasets import DatasetDict, concatenate_datasets, load_from_disk

    dataset_dict = load_from_disk(args.input)
    dataset = concatenate_datasets([dataset_dict[name] for name in sorted(dataset_dict)])
    keys = load_keys(dataset)

    if args.draw_lists:
        counts = defaultdict(int)
        for key in keys:
            counts[key[0]] += 1
        holdout, val = draw_lists(counts, args.exclude, args.holdout_frac, args.val_frac, args.seed)
        for path, recs in ((args.holdout_file, holdout), (args.val_file, val)):
            with open(path, "w", encoding="utf-8") as f:
                f.write("\n".join(recs) + "\n")
            n = sum(counts[r] for r in recs)
            print(f"{path}: {len(recs)} recordings, {n} segments "
                  f"({100 * n / len(keys):.1f} % of {len(keys)})")
        return

    holdout, val = read_list(args.holdout_file), read_list(args.val_file)
    check_lists({key[0] for key in keys}, holdout, val)
    v2_test_keys = set(load_keys(load_from_disk(args.v2_dataset)["test"]))
    idx = assign(keys, v2_test_keys, holdout, val)
    for name, rows in idx.items():
        print(f"{name}: {len(rows)} segments, {len({keys[i][0] for i in rows})} recordings")
        assert rows, f"{name} is empty"
    # V2 test segments that are not found again would go to the training split of A.
    expected = {key for key in v2_test_keys if key[0] not in holdout}
    print(f"V2 test segments outside the held-out set: {len(expected)}, "
          f"found again as a_test: {len(idx['a_test'])}")

    outputs = (
        (args.out_a, {"train": "a_train", "test": "a_test"}),
        (args.out_b, {"train": "b_train", "test": "b_test"}),
        (args.out_holdout, {"test": "holdout"}),
    )
    for out_dir, splits in outputs:
        if out_dir:
            if args.test_only:
                splits = {"test": splits["test"]}
            DatasetDict({split: dataset.select(idx[name]) for split, name in splits.items()}
                        ).save_to_disk(out_dir)
            print(f"Saved {out_dir}")


if __name__ == "__main__":
    main()
