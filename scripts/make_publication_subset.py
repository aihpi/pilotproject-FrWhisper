#############################################################################
# Script Name: make_publication_subset.py                                   #
# Description: Build a publication-ready subset of the FrWhisper training    #
#              dataset (data/ESLOLangAgeDataSet_v3): all its ESLO recordings #
#              plus a fixed list of 56 LangAge participants. Transcripts     #
#              + raw audio only (no log-mel spectrograms), written as        #
#              sharded Parquet, ready for upload as a gated dataset. A       #
#              dataset card is written only when the output has none. The    #
#              splits are those of the model: train, validation, and the     #
#              held-out recordings as test.                                  #
# Author: Hanno Müller                                                       #
# Date: 2026-06-01                                                           #
#                                                                           #
# NOTE: datasets>=4.0 routes the Audio feature through torchcodec, which     #
#       needs FFmpeg-7 shared libraries. Run with, e.g.:                     #
#         export LD_LIBRARY_PATH=\                                           #
#           /sc/home/hanno.mueller/.local/share/enroot/mfa/env/lib:$LD_LIBRARY_PATH
#       (the bundled scripts/make_publication_subset.sbatch does this).      #
#############################################################################

### Required Libraries ######################################################
import os
import io
import math
import argparse
import textwrap
import numpy as np
import soundfile as sf
from datasets import load_from_disk, concatenate_datasets, Dataset, Audio, Features, Value

import make_splits


### LangAge files to include ################################################
# The user supplied IDs in the form "aNNNa-aNNNEXT"; only the "aNNNa" file
# exists on disk, so each entry maps to its "aNNNa" basename.
LANGAGE_FILES = {
    "a005a", "a009a", "a010a", "a011a", "a012a", "a013a", "a014a", "a015a",
    "a016a", "a017a", "a018a", "a020a", "a022a", "a023a", "a024a", "a025a",
    "a026a", "a027a", "a028a", "a029a", "a030a", "a031a", "a032a", "a034a",
    "a037a", "a038a", "a041a", "a042a", "a043a", "a044a", "a045a", "a046a",
    "a047a", "a048a", "a049a", "a050a", "a051a", "a052a", "a053a", "a054a",
    "a055a", "a056a", "a060a", "a061a", "a062a", "a068a", "a069a", "a071a",
    "a073a", "a074a", "a077a", "a078a", "a080a", "a081a", "a082a", "a083a",
}

# Final published schema. Audio is stored as encoded WAV bytes (default
# subtype preserves the source float32 precision) behind the Audio feature.
FINAL_FEATURES = Features({
    "audio": Audio(sampling_rate=16000),
    "sentence": Value("string"),
    "corpus": Value("string"),
    "source_file": Value("string"),
    "speaker": Value("string"),
    "segment": Value("string"),
})


### Helper functions ########################################################
def basename_id(path):
    """Return the file id without directory or extension (e.g. 'a005a')."""
    return os.path.splitext(os.path.basename(path))[0]


def keep_row(path):
    """A row is kept if it is an ESLO recording or a requested LangAge file."""
    b = basename_id(path)
    return b.startswith("ESLO") or b in LANGAGE_FILES


def encode_wav(array):
    """Encode a float32 waveform to in-memory WAV bytes (lossless float)."""
    buffer = io.BytesIO()
    sf.write(buffer, np.asarray(array, dtype=np.float32), 16000, format="WAV")
    return buffer.getvalue()


def empty_buffer():
    """Columnar accumulator matching FINAL_FEATURES."""
    return {k: [] for k in ("audio", "sentence", "corpus", "source_file",
                            "speaker", "segment")}


def flush_shard(buffer, data_dir, split, shard_idx, num_shards):
    """Write one Parquet shard from a columnar buffer and embed HF metadata."""
    path = os.path.join(data_dir, f"{split}-{shard_idx:05d}-of-{num_shards:05d}.parquet")
    Dataset.from_dict(buffer, features=FINAL_FEATURES).to_parquet(path)


def process_split(split_ds, data_dir, split, rows_per_shard, read_batch_size):
    """Stream a split: filter, encode audio, and write fixed-size Parquet shards.

    Single-process and memory-bounded (one read batch + one shard buffer at a
    time). The number of shards is computed up front from the cheap `path`
    column so shard filenames can carry the `-of-NNNNN` suffix.
    """
    # Cheap pass over the string `path` column to size the output.
    keep_count = sum(1 for p in split_ds["path"] if keep_row(p))
    num_shards = max(1, math.ceil(keep_count / rows_per_shard))

    buffer = empty_buffer()
    shard_idx = 0
    n_eslo = 0
    lang_files = set()

    for batch in split_ds.iter(batch_size=read_batch_size):
        for j, p in enumerate(batch["path"]):
            if not keep_row(p):
                continue
            b = basename_id(p)
            is_eslo = b.startswith("ESLO")
            if is_eslo:
                n_eslo += 1
            else:
                lang_files.add(b)
            buffer["audio"].append({"bytes": encode_wav(batch["audio"][j]["array"]),
                                    "path": None})
            buffer["sentence"].append(batch["sentence"][j])
            buffer["corpus"].append("ESLO" if is_eslo else "LangAge")
            buffer["source_file"].append(b)
            buffer["speaker"].append(batch["client_id"][j])
            buffer["segment"].append(batch["segment"][j])

            if len(buffer["audio"]) >= rows_per_shard:
                flush_shard(buffer, data_dir, split, shard_idx, num_shards)
                print(f"  [{split}] wrote shard {shard_idx + 1}/{num_shards}", flush=True)
                buffer = empty_buffer()
                shard_idx += 1

    if buffer["audio"]:
        flush_shard(buffer, data_dir, split, shard_idx, num_shards)
        print(f"  [{split}] wrote shard {shard_idx + 1}/{num_shards}", flush=True)
        shard_idx += 1

    n_rows = keep_count
    n_lang = n_rows - n_eslo
    print(f"  [{split}] rows={n_rows} | ESLO={n_eslo} LangAge={n_lang} "
          f"| unique LangAge files={len(lang_files)} | shards={shard_idx}", flush=True)
    return n_rows, lang_files


### Dataset card ############################################################
def write_dataset_card(output_dir, rows):
    """Write a HuggingFace dataset card (README.md) for the subset."""
    card = textwrap.dedent(f"""\
    ---
    license: other
    language:
    - fr
    task_categories:
    - automatic-speech-recognition
    pretty_name: FrWhisper Subset (ESLO + LangAge)
    size_categories:
    - 10K<n<100K
    extra_gated_prompt: >-
      This dataset is derived from the ESLO and LangAge French speech corpora.
      Access is gated. By requesting access you agree to use the data for
      research purposes only and to respect the licensing terms of the
      underlying ESLO and LangAge corpora.
    extra_gated_fields:
      Name: text
      Institution: text
      Intended use: text
      I agree to use this data for research purposes only: checkbox
    configs:
    - config_name: default
      data_files:
      - split: train
        path: data/train-*.parquet
      - split: validation
        path: data/validation-*.parquet
      - split: test
        path: data/test-*.parquet
    ---

    # FrWhisper Subset (ESLO + LangAge)

    A subset of the dataset used to fine-tune
    [aihpi/FrWhisper](https://huggingface.co/aihpi/FrWhisper), a Whisper
    Large-V3 model for French conversational speech.

    This subset contains **all ESLO** recordings plus **56 selected LangAge
    participants**. It provides **transcripts + raw audio only** (16 kHz);
    no log-mel spectrograms are included.

    ## Splits

    | Split | Rows |
    |-------|------|
    | train | {rows['train']} |
    | validation | {rows['validation']} |
    | test | {rows['test']} |

    The splits are those of the model. `test` holds whole recordings whose
    speakers are in no other split; `validation` shares recordings with `train`.

    ## Schema

    | Column        | Type            | Description |
    |---------------|-----------------|-------------|
    | `audio`       | `Audio` (16 kHz)| Raw audio segment (WAV, float). |
    | `sentence`    | `string`        | French transcription of the segment. |
    | `corpus`      | `string`        | Source corpus: `ESLO` or `LangAge`. |
    | `source_file` | `string`        | Source recording id (e.g. `ESLO1_ENT_65plus_019`, `a005a`). |
    | `speaker`     | `string`        | Speaker label within the recording (e.g. `spk2`). |
    | `segment`     | `string`        | Segment/interval index within the recording. |

    ## Source corpora

    - **ESLO** — Enquêtes SocioLinguistiques à Orléans
      (<http://eslo.huma-num.fr/>).
    - **LangAge** — corpus of conversational French with older speakers.

    Please cite and respect the licensing terms of the original ESLO and
    LangAge corpora. This derived dataset is distributed for research use
    under gated access.

    ## Loading

    ```python
    from datasets import load_dataset
    ds = load_dataset("aihpi/FrWhisper-dataset")
    ds["train"][0]["audio"]   # {{'array': ..., 'sampling_rate': 16000}}
    ```
    """)
    with open(os.path.join(output_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(card)


### Main ####################################################################
def main():
    parser = argparse.ArgumentParser(
        description="Build a publication-ready subset (ESLO + selected LangAge) "
                    "of the FrWhisper dataset as sharded Parquet + dataset card.")
    parser.add_argument("-i", "--input", default="data/ESLOLangAgeDataSet_v3",
                        help="Path to the source HuggingFace DatasetDict.")
    parser.add_argument("-o", "--output", default="publication/FrWhisper-subset",
                        help="Output directory for the published dataset.")
    parser.add_argument("--rows-per-shard", type=int, default=5000,
                        help="Rows per Parquet shard.")
    parser.add_argument("--read-batch-size", type=int, default=500,
                        help="Rows read from the source per streaming batch.")
    parser.add_argument("--holdout-file", default="scripts/v3_holdout_recordings.txt",
                        help="Held-out recordings, one id per line; they form the split test.")
    parser.add_argument("--v2-dataset", default="data/ESLOLangAgeDataSet_v2",
                        help="Its test split defines the validation segments.")
    args = parser.parse_args()

    data_dir = os.path.join(args.output, "data")
    os.makedirs(data_dir, exist_ok=True)
    # Shards of an earlier build would stay next to the new ones and be published with them.
    old_shards = [f for f in os.listdir(data_dir) if f.endswith(".parquet")]
    if old_shards:
        raise SystemExit(f"{data_dir} holds {len(old_shards)} parquet files of an earlier "
                         f"build; remove them first.")

    print(f"Loading source dataset from {args.input} ...")
    source = load_from_disk(args.input)
    source = concatenate_datasets([source[name] for name in sorted(source)])
    # The splits of the model: training, validation, and the held-out recordings as test.
    idx = make_splits.assign(
        make_splits.load_keys(source),
        set(make_splits.load_keys(load_from_disk(args.v2_dataset)["test"])),
        make_splits.read_list(args.holdout_file))
    ds = {"train": source.select(idx["train"]), "validation": source.select(idx["validation"]),
          "test": source.select(idx["holdout"])}

    split_rows = {}
    all_lang_files = set()
    for split in ds:
        print(f"Processing split '{split}' "
              f"(source rows: {ds[split].num_rows}) ...", flush=True)
        n_rows, lang_files = process_split(
            ds[split], data_dir, split, args.rows_per_shard, args.read_batch_size)
        all_lang_files |= lang_files
        split_rows[split] = n_rows

    # Self-verification: exactly the 56 requested LangAge files must be present.
    missing = LANGAGE_FILES - all_lang_files
    extra = all_lang_files - LANGAGE_FILES
    if missing or extra:
        raise AssertionError(
            f"LangAge file mismatch. missing={sorted(missing)} extra={sorted(extra)}")
    print(f"Verified all {len(LANGAGE_FILES)} requested LangAge files are present.")

    card = os.path.join(args.output, "README.md")
    if os.path.exists(card):
        # The published card is edited by hand; a rebuild must not replace it.
        print(f"{card} exists and is not overwritten. Update its row counts by hand: {split_rows}")
    else:
        write_dataset_card(args.output, split_rows)
        print(f"Wrote dataset card to {card}")
    print("Done.")


if __name__ == "__main__":
    main()
