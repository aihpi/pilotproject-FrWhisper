#############################################################################
# Script Name: upload_model.py                                              #
# Description: Upload one fine-tuned checkpoint and its model card to the    #
#              Hugging Face Hub and tag the commit. Only the files that      #
#              inference needs are sent (no optimiser or trainer state).     #
#              Without --yes it only lists what it would upload.             #
# Usage:                                                                      #
#   export HF_TOKEN=hf_xxx           # token with WRITE access to the org    #
#   .venv/bin/python scripts/upload_model.py \                               #
#       --checkpoint FrisperWhisper/largeV3-v3/checkpoint-2000 \             #
#       --card publication/model_card_v3.md --tag v3                         #
# Author: Hanno Müller                                                       #
# Date: 2026-12-01                                                           #
#############################################################################

import os
import re
import fnmatch
import argparse

MODEL_FILES = ["config.json", "generation_config.json", "preprocessor_config.json",
               "*.safetensors", "model.safetensors.index.json", "tokenizer.json",
               "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
               "vocab.json", "merges.txt", "normalizer.json"]


def files_to_upload(checkpoint_dir):
    return sorted(f for f in os.listdir(checkpoint_dir)
                  if any(fnmatch.fnmatch(f, pattern) for pattern in MODEL_FILES))


def main():
    ap = argparse.ArgumentParser(description="Upload a checkpoint and model card to the HF Hub.")
    ap.add_argument("--checkpoint", required=True, help="Checkpoint folder to publish.")
    ap.add_argument("--card", required=True, help="Model card (Markdown), uploaded as README.md.")
    ap.add_argument("--tag", required=True, help="Tag for the new commit, for example v3.")
    ap.add_argument("--repo-id", default="aihpi/FrWhisper")
    ap.add_argument("--commit-message", default=None)
    ap.add_argument("--yes", action="store_true", help="Upload. Without it: dry run.")
    args = ap.parse_args()

    files = files_to_upload(args.checkpoint)
    missing = [f for f in ("config.json", "preprocessor_config.json", "tokenizer.json")
               if f not in files]
    if missing or not any(f.endswith(".safetensors") for f in files):
        raise SystemExit(f"{args.checkpoint} is not a complete model: missing {missing or 'weights'}")
    shards = [re.match(r"model-\d+-of-(\d+)\.safetensors$", f) for f in files]
    shards = [m for m in shards if m]
    if shards and len(shards) != int(shards[0].group(1)):
        raise SystemExit(f"{args.checkpoint}: {len(shards)} of {shards[0].group(1)} weight shards")
    if not os.path.isfile(args.card):
        raise SystemExit(f"Model card not found: {args.card}")

    message = args.commit_message or f"FrWhisper {args.tag}: {args.checkpoint}"
    print(f"Repository: {args.repo_id}\nCommit message: {message}\nTag: {args.tag}")
    print(f"README.md <- {args.card}")
    for f in files:
        size = os.path.getsize(os.path.join(args.checkpoint, f)) / 1e6
        print(f"  {f}  ({size:.1f} MB)")
    if not args.yes:
        print("Dry run: nothing uploaded. Add --yes to upload.")
        return

    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

    api = HfApi()
    if args.tag in [t.name for t in api.list_repo_refs(args.repo_id).tags]:
        raise SystemExit(f"Tag {args.tag} exists already on {args.repo_id}; nothing uploaded.")
    operations = [CommitOperationAdd(f, os.path.join(args.checkpoint, f)) for f in files]
    operations.append(CommitOperationAdd("README.md", args.card))
    # Weights of the earlier version under another file name must not stay.
    operations += [CommitOperationDelete(f) for f in api.list_repo_files(args.repo_id)
                   if f.endswith(".safetensors") and "/" not in f and f not in files]
    # One commit for weights and card, so that the tag names a complete model.
    commit = api.create_commit(repo_id=args.repo_id, operations=operations,
                               commit_message=message)
    api.create_tag(args.repo_id, tag=args.tag, revision=commit.oid)
    print(f"Uploaded. Revision: {commit.oid}  Tag: {args.tag}")


if __name__ == "__main__":
    main()
