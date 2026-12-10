#############################################################################
# Script Name: upload_dataset.py                                            #
# Description: Upload the FrWhisper dataset folder to the Hugging Face Hub   #
#              and replace the content that is there. The visibility and the #
#              gated access of an existing repo stay as they are, unless     #
#              --private, --public or --gated is given. A new repo is        #
#              created private. Without --yes it only lists what it would    #
#              upload.                                                       #
# Usage:                                                                      #
#   export HF_TOKEN=hf_xxx           # token with WRITE access to the org    #
#   .venv/bin/python scripts/upload_dataset.py \                             #
#       --folder publication/FrWhisper-subset \                             #
#       --repo-id aihpi/FrWhisper-dataset --yes                              #
#############################################################################

import os
import re
import argparse


def files_to_upload(folder):
    """Paths below folder, relative to it, sorted."""
    return sorted(os.path.relpath(os.path.join(root, name), folder)
                  for root, _, names in os.walk(folder) for name in names)


def missing_shards(files):
    """Splits (train, test) whose parquet shards are not all there: 'data/train-00000-of-00016.parquet'."""
    missing = []
    for split in ("train", "test"):
        shards = [f for f in files if re.fullmatch(rf"data/{split}-\d+-of-\d+\.parquet", f)]
        if not shards or len(shards) != int(shards[0].rsplit("-of-", 1)[1].split(".")[0]):
            missing.append(split)
    return missing


def main():
    ap = argparse.ArgumentParser(description="Upload a dataset folder to the HF Hub.")
    ap.add_argument("--folder", default="publication/FrWhisper-subset")
    ap.add_argument("--repo-id", default="aihpi/FrWhisper-dataset")
    visibility = ap.add_mutually_exclusive_group()
    visibility.add_argument("--private", dest="private", action="store_true", default=None,
                            help="Make the repo private.")
    visibility.add_argument("--public", dest="private", action="store_false",
                            help="Make the repo public (it can still be gated).")
    ap.add_argument("--gated", choices=["auto", "manual"], default=None,
                    help="Set the gated access mode before the upload.")
    ap.add_argument("--commit-message", default="Upload FrWhisper dataset")
    ap.add_argument("--yes", action="store_true", help="Upload. Without it: dry run.")
    args = ap.parse_args()

    files = files_to_upload(args.folder)
    if "README.md" not in files or missing_shards(files):
        raise SystemExit(f"{args.folder} is not a complete dataset: no README.md, "
                         f"or shards missing for {missing_shards(files)}")
    print(f"Repository: {args.repo_id}\nCommit message: {args.commit_message}")
    print(f"Visibility: {'unchanged' if args.private is None else 'private' if args.private else 'public'}"
          f"  Gated: {args.gated or 'unchanged'}")
    for f in files:
        print(f"  {f}  ({os.path.getsize(os.path.join(args.folder, f)) / 1e6:.1f} MB)")
    print("Every file on the hub that is not in this list is deleted.")
    if not args.yes:
        print("Dry run: nothing uploaded. Add --yes to upload.")
        return

    from huggingface_hub import HfApi

    api = HfApi()
    who = api.whoami()
    print(f"Authenticated as: {who.get('name')} (orgs: "
          f"{[o['name'] for o in who.get('orgs', [])]})")

    # A repo that exists keeps its visibility; a new one is created private.
    # The data is licensed: gated access is set before the upload, public only after it.
    api.create_repo(repo_id=args.repo_id, repo_type="dataset", private=True, exist_ok=True)
    if args.gated:
        api.update_repo_settings(repo_id=args.repo_id, repo_type="dataset",
                                 gated=args.gated)
        print(f"Set gated access mode: {args.gated}")
    if args.private:
        api.update_repo_settings(repo_id=args.repo_id, repo_type="dataset", private=True)

    # Clean overwrite: delete_patterns="*" removes remote files not re-uploaded.
    api.upload_folder(
        folder_path=args.folder,
        repo_id=args.repo_id,
        repo_type="dataset",
        commit_message=args.commit_message,
        delete_patterns="*",
    )
    print(f"Uploaded {args.folder} -> https://huggingface.co/datasets/{args.repo_id}")

    if args.private is False:
        api.update_repo_settings(repo_id=args.repo_id, repo_type="dataset", private=False)
        print("Made the repo public")


if __name__ == "__main__":
    main()
