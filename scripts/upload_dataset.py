#############################################################################
# Script Name: upload_dataset.py                                            #
# Description: Upload the corrected FrWhisper dataset folder to the Hugging  #
#              Face Hub as a PRIVATE dataset repo, cleanly overwriting any   #
#              existing content. Flip to gated ("manual") later, once the    #
#              ESLO rights review is complete (see --gated, or the Hub UI).  #
# Usage:                                                                      #
#   export HF_TOKEN=hf_xxx           # token with WRITE access to the org    #
#   .venv/bin/python scripts/upload_dataset.py \                             #
#       --folder publication/FrWhisper-subset \                             #
#       --repo-id aihpi/FrWhisper-dataset                                    #
#############################################################################

import argparse
from huggingface_hub import HfApi


def main():
    ap = argparse.ArgumentParser(description="Upload a dataset folder to the HF Hub.")
    ap.add_argument("--folder", default="publication/FrWhisper-subset")
    ap.add_argument("--repo-id", default="aihpi/FrWhisper-dataset")
    ap.add_argument("--private", action="store_true", default=True,
                    help="Create/keep the repo private (default).")
    ap.add_argument("--public", dest="private", action="store_false",
                    help="Make the repo public instead.")
    ap.add_argument("--gated", choices=["auto", "manual"], default=None,
                    help="Optionally set gated access mode after upload.")
    ap.add_argument("--commit-message", default="Upload corrected FrWhisper dataset")
    args = ap.parse_args()

    api = HfApi()
    who = api.whoami()
    print(f"Authenticated as: {who.get('name')} (orgs: "
          f"{[o['name'] for o in who.get('orgs', [])]})")

    # Create (or reuse) the repo, private by default.
    api.create_repo(repo_id=args.repo_id, repo_type="dataset",
                    private=args.private, exist_ok=True)
    # Ensure privacy even if the repo already existed (e.g. was public).
    api.update_repo_settings(repo_id=args.repo_id, repo_type="dataset",
                             private=args.private)

    # Clean overwrite: delete_patterns="*" removes remote files not re-uploaded.
    api.upload_folder(
        folder_path=args.folder,
        repo_id=args.repo_id,
        repo_type="dataset",
        commit_message=args.commit_message,
        delete_patterns="*",
    )
    print(f"Uploaded {args.folder} -> https://huggingface.co/datasets/{args.repo_id} "
          f"(private={args.private})")

    if args.gated:
        api.update_repo_settings(repo_id=args.repo_id, repo_type="dataset",
                                 gated=args.gated)
        print(f"Set gated access mode: {args.gated}")
    else:
        print("Repo is private and NOT gated yet. When ESLO rights are cleared, "
              "set gated='manual' (rerun with --gated manual, or via the Hub UI "
              "Settings -> Access requests -> Gated -> Manual review).")


if __name__ == "__main__":
    main()
