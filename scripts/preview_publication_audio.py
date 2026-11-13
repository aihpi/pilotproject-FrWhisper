#############################################################################
# Script Name: preview_publication_audio.py                                 #
# Description: Build a self-contained HTML page to listen to audio segments  #
#              from the published FrWhisper subset while reading their       #
#              transcripts and metadata. Reads the raw WAV bytes straight    #
#              from the Parquet shards (no torchcodec/FFmpeg needed) and      #
#              embeds them inline as base64 audio players.                    #
# Author: Hanno Müller                                                       #
# Date: 2026-06-02                                                           #
#############################################################################

### Required Libraries ######################################################
import os
import glob
import html
import base64
import random
import argparse
from bisect import bisect_right
import pyarrow.parquet as pq

LIGHT_COLUMNS = ["sentence", "corpus", "source_file", "speaker", "segment"]


### Reading helpers #########################################################
def shard_paths(dataset_dir, split):
    """Sorted list of Parquet shard paths for a split."""
    pattern = os.path.join(dataset_dir, "data", f"{split}-*.parquet")
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No shards found for split '{split}' at {pattern}")
    return paths


def scan_candidates(paths, corpus=None, source_file=None):
    """Cheap pass over light columns only; returns matching row references.

    Each reference is a dict with the shard path, the local row index within
    that shard, and the transcript/metadata (no audio bytes are read here).
    """
    candidates = []
    for path in paths:
        table = pq.read_table(path, columns=LIGHT_COLUMNS)
        cols = {c: table.column(c).to_pylist() for c in LIGHT_COLUMNS}
        for i in range(table.num_rows):
            if corpus and cols["corpus"][i] != corpus:
                continue
            if source_file and cols["source_file"][i] != source_file:
                continue
            candidates.append({
                "path": path,
                "local_idx": i,
                "sentence": cols["sentence"][i],
                "corpus": cols["corpus"][i],
                "source_file": cols["source_file"][i],
                "speaker": cols["speaker"][i],
                "segment": cols["segment"][i],
            })
    return candidates


def fetch_audio_bytes(selected):
    """Read WAV bytes only for the selected rows, one row group at a time."""
    by_path = {}
    for ref in selected:
        by_path.setdefault(ref["path"], []).append(ref["local_idx"])

    audio = {}  # (path, local_idx) -> wav bytes
    for path, local_indices in by_path.items():
        pf = pq.ParquetFile(path)
        sizes = [pf.metadata.row_group(g).num_rows for g in range(pf.num_row_groups)]
        starts, running = [], 0
        for s in sizes:
            starts.append(running)
            running += s
        # Group the needed rows by the row group that contains them.
        per_group = {}
        for li in local_indices:
            g = bisect_right(starts, li) - 1
            per_group.setdefault(g, []).append(li)
        for g, lis in per_group.items():
            col = pf.read_row_group(g, columns=["audio"]).column("audio").to_pylist()
            base = starts[g]
            for li in lis:
                audio[(path, li)] = col[li - base]["bytes"]
    return audio


### HTML generation #########################################################
def render_html(rows, title):
    """Build a self-contained HTML page from rows (each has audio bytes)."""
    cards = []
    for n, r in enumerate(rows, start=1):
        b64 = base64.b64encode(r["audio_bytes"]).decode("ascii")
        sentence = html.escape(r["sentence"] or "")
        meta = " · ".join([
            f"#{n}",
            html.escape(r["corpus"]),
            html.escape(r["source_file"]),
            f"speaker {html.escape(r['speaker'])}",
            f"segment {html.escape(r['segment'])}",
        ])
        search_key = html.escape(
            f"{r['sentence']} {r['source_file']} {r['speaker']} {r['corpus']}".lower())
        cards.append(f"""
      <div class="card" data-search="{search_key}">
        <div class="meta">{meta}</div>
        <div class="transcript">{sentence}</div>
        <audio controls preload="none" src="data:audio/wav;base64,{b64}"></audio>
      </div>""")

    return f"""<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 0; background: #f5f5f7; color: #1d1d1f; }}
  header {{ position: sticky; top: 0; background: #fff; padding: 16px 24px;
           border-bottom: 1px solid #ddd; box-shadow: 0 1px 4px rgba(0,0,0,.05); }}
  h1 {{ font-size: 18px; margin: 0 0 8px; }}
  #filter {{ width: 100%; max-width: 480px; padding: 8px 10px; font-size: 14px;
            border: 1px solid #ccc; border-radius: 6px; }}
  .count {{ color: #666; font-size: 13px; margin-left: 8px; }}
  main {{ padding: 16px 24px; }}
  .card {{ background: #fff; border: 1px solid #e3e3e3; border-radius: 10px;
          padding: 14px 16px; margin: 0 0 14px; }}
  .meta {{ font-size: 12px; color: #888; margin-bottom: 6px; }}
  .transcript {{ font-size: 16px; line-height: 1.4; margin-bottom: 10px; }}
  audio {{ width: 100%; }}
</style>
</head>
<body>
<header>
  <h1>{html.escape(title)}</h1>
  <input id="filter" type="search" placeholder="Filter by transcript, file, speaker…">
  <span class="count" id="count"></span>
</header>
<main id="cards">{''.join(cards)}
</main>
<script>
  const input = document.getElementById('filter');
  const cards = Array.from(document.querySelectorAll('.card'));
  const count = document.getElementById('count');
  function apply() {{
    const q = input.value.trim().toLowerCase();
    let shown = 0;
    for (const c of cards) {{
      const hit = !q || c.dataset.search.includes(q);
      c.style.display = hit ? '' : 'none';
      if (hit) shown++;
    }}
    count.textContent = shown + ' / ' + cards.length + ' clips';
  }}
  input.addEventListener('input', apply);
  apply();
</script>
</body>
</html>
"""


### Main ####################################################################
def main():
    parser = argparse.ArgumentParser(
        description="Generate a self-contained HTML page to play audio "
                    "segments from the published FrWhisper subset alongside "
                    "their transcripts.")
    parser.add_argument("-d", "--dataset", default="publication/FrWhisper-subset",
                        help="Published dataset directory (contains data/*.parquet).")
    parser.add_argument("-s", "--split", default="test", choices=["train", "test"],
                        help="Which split to preview.")
    parser.add_argument("-n", "--num", type=int, default=25,
                        help="Number of clips to include.")
    parser.add_argument("--corpus", choices=["ESLO", "LangAge"],
                        help="Restrict to one source corpus.")
    parser.add_argument("--source-file",
                        help="Restrict to one recording id (e.g. a005a).")
    parser.add_argument("--shuffle", action="store_true",
                        help="Randomly sample clips instead of taking the first N.")
    parser.add_argument("--seed", type=int, default=0,
                        help="Random seed used when --shuffle is set.")
    parser.add_argument("-o", "--output",
                        help="Output HTML path (default: <dataset>/preview_<split>.html).")
    args = parser.parse_args()

    output = args.output or os.path.join(args.dataset, f"preview_{args.split}.html")

    paths = shard_paths(args.dataset, args.split)
    print(f"Scanning {len(paths)} shard(s) of split '{args.split}' ...")
    candidates = scan_candidates(paths, corpus=args.corpus,
                                 source_file=args.source_file)
    if not candidates:
        raise SystemExit("No rows match the given filters.")
    print(f"Found {len(candidates)} matching row(s).")

    if args.shuffle:
        rng = random.Random(args.seed)
        selected = rng.sample(candidates, min(args.num, len(candidates)))
    else:
        selected = candidates[:args.num]

    n_shards_touched = len({r["path"] for r in selected})
    print(f"Selecting {len(selected)} clip(s) from {n_shards_touched} shard(s); "
          f"reading audio ...")
    audio = fetch_audio_bytes(selected)
    for r in selected:
        r["audio_bytes"] = audio[(r["path"], r["local_idx"])]

    scope = args.source_file or args.corpus or "all"
    title = f"FrWhisper subset — {args.split} ({scope}) — {len(selected)} clips"
    with open(output, "w", encoding="utf-8") as f:
        f.write(render_html(selected, title))

    size_mb = os.path.getsize(output) / 1e6
    print(f"Wrote {output} ({size_mb:.1f} MB). Open it in a web browser.")


if __name__ == "__main__":
    main()
