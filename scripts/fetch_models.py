"""Download catalog model files into <project>/Models/ (used by INSTALL.bat).

Usage:
    python scripts/fetch_models.py --check [model_id ...]
        Show what is already downloaded and what is missing. No downloads.

    python scripts/fetch_models.py [model_id ...]
        Download only the files that are NOT on disk yet (safe to re-run).

Without arguments every catalog model is used. Model ids match the in-app
model list, e.g. sd15-gguf-q4, wan2.1-t2v-1.3b-gguf-q4, musicgen-small,
chatmusician-q3, stable-audio-open.
"""

import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("VIDEO_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))

from catalog import MODELS  # noqa: E402


def target(m):
    return ROOT / "Models"


def file_state(f):
    dest = ROOT / "Models" / f["folder"] / f["filename"]
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return dest, True
    return dest, False


def check(ids):
    for m in MODELS:
        if ids and m["id"] not in ids:
            continue
        states = [file_state(f)[1] for f in m["files"]]
        have = sum(states)
        total = len(states)
        size = m.get("size_gb", "?")
        if have == total:
            print(f"READY    {m['id']:28s} ({size} GB already on disk)")
        elif have:
            print(f"PARTIAL  {m['id']:28s} {have}/{total} files present")
        else:
            print(f"MISSING  {m['id']:28s} (~{size} GB)")
    print("CHECK_DONE")


def download(ids):
    for m in MODELS:
        if ids and m["id"] not in ids:
            continue
        print(f"== {m['id']} — {m['name']}")
        for f in m["files"]:
            dest, present = file_state(f)
            if present:
                print(f"   already downloaded, skipping: {dest}")
                continue
            size = f.get("size_gb", "?")
            print(f"   downloading {f['repo_id']} / {f['filename']} ({size} GB) ...")
            dest.parent.mkdir(parents=True, exist_ok=True)
            from huggingface_hub import hf_hub_download

            got = hf_hub_download(
                repo_id=f["repo_id"],
                filename=f["filename"],
                local_dir=str(dest.parent),
            )
            if Path(got).resolve() != dest.resolve():
                # older hub versions use the cache dir — move into place
                dest.write_bytes(Path(got).read_bytes())
                Path(got).unlink(missing_ok=True)
            print(f"   saved: {dest}")
    print("DONE — all requested models are in", ROOT / "Models")


def main():
    argv = sys.argv[1:]
    check_only = "--check" in argv
    ids = set(a for a in argv if not a.startswith("--"))
    targets = [m["id"] for m in MODELS if not ids or m["id"] in ids]
    if not targets:
        print("no matching models in catalog:", ", ".join(sorted(ids)))
        return 1
    if check_only:
        check(set(targets))
        return 0
    download(set(targets))
    return 0


if __name__ == "__main__":
    sys.exit(main())
