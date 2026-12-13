"""Download catalog model files into <project>/Models/ (used by INSTALL.bat).

Usage:
    python scripts/fetch_models.py [model_id ...]

Without arguments every catalog model is downloaded. Model ids match the
in-app model list, e.g. sd15-gguf-q4, wan2.1-t2v-1.3b-gguf-q4,
musicgen-small, chatmusician-q3, stable-audio-open.
Files that already exist locally (and are not tiny placeholders) are skipped,
so the script is safe to re-run.
"""

import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("VIDEO_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))

from catalog import MODELS  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402


def main():
    ids = set(sys.argv[1:])
    targets = [m for m in MODELS if not ids or m["id"] in ids]
    if not targets:
        print("no matching models in catalog:", ", ".join(sorted(ids)))
        return 1
    for m in targets:
        print(f"== {m['id']} — {m['name']}")
        for f in m["files"]:
            dest = ROOT / "Models" / f["folder"] / f["filename"]
            if dest.exists() and dest.stat().st_size > 1_000_000:
                print(f"   already downloaded: {dest}")
                continue
            size = f.get("size_gb", "?")
            print(f"   downloading {f['repo_id']} / {f['filename']} ({size} GB) ...")
            dest.parent.mkdir(parents=True, exist_ok=True)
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
