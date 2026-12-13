"""Model file management + output saving for D:\\VIDEO (GGUF-only, ComfyUI backend).

Heavy lifting happens in ComfyUI; this module only:
- checks whether a catalog model's files are downloaded,
- downloads them (huggingface_hub, resumable, retrying),
- saves generation results into outputs/ with metadata sidecars,
- lists generated outputs.
"""

import json
import os
import random
import re
import time
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(os.environ.get("VIDEO_ROOT", "D:/VIDEO"))
MODELS_DIR = ROOT / "Models"
IMAGES_DIR = ROOT / "outputs" / "images"
VIDEOS_DIR = ROOT / "outputs" / "videos"

import catalog  # noqa: E402


# ------------------------------------------------------------- installation --

def model_files(entry):
    """[(abs_path, file_entry), ...] for a catalog model."""
    return [(catalog.file_path(entry, f["role"]), f) for f in entry["files"]]


def is_installed(model_id):
    try:
        entry = catalog.get(model_id)
    except KeyError:
        return False
    for path, _f in model_files(entry):
        if not path.exists() or path.stat().st_size == 0:
            return False
    return True


def installed_size_gb(model_id):
    try:
        entry = catalog.get(model_id)
    except KeyError:
        return 0.0
    total = 0
    for path, _f in model_files(entry):
        if path.exists():
            total += path.stat().st_size
    return round(total / 1e9, 2)


def download_progress_gb(model_id):
    """Bytes on disk (including .incomplete parts) vs expected total."""
    try:
        entry = catalog.get(model_id)
    except KeyError:
        return 0.0, 0.0
    done = 0.0
    for path, f in model_files(entry):
        if path.exists():
            done += path.stat().st_size
            continue
        # huggingface_hub partial downloads
        part = path.with_name(path.name + ".incomplete")
        if not part.exists():
            cache = path.parent / ".cache" / "huggingface" / "download"
            if cache.exists():
                for cand in cache.glob(f"*{path.name}*.incomplete"):
                    part = cand
                    break
        if part.exists():
            done += part.stat().st_size
    return round(done / 1e9, 2), float(entry["size_gb"])


# -------------------------------------------------------------- downloading --

def _retry_download(repo_id, filename, local_dir, attempts=40, backoff=10):
    from huggingface_hub import hf_hub_download
    last = None
    for attempt in range(1, attempts + 1):
        try:
            p = hf_hub_download(repo_id=repo_id, filename=filename,
                                local_dir=str(local_dir))
            return p
        except KeyboardInterrupt:
            raise
        except Exception as e:  # noqa: BLE001
            last = e
            print(f"[download {repo_id}/{filename} attempt {attempt}] "
                  f"{type(e).__name__}: {str(e)[:150]}", flush=True)
            time.sleep(backoff)
    raise RuntimeError(f"download failed after {attempts} attempts: {last}")


def download_model(model_id, mark=None):
    """Download all files of a model (sequentially). Blocking; call in a thread.

    `mark(status, **kw)` receives status updates for the registry.
    """
    entry = catalog.get(model_id)
    if mark:
        mark("downloading")
    for path, f in model_files(entry):
        if path.exists() and path.stat().st_size > 0:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            _retry_download(f["repo_id"], f["filename"], str(path.parent))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            if mark:
                mark("error", error=str(e)[:300])
            raise
    if mark:
        mark("ready")
    return str(MODELS_DIR)


def write_registry(model_id, status, **extra):
    reg_path = MODELS_DIR / "registry.json"
    reg = {}
    if reg_path.exists():
        try:
            reg = json.loads(reg_path.read_text(encoding="utf-8"))
        except Exception:
            reg = {}
    ent = reg.setdefault(model_id, {})
    ent.update({"status": status, "updated": datetime.now().isoformat(timespec="seconds")})
    ent.update(extra)
    reg_path.parent.mkdir(parents=True, exist_ok=True)
    reg_path.write_text(json.dumps(reg, indent=2), encoding="utf-8")


def registry(model_id=None):
    reg_path = MODELS_DIR / "registry.json"
    reg = {}
    if reg_path.exists():
        try:
            reg = json.loads(reg_path.read_text(encoding="utf-8"))
        except Exception:
            reg = {}
    return reg.get(model_id, {}) if model_id else reg


# ------------------------------------------------------------- file helpers --

def _sanitize(text, maxlen=40):
    text = re.sub(r"[\\/:*?\"<>|]+", " ", str(text))
    text = re.sub(r"\s+", " ", text).strip().replace(" ", "_")
    return text[:maxlen] or "output"


def _unique_path(directory, stem, ext):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"{stem}_{ts}"
    path = directory / f"{base}.{ext}"
    n = 1
    while path.exists():
        path = directory / f"{base}-{n}.{ext}"
        n += 1
    return path


def save_metadata(out_path, model_id, params, elapsed_s):
    meta = {
        "file": Path(out_path).name,
        "model": model_id,
        "created": datetime.now().isoformat(timespec="seconds"),
        "elapsed_s": round(elapsed_s, 1),
        "backend": "ComfyUI (GGUF)",
        "params": params,
    }
    meta_path = Path(out_path).with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta_path


def list_outputs():
    out = []
    kinds = (("image", IMAGES_DIR, (".png", ".jpg")),
             ("video", VIDEOS_DIR, (".mp4", ".webm")),
             ("music", ROOT / "outputs" / "music", (".wav", ".mp3")),
             ("melody", ROOT / "outputs" / "melody", (".wav",)),
             ("sfx", ROOT / "outputs" / "sfx", (".mp3", ".flac", ".wav")))
    for kind, folder, exts in kinds:
        if not folder.exists():
            continue
        for f in sorted(folder.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if f.suffix.lower() in exts:
                item = {
                    "name": f.name,
                    "kind": kind,
                    "url": f"/outputs/{folder.name}/{f.name}",
                    "size_mb": round(f.stat().st_size / 1e6, 2),
                    "mtime": int(f.stat().st_mtime),
                }
                meta = f.with_suffix(".json")
                if meta.exists():
                    try:
                        item["meta"] = json.loads(meta.read_text(encoding="utf-8"))
                    except Exception:
                        pass
                out.append(item)
    return out
