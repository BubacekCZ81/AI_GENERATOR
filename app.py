"""D:\\VIDEO — local web app for GGUF image/video generation via ComfyUI.

Run:  .venv\\Scripts\\python.exe app.py     (or just run.bat)
Open: http://127.0.0.1:8765   — ComfyUI backend auto-starts on port 8188.
"""

import threading
import time
import traceback
import os
from pathlib import Path

from flask import Flask, jsonify, request, send_file, send_from_directory

import catalog
import comfy_client
import generator

ROOT = Path(os.environ.get("VIDEO_ROOT", "D:/VIDEO"))
STATIC_DIR = ROOT / "static"

app = Flask(__name__, static_folder=None)

STATE = {
    "download": {"active": False, "model_id": None, "error": None, "started": None},
    "job": {
        "active": False, "stage": "idle", "model_id": None, "kind": None,
        "prompt": None, "message": None, "step": 0, "total_steps": 0,
        "result": None, "error": None, "elapsed": None, "placement": None,
    },
}

# latest live-preview frame of the running job (binary image from ComfyUI ws)
PREVIEW = {"mime": None, "data": None, "ts": 0.0, "job": 0}
_preview_lock = threading.Lock()

# stop control for the running generation (set by POST /api/stop)
STOP = {"event": None, "requested": False, "prompt_id": None}


def _set_job(**kw):
    STATE["job"].update(kw)


# ------------------------------------------------------------- downloading --

def _mark(model_id, status, **extra):
    generator.write_registry(model_id, status, **extra)


def _do_download(model_id):
    STATE["download"].update(active=True, model_id=model_id, error=None,
                             started=time.time())
    try:
        generator.download_model(model_id, mark=lambda s, **kw: _mark(model_id, s, **kw))
    except Exception as e:
        traceback.print_exc()
        STATE["download"].update(error=str(e)[:300])
    finally:
        STATE["download"].update(active=False)


# -------------------------------------------------------------- generation --

def _file_size_gb(entry, role):
    """Installed size on disk of a model file by role, from the catalog."""
    for f in entry.get("files", []):
        if f.get("role") == role:
            return f.get("size_gb")
    return None


def _params_to_workflow(model_id, params):
    """Build the ComfyUI workflow for a validated generate request."""
    entry = catalog.get(model_id)
    seed = params.get("seed")
    if seed is None:
        import random
        seed = random.randint(0, 2**31 - 1)
    common = dict(prompt=params["prompt"], negative=params.get("negative_prompt") or "",
                  steps=params["steps"], seed=seed,
                  sampler=entry.get("sampler", "euler"),
                  scheduler=entry.get("scheduler", "simple"))
    prefix_for = {"image": "img_", "video": "vid_", "sfx": "sfx_"}
    stem = prefix_for.get(entry["kind"], "gen_") + generator._sanitize(params["prompt"])

    if entry["kind"] == "image":
        return comfy_client.build_image_workflow(
            unet_gguf=catalog.file_path(entry, "unet").name,
            clip_file=catalog.file_path(entry, "clip").name,
            vae_file=catalog.file_path(entry, "vae").name,
            width=params["width"], height=params["height"], cfg=entry.get("cfg", 1.0),
            filename_prefix=f"image/{stem}",
            unet_size_gb=_file_size_gb(entry, "unet"),
            clip_size_gb=_file_size_gb(entry, "clip"),
            gpu_budget_gb=params.get("gpu_budget_gb"), **common), seed
    if entry["kind"] == "sfx":
        return comfy_client.build_audio_workflow(
            checkpoint_file=catalog.file_path(entry, "model").name,
            clip_file=catalog.file_path(entry, "clip").name,
            prompt=params["prompt"], seconds=params["seconds"],
            steps=params["steps"], seed=seed,
            sampler=entry.get("sampler", "euler_ancestral"),
            scheduler=entry.get("scheduler", "beta"),
            cfg=entry.get("cfg", 2.5),
            filename_prefix=f"audio/{stem}"), seed
    return comfy_client.build_video_workflow(
        unet_gguf=catalog.file_path(entry, "unet").name,
        clip_gguf=catalog.file_path(entry, "clip").name,
        vae_file=catalog.file_path(entry, "vae").name,
        width=params["width"], height=params["height"],
        frames=params.get("frames", 33), fps=params.get("fps", 16),
        cfg=entry.get("cfg", 6.0), shift=entry.get("shift", 8.0),
        filename_prefix=f"video/{stem}",
        unet_size_gb=_file_size_gb(entry, "unet"),
        clip_size_gb=_file_size_gb(entry, "clip"),
        gpu_budget_gb=params.get("gpu_budget_gb"), **common), seed


def _run_generation_job(model_id, params):
    t0 = time.time()
    client_id = comfy_client.new_client_id()
    with _preview_lock:
        my_job = PREVIEW["job"]
    try:
        _set_job(stage="starting", message="ensuring ComfyUI server...",
                 model_id=model_id, kind=params["kind"], error=None, result=None,
                 elapsed=round(time.time() - t0, 1))
        comfy_client.ensure_server()

        # Video and SFX pipelines need every MB of VRAM: leftover models from
        # earlier runs would push them fully into system RAM.
        if params["kind"] in ("video", "sfx"):
            _set_job(stage="starting", message="freeing GPU memory for the audio/video pipeline...",
                     elapsed=round(time.time() - t0, 1))
            comfy_client.free_backend_models()
        log_pos = comfy_client.mark_log_position()

        workflow, seed = _params_to_workflow(model_id, params)
        comfy_client.validate_workflow(workflow)

        _set_job(stage="queued", message="queued in ComfyUI...", total_steps=params["steps"],
                 step=0, placement=None)
        prompt_id = comfy_client.queue_prompt(workflow, client_id)

        def on_progress(step, total):
            if total:
                _set_job(stage="generating", step=step, total_steps=total,
                         message=f"denoising {step}/{total}",
                         elapsed=round(time.time() - t0, 1),
                         placement=comfy_client.read_model_placement(log_pos))

        def on_preview(mime, data):
            # latest partial render; served by /api/preview while the job runs
            with _preview_lock:
                PREVIEW["mime"] = mime
                PREVIEW["data"] = data
                PREVIEW["ts"] = time.time()
                PREVIEW["job"] = my_job

        def on_done(history_entry):
            if STOP["requested"]:
                _set_job(stage="stopped", active=False,
                         message="stopped by user — model unloaded",
                         elapsed=round(time.time() - t0, 1))
                return
            err = history_entry.get("error") or history_entry.get("status", {}).get("status_str") == "error"
            files = comfy_client.collect_result_files(history_entry)
            if err or not files:
                msgs = history_entry.get("status", {}).get("messages", [])
                detail = str(msgs)[:400] if msgs else str(history_entry.get("error", "no output"))
                _set_job(stage="error", active=False, error=detail,
                         message="failed", elapsed=round(time.time() - t0, 1))
                return
            dest_kind = {"image": "images", "video": "videos", "sfx": "sfx",
                         "melody": "melody"}.get(params["kind"], "images")
            dest = ROOT / "outputs" / dest_kind
            saved = []
            for item in files:
                p = comfy_client.download_output(item, dest)
                saved.append(p)
            out = saved[0]
            generator.save_metadata(out, model_id, {**params, "seed": seed},
                                    time.time() - t0)
            rel = str(out.relative_to(ROOT)).replace("\\", "/")
            _set_job(stage="done", active=False, result=rel, message="finished",
                     elapsed=round(time.time() - t0, 1))

        stop = threading.Event()
        STOP["event"] = stop
        STOP["requested"] = False
        STOP["prompt_id"] = prompt_id
        try:
            comfy_client.listen_progress(client_id, prompt_id, on_progress, on_done,
                                         stop, timeout_s=3600, on_preview=on_preview)
        finally:
            if STOP["requested"]:
                _set_job(stage="stopped", active=False,
                         message="stopped by user — model unloaded",
                         elapsed=round(time.time() - t0, 1))

                def _free_later():
                    # unload the model from VRAM; retry briefly in case the
                    # interrupted prompt is still winding down on the backend
                    for _ in range(3):
                        time.sleep(2)
                        if comfy_client.free_backend_models():
                            break

                threading.Thread(target=_free_later, daemon=True).start()
            STOP["requested"] = False
    except Exception as e:
        traceback.print_exc()
        _set_job(stage="error", active=False, error=str(e)[:500],
                 message="failed", elapsed=round(time.time() - t0, 1))


# -------------------------------------------------------------------- routes --

def _run_music_job(model_id, params):
    """MusicGen runs in-process (no ComfyUI); progress = generated audio tokens."""
    t0 = time.time()
    stop = threading.Event()
    STOP["event"] = stop
    STOP["requested"] = False
    STOP["prompt_id"] = None
    model = None
    try:
        import music_gen
        music_gen.reset_stop()
        _set_job(stage="loading", message="loading MusicGen into GPU...",
                 model_id=model_id, kind="music", error=None, result=None,
                 step=0, total_steps=0, elapsed=round(time.time() - t0, 1))
        model, _proc = music_gen.load_model()
        frame_rate = float(getattr(getattr(model.config, "audio_encoder", None),
                                   "frame_rate", 50.0))
        total = max(1, int(float(params["duration"]) * frame_rate))

        def on_progress(done, total_tokens):
            secs = round(done / frame_rate) if frame_rate else 0
            _set_job(stage="generating", step=done, total_steps=total_tokens,
                     message=f"composing {secs}/{params['duration']}s of audio",
                     elapsed=round(time.time() - t0, 1),
                     placement="musicgen runs in-app (no ComfyUI)")

        out, _elapsed = music_gen.generate(
            params["prompt"], seconds=params["duration"],
            guidance=params["guidance"], top_k=params["top_k"],
            seed=params.get("seed"), on_progress=on_progress)
        rel = str(out.relative_to(ROOT)).replace("\\", "/")
        generator.save_metadata(out, model_id, {**params}, time.time() - t0)
        _set_job(stage="done", active=False, result=rel, message="finished",
                 elapsed=round(time.time() - t0, 1))
    except Exception as e:
        if type(e).__name__ == "MusicStopped" or STOP["requested"]:
            _set_job(stage="stopped", active=False,
                     message="stopped by user — model unloaded",
                     elapsed=round(time.time() - t0, 1))
        else:
            traceback.print_exc()
            _set_job(stage="error", active=False, error=str(e)[:500],
                     message="failed", elapsed=round(time.time() - t0, 1))
    finally:
        STOP["requested"] = False
        # Free the GPU either way: on stop (as promised in the UI) and after a
        # finished track (a 4 GB card needs the VRAM back for image/video runs).
        # Drop our reference FIRST — empty_cache() only releases blocks that no
        # tensor still points at.
        model = None
        try:
            import music_gen
            music_gen.unload_model()
        except Exception:
            pass


def _run_melody_job(model_id, params):
    """ChatMusician runs in-process (llama.cpp on the GPU); the ABC output is
    rendered to .wav + .mid + .abc by the built-in synth."""
    t0 = time.time()
    stop = threading.Event()
    STOP["event"] = stop
    STOP["requested"] = False
    STOP["prompt_id"] = None
    try:
        import melody_gen
        melody_gen.reset_stop()
        _set_job(stage="loading", message="loading ChatMusician into GPU (llama.cpp)...",
                 model_id=model_id, kind="melody", error=None, result=None,
                 step=0, total_steps=params["max_tokens"], elapsed=round(time.time() - t0, 1))
        total = params["max_tokens"]

        def on_progress(done, total_tokens):
            _set_job(stage="generating", step=done, total_steps=total_tokens,
                     message=f"composing… {done} tokens",
                     elapsed=round(time.time() - t0, 1),
                     placement="ChatMusician runs in-app via llama.cpp (no ComfyUI)")

        wav, mid, _abc, _el = melody_gen.generate(
            params["prompt"], max_tokens=params["max_tokens"],
            temperature=params["temperature"], top_p=params["top_p"],
            seed=params.get("seed"), on_progress=on_progress)
        rel = str(wav.relative_to(ROOT)).replace("\\", "/")
        generator.save_metadata(wav, model_id, {**params}, time.time() - t0)
        _set_job(stage="done", active=False, result=rel, message="finished",
                 elapsed=round(time.time() - t0, 1))
    except Exception as e:
        if type(e).__name__ == "MelodyStopped" or STOP["requested"]:
            _set_job(stage="stopped", active=False,
                     message="stopped by user — model unloaded",
                     elapsed=round(time.time() - t0, 1))
        else:
            traceback.print_exc()
            _set_job(stage="error", active=False, error=str(e)[:500],
                     message="failed", elapsed=round(time.time() - t0, 1))
    finally:
        STOP["requested"] = False
        try:
            import melody_gen
            melody_gen.unload_model()
        except Exception:
            pass


# -------------------------------------------------------------------- routes --

@app.get("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.get("/<path:filename>")
def static_files(filename):
    return send_from_directory(STATIC_DIR, filename)


def _hardware_info():
    info = {"max_ram_gb": catalog.MAX_RAM_GB, "max_vram_gb": catalog.MAX_VRAM_GB,
            "gpu": None, "gpu_vram_gb": None, "cuda": False, "backend": "ComfyUI"}
    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info.update(gpu=props.name, cuda=True,
                        gpu_vram_gb=round(props.total_memory / 1e9, 1))
    except Exception:
        pass
    if info["gpu"] is None:
        try:
            import subprocess
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=5)
            if r.returncode == 0 and r.stdout.strip():
                name, mem = r.stdout.strip().split(",", 1)
                info.update(gpu=name.strip(), cuda=True,
                            gpu_vram_gb=round(float(mem.strip().split()[0]) / 1024, 1))
        except Exception:
            pass
    return info


@app.get("/api/hardware")
def api_hardware():
    return jsonify(_hardware_info())


@app.get("/api/models")
def api_models():
    reg = generator.registry()
    dl = STATE["download"]
    models = []
    for e in catalog.catalog():
        installed = generator.is_installed(e["id"])
        item = {k: v for k, v in e.items() if k not in ("files",)}
        item["files"] = [
            {k: f[k] for k in ("role", "filename", "folder", "size_gb")}
            for f in e["files"]
        ]
        item["installed"] = installed
        item["status"] = reg.get(e["id"], {}).get("status", "not_downloaded")
        item["error"] = reg.get(e["id"], {}).get("error")
        if installed:
            item["downloaded_gb"] = generator.installed_size_gb(e["id"])
        if dl["active"] and dl["model_id"] == e["id"]:
            done, total = generator.download_progress_gb(e["id"])
            item["downloaded_gb"] = done
            item["download_progress"] = round(min(100.0, done / total * 100), 1) if total else 0
        models.append(item)
    return jsonify(models)


@app.post("/api/download")
def api_download():
    body = request.get_json(silent=True) or {}
    model_id = body.get("model_id")
    try:
        catalog.get(model_id)
    except KeyError:
        return jsonify(error=f"unknown model: {model_id}"), 400
    if STATE["download"]["active"]:
        return jsonify(error="another download is already running"), 409
    if generator.is_installed(model_id):
        return jsonify(error="model already installed"), 409
    threading.Thread(target=_do_download, args=(model_id,), daemon=True).start()
    return jsonify(started=True, model_id=model_id), 202


@app.post("/api/custom-models")
def api_custom_upload():
    """Register a user-supplied GGUF as a new model (multipart upload)."""
    form = request.form
    name = (form.get("name") or "").strip() or "Custom model"
    family = (form.get("family") or "").strip()
    if family not in ("sd15", "wan"):
        return jsonify(error="family must be 'sd15' (image) or 'wan' (video)"), 400

    def _store(fw, folder):
        """Validate + stream an upload into MODELS_BASE/<folder>."""
        if fw is None or not fw.filename:
            return None
        fname = catalog.safe_filename(fw.filename)
        head = fw.stream.read(4)
        fw.stream.seek(0)
        if fname.lower().endswith(".gguf") and head != b"GGUF":
            raise ValueError(f"{fw.filename}: not a valid GGUF file (bad magic)")
        target = catalog.unique_target(folder, fname)
        fw.save(target)
        if target.stat().st_size == 0:
            target.unlink()
            raise ValueError(f"{fw.filename}: empty file")
        return {"filename": target.name, "folder": folder,
                "size_gb": round(target.stat().st_size / 1e9, 2)}

    try:
        unet = _store(request.files.get("unet"), "diffusion_models")
        if unet is None:
            raise ValueError("a diffusion model .gguf file is required")
        clip_folder = "clip" if family == "sd15" else "text_encoders"
        clip = _store(request.files.get("clip"), clip_folder)
        vae = _store(request.files.get("vae"), "vae")
        entry = catalog.make_custom_entry(name=name, family=family,
                                          unet=unet, clip=clip, vae=vae)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    catalog.register_custom(entry)
    return jsonify(entry), 201


@app.delete("/api/custom-models/<model_id>")
def api_custom_delete(model_id):
    if not model_id.startswith("custom-"):
        return jsonify(error="only custom models can be removed"), 400
    try:
        catalog.get(model_id)
    except KeyError:
        return jsonify(error=f"unknown model: {model_id}"), 404
    catalog.remove_custom(model_id)
    return jsonify(removed=True)


# ------------------------------------------------------------ HF browsing ---

HF_DL = {"active": False, "repo_id": None, "label": None, "file": None,
         "file_index": 0, "file_count": 0, "error": None, "done": False}


def _hf_json(path, params=None, timeout=20):
    import json as _json
    import urllib.parse
    import urllib.request
    url = f"https://huggingface.co/api{path}"
    if params:
        url += "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "video-gguf-studio/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return _json.loads(r.read().decode("utf-8"))


@app.get("/api/hf-search")
def api_hf_search():
    """Search Hugging Face models (proxied; the app has no browser JS access)."""
    q = (request.args.get("q") or "").strip()
    if not q:
        return jsonify(error="query parameter 'q' is required"), 400
    try:
        limit = min(max(int(request.args.get("limit") or 20), 1), 50)
    except ValueError:
        limit = 20
    try:
        data = _hf_json("/models", {"search": q, "limit": limit,
                                    "sort": "downloads", "direction": -1})
    except Exception as e:
        return jsonify(error=f"Hugging Face search failed: {e}"), 502
    keep_tags = {"gguf", "text-to-image", "text-to-video", "text-to-audio", "musicgen"}
    out = []
    for m in data or []:
        out.append({
            "repo_id": m.get("id") or m.get("modelId"),
            "likes": m.get("likes", 0),
            "downloads": m.get("downloads", 0),
            "pipeline_tag": m.get("pipeline_tag"),
            "tags": [t for t in (m.get("tags") or []) if t in keep_tags][:8],
        })
    return jsonify([o for o in out if o["repo_id"]])


@app.get("/api/hf-files")
def api_hf_files():
    """List files (with sizes) of one HF repo."""
    repo = (request.args.get("repo") or "").strip()
    if not repo or "/" not in repo:
        return jsonify(error="repo parameter must be 'owner/name'"), 400
    try:
        info = _hf_json(f"/models/{repo}", {"blobs": "true"})
    except Exception as e:
        return jsonify(error=f"Hugging Face repo lookup failed: {e}"), 502
    files = []
    for s in info.get("siblings", []):
        name = s.get("rfilename") or ""
        if name.startswith("."):
            continue
        size = s.get("size") or 0
        files.append({"path": name, "size": size, "size_gb": round(size / 1e9, 2)})
    license_ = (info.get("cardData") or {}).get("license")
    return jsonify({"repo_id": repo, "license": license_, "files": files})


def _hf_folder_for(path, family):
    """Where a downloaded HF file belongs inside the Models folder."""
    low = path.lower()
    if family == "musicgen":
        return "music"
    if low.endswith(".gguf"):
        if any(k in low for k in ("clip", "t5", "umt5", "text_enc", "llava")):
            return "clip" if family == "sd15" else "text_encoders"
        return "diffusion_models"
    if any(k in low for k in ("clip", "t5", "umt5", "text_enc")):
        return "clip" if family == "sd15" else "text_encoders"
    if "vae" in low:
        return "vae"
    return "diffusion_models"


def _do_hf_download(repo_id, paths, family, name):
    HF_DL.update(active=True, repo_id=repo_id, label=name or repo_id, error=None,
                 done=False, file_count=len(paths), file_index=0, file=None)
    try:
        downloaded = []
        for i, rel in enumerate(paths, 1):
            HF_DL.update(file=rel, file_index=i)
            folder = _hf_folder_for(rel, family)
            dest = Path(catalog.MODELS_BASE) / folder
            dest.mkdir(parents=True, exist_ok=True)
            generator._retry_download(repo_id, rel, str(dest))
            # hf_hub_download keeps repo subfolders; flatten to the folder root
            flat = dest / rel.replace("/", "_")
            if rel != flat.name:
                src = dest / rel
                if flat.exists():
                    src.unlink()
                else:
                    src.rename(flat)
            downloaded.append({"path": rel, "file": flat.name, "folder": folder})
        ggufs = [d for d in downloaded if d["file"].lower().endswith(".gguf")]
        if family in ("sd15", "wan") and ggufs:
            for g in ggufs:
                p = Path(catalog.MODELS_BASE) / g["folder"] / g["file"]
                entry = catalog.make_custom_entry(
                    name=name or g["file"].rsplit(".", 1)[0], family=family,
                    unet={"filename": g["file"], "folder": g["folder"],
                          "size_gb": round(p.stat().st_size / 1e9, 2)})
                catalog.register_custom(entry)
    except Exception as e:
        traceback.print_exc()
        HF_DL.update(error=str(e)[:300])
    finally:
        HF_DL.update(active=False, done=True)


@app.post("/api/hf-download")
def api_hf_download():
    body = request.get_json(silent=True) or {}
    repo = (body.get("repo_id") or "").strip()
    paths = body.get("files") or []
    family = body.get("family") or "sd15"
    if not repo or "/" not in repo:
        return jsonify(error="repo_id must be 'owner/name'"), 400
    if family not in ("sd15", "wan", "musicgen"):
        return jsonify(error="family must be sd15, wan or musicgen"), 400
    if not isinstance(paths, list) or not paths:
        return jsonify(error="select at least one file to download"), 400
    if HF_DL["active"] or STATE["download"]["active"]:
        return jsonify(error="another download is already running"), 409
    threading.Thread(target=_do_hf_download,
                     args=(repo, [str(p) for p in paths], family,
                           (body.get("name") or "").strip() or None),
                     daemon=True).start()
    return jsonify(started=True, repo_id=repo, file_count=len(paths)), 202


def _sys_stats():
    """Live VRAM / RAM / CPU usage for the status bar."""
    out = {}
    try:
        import psutil
        vm = psutil.virtual_memory()
        out["ram_used_gb"] = round(vm.used / 1e9, 1)
        out["ram_total_gb"] = round(vm.total / 1e9, 1)
        out["cpu_percent"] = psutil.cpu_percent(interval=None)
    except Exception:
        pass
    try:
        import subprocess
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3)
        if r.returncode == 0 and r.stdout.strip():
            used, total = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
            out["vram_used_gb"] = round(int(used) / 1024, 1)
            out["vram_total_gb"] = round(int(total) / 1024, 1)
    except Exception:
        pass
    return out


@app.get("/api/status")
def api_status():
    with _preview_lock:
        has_preview = PREVIEW["data"] is not None
    return jsonify({
        **STATE,
        "hf_download": HF_DL,
        "preview_ready": has_preview,
        "loaded_model": None,
        "comfy": {"up": comfy_client.server_up(timeout=2), **comfy_client.queue_state(),
                  "device": comfy_client._comfy_device()},
        "sys": _sys_stats(),
    })


@app.get("/api/preview")
def api_preview():
    """Latest partial-render frame of the running generation (JPEG/PNG bytes)."""
    with _preview_lock:
        data = PREVIEW["data"]
        mime = PREVIEW["mime"]
    if not data:
        return jsonify(error="no preview available yet"), 404
    resp = app.response_class(data, mimetype=mime or "image/jpeg")
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.post("/api/unload")
def api_unload():
    try:
        import music_gen
        music_gen.unload_model()   # no-op if the music model is not loaded
    except Exception:
        pass
    try:
        import melody_gen
        melody_gen.unload_model()  # no-op if the melody model is not loaded
    except Exception:
        pass
    try:
        comfy_client._http_json("/free", timeout=10, method="POST",
                                payload={"unload_models": True, "free_memory": True})
        return jsonify(unloaded=True)
    except Exception as e:
        return jsonify(unloaded=False, error=str(e)[:200]), 503


@app.post("/api/generate")
def api_generate():
    body = request.get_json(silent=True) or {}
    model_id = body.get("model_id")
    try:
        entry = catalog.get(model_id)
    except KeyError:
        return jsonify(error=f"unknown model: {model_id}"), 400
    if not generator.is_installed(model_id):
        return jsonify(error=f"model {model_id} is not installed — download it first"), 400
    if STATE["job"]["active"]:
        return jsonify(error="a generation job is already running"), 409

    prompt = (body.get("prompt") or "").strip()
    if not prompt:
        return jsonify(error="prompt is required"), 400

    if entry["kind"] == "music":
        params = {
            "model_id": model_id,
            "kind": "music",
            "prompt": prompt,
            "duration": catalog.clamp_duration(
                entry, body.get("duration") or entry["default_duration"]),
            "guidance": catalog.clamp_guidance(
                entry, body.get("guidance") if body.get("guidance") is not None
                else entry["default_guidance"]),
            "top_k": catalog.clamp_top_k(
                entry, body.get("top_k") if body.get("top_k") is not None
                else entry["default_top_k"]),
        }
        seed = body.get("seed")
        if seed not in (None, "", "random"):
            try:
                params["seed"] = int(seed)
            except Exception:
                return jsonify(error=f"bad seed: {seed}"), 400
        _set_job(active=True, stage="queued", model_id=model_id, kind="music",
                 prompt=prompt, message="starting...", step=0, total_steps=0,
                 error=None, result=None, elapsed=None)
        threading.Thread(target=_run_music_job, args=(model_id, params),
                         daemon=True).start()
        return jsonify(started=True, params=params), 202

    if entry["kind"] == "melody":
        params = {
            "model_id": model_id,
            "kind": "melody",
            "prompt": prompt,
            "max_tokens": catalog.clamp_tokens(
                entry, body.get("max_tokens") or entry["default_tokens"]),
            "temperature": catalog.clamp_temperature(
                entry, body.get("temperature") if body.get("temperature") is not None
                else entry["default_temperature"]),
            "top_p": catalog.clamp_top_p(
                entry, body.get("top_p") if body.get("top_p") is not None
                else entry["default_top_p"]),
        }
        seed = body.get("seed")
        if seed not in (None, "", "random"):
            try:
                params["seed"] = int(seed)
            except Exception:
                return jsonify(error=f"bad seed: {seed}"), 400
        _set_job(active=True, stage="queued", model_id=model_id, kind="melody",
                 prompt=prompt, message="starting...", step=0,
                 total_steps=params["max_tokens"], error=None, result=None, elapsed=None)
        threading.Thread(target=_run_melody_job, args=(model_id, params),
                         daemon=True).start()
        return jsonify(started=True, params=params), 202

    if entry["kind"] == "sfx":
        params = {
            "model_id": model_id,
            "kind": "sfx",
            "prompt": prompt,
            "seconds": catalog.clamp_seconds(
                entry, body.get("seconds") or entry["default_seconds"]),
            "steps": catalog.clamp_steps(
                entry, body.get("steps") or entry["default_steps"]),
        }
        seed = body.get("seed")
        if seed not in (None, "", "random"):
            try:
                params["seed"] = int(seed)
            except Exception:
                return jsonify(error=f"bad seed: {seed}"), 400
        _set_job(active=True, stage="queued", model_id=model_id, kind="sfx",
                 prompt=prompt, message="starting...", step=0,
                 total_steps=params["steps"], error=None, result=None, elapsed=None)
        threading.Thread(target=_run_generation_job, args=(model_id, params),
                         daemon=True).start()
        return jsonify(started=True, params=params), 202

    res = body.get("resolution") or entry["default_resolution"]
    if isinstance(res, str):
        try:
            w, h = (int(x) for x in res.lower().split("x"))
        except Exception:
            return jsonify(error=f"bad resolution format: {res}"), 400
    elif isinstance(res, (list, tuple)) and len(res) == 2:
        w, h = int(res[0]), int(res[1])
    else:
        return jsonify(error="resolution must be 'WxH' or [w, h]"), 400
    if [w, h] not in entry["resolutions"]:
        return jsonify(error=f"resolution {w}x{h} not allowed; "
                             f"allowed: {entry['resolutions']}"), 400

    params = {
        "model_id": model_id,
        "kind": entry["kind"],
        "prompt": prompt,
        "negative_prompt": body.get("negative_prompt"),
        "width": w,
        "height": h,
        "steps": catalog.clamp_steps(entry, body.get("steps") or entry["default_steps"]),
    }
    seed = body.get("seed")
    if seed not in (None, "", "random"):
        try:
            params["seed"] = int(seed)
        except Exception:
            return jsonify(error=f"bad seed: {seed}"), 400
    lo, hi = entry.get("gpu_budget_range", [0.5, 3.5])
    try:
        budget = float(body.get("gpu_budget_gb") or entry.get("gpu_budget_gb", 2.5))
    except (TypeError, ValueError):
        return jsonify(error=f"bad gpu_budget_gb: {body.get('gpu_budget_gb')}"), 400
    params["gpu_budget_gb"] = max(float(lo), min(float(hi), budget))
    if entry["kind"] == "video":
        params["frames"] = catalog.clamp_frames(entry, body.get("frames") or entry["default_frames"])
        params["fps"] = int(body.get("fps") or entry["fps"])
    if not params.get("negative_prompt"):
        params["negative_prompt"] = entry.get("default_negative_prompt")

    _set_job(active=True, stage="queued", model_id=model_id, kind=entry["kind"],
             prompt=prompt, message="starting...", step=0, total_steps=params["steps"],
             error=None, result=None, elapsed=None)
    with _preview_lock:
        PREVIEW["mime"] = PREVIEW["data"] = None
        PREVIEW["ts"] = 0.0
        PREVIEW["job"] += 1
    threading.Thread(target=_run_generation_job, args=(model_id, params), daemon=True).start()
    return jsonify(started=True, params=params), 202


@app.post("/api/stop")
def api_stop():
    """Stop the running generation, then unload the model from VRAM."""
    if not STATE["job"]["active"]:
        return jsonify(error="no generation is running"), 409
    STOP["requested"] = True
    ev = STOP.get("event")
    if ev:
        ev.set()
    if STATE["job"].get("kind") == "music":
        try:
            import music_gen
            music_gen.request_stop()   # streamer raises -> job unloads model
        except Exception:
            pass
        _set_job(message="stopping — interrupting the composition...")
        return jsonify(stopping=True, backend_interrupted=False)
    if STATE["job"].get("kind") == "melody":
        try:
            import melody_gen
            melody_gen.request_stop()  # token loop breaks -> job unloads model
        except Exception:
            pass
        _set_job(message="stopping — interrupting the composition...")
        return jsonify(stopping=True, backend_interrupted=False)
    interrupted = comfy_client.interrupt_generation(STOP.get("prompt_id"))
    _set_job(message="stopping — interrupting the render and unloading the model...")
    return jsonify(stopping=True, backend_interrupted=interrupted)


@app.get("/api/outputs")
def api_outputs():
    return jsonify(generator.list_outputs())


@app.post("/api/open-folder")
def api_open_folder():
    """Open the outputs folder in the OS file explorer."""
    import os
    import subprocess
    import sys
    path = generator.ROOT / "outputs"
    path.mkdir(parents=True, exist_ok=True)
    try:
        if os.name == "nt":
            os.startfile(str(path))  # noqa: S606 - local app, opens Explorer
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
        return jsonify(opened=str(path))
    except Exception as e:
        return jsonify(error=f"could not open folder: {e}"), 500


@app.get("/outputs/images/<path:name>")
def get_image(name):
    return send_file(generator.IMAGES_DIR / name)


@app.get("/outputs/videos/<path:name>")
def get_video(name):
    return send_file(generator.VIDEOS_DIR / name, mimetype="video/mp4")


@app.get("/outputs/music/<path:name>")
def get_music(name):
    return send_file(generator.ROOT / "outputs" / "music" / name,
                     mimetype="audio/wav")


@app.get("/outputs/sfx/<path:name>")
def get_sfx(name):
    return send_file(generator.ROOT / "outputs" / "sfx" / name, mimetype="audio/mpeg")


@app.get("/outputs/melody/<path:name>")
def get_melody(name):
    path = generator.ROOT / "outputs" / "melody" / name
    mime = "audio/wav" if path.suffix.lower() == ".wav" else "application/octet-stream"
    return send_file(path, mimetype=mime)


if __name__ == "__main__":
    # Single-instance handover: replace only the previous recorded instance
    # (PID file), never scan-and-kill — a scan can cause mutual kills when
    # two instances start at once.
    pid_file = generator.ROOT / "scripts" / "app.pid"
    try:
        if pid_file.exists():
            old = int(pid_file.read_text().strip())
            import psutil
            try:
                p = psutil.Process(old)
                if "python" in (p.name() or "").lower() and p.pid != os.getpid():
                    print(f"replacing previous app instance PID {old}")
                    p.kill()
                    p.wait(timeout=5)
            except psutil.NoSuchProcess:
                pass
            except Exception:
                pass
        import socket
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.bind(("127.0.0.1", 8765))
            s.close()
        except OSError:
            print("app already running at http://127.0.0.1:8765 — nothing to do")
            raise SystemExit(0)
        pid_file.parent.mkdir(parents=True, exist_ok=True)
        pid_file.write_text(str(os.getpid()))
    except SystemExit:
        raise
    except Exception:
        pass
    for d in (generator.MODELS_DIR, generator.IMAGES_DIR, generator.VIDEOS_DIR,
              ROOT / "outputs" / "music", ROOT / "outputs" / "melody",
              ROOT / "outputs" / "sfx",
              catalog.file_path(catalog.MODELS[0], "unet").parent):
        d.mkdir(parents=True, exist_ok=True)
    print("=" * 60)
    print(" D:\\VIDEO generator (GGUF / ComfyUI)  ->  http://127.0.0.1:8765")
    print(" ComfyUI backend will auto-start on http://127.0.0.1:8188")
    print("=" * 60)
    app.run(host="127.0.0.1", port=8765, threaded=True, debug=False)
