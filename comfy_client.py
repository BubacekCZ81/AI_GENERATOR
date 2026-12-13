"""ComfyUI backend client for D:\\VIDEO.

Starts/stops the local ComfyUI server (D:\\VIDEO\\ComfyUI, port 8188), builds
GGUF-only workflows and talks to its HTTP + websocket API.

Workflow builders are PURE functions (no server needed) so they are unit-testable.
"""

import json
import os
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(os.environ.get("VIDEO_ROOT", "D:/VIDEO"))
COMFY_DIR = ROOT / "ComfyUI"
VENV_PY = ROOT / ".venv" / "Scripts" / "python.exe"
COMFY_PORT = 8188
BASE = f"http://127.0.0.1:{COMFY_PORT}"

OBJECT_INFO = None          # cached node registry
_proc = None                # ComfyUI subprocess


# ------------------------------------------------------------------ server --

def _http_json(path, timeout=10, method="GET", payload=None):
    url = BASE + path
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read().decode("utf-8")
    try:
        return json.loads(body)
    except ValueError:
        if not body.strip():
            return {}   # some endpoints (e.g. POST /interrupt) return empty 200s
        raise


def server_up(timeout=3):
    try:
        _http_json("/object_info", timeout=timeout)
        return True
    except Exception:
        return False


def _kill_stale(match, pid_file):
    """Kill leftover instances from earlier runs (e.g. orphans holding the port).

    match: substring expected in the process cmdline (e.g. 'main.py --port 8188').
    pid_file: where our own PID is recorded after start.
    """
    import psutil
    killed = []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if p.info["name"] and "python" in p.info["name"].lower():
                cl = " ".join(p.info["cmdline"] or [])
                if match in cl and p.pid != os.getpid():
                    p.kill()
                    killed.append(p.pid)
        except Exception:
            pass
    return killed


def _comfy_device():
    """Name of the torch device the running ComfyUI uses ('cuda:0', 'cpu', ...)."""
    try:
        st = _http_json("/system_stats", timeout=5)
        devs = st.get("devices") or []
        return str(devs[0].get("name")) if devs else "unknown"
    except Exception:
        return "unknown"


def ensure_server(log_path=None, wait_s=240):
    """Start ComfyUI if not running; wait until /object_info responds.

    Kills stale ComfyUI instances from earlier runs — including one that is
    up but running on CPU (wrong interpreter), so generation always lands
    on the GPU.
    """
    global OBJECT_INFO, _proc
    if server_up():
        dev = _comfy_device()
        if "cuda" in dev.lower():
            return True
        _kill_stale("main.py --port", None)   # CPU-only instance -> replace it
        time.sleep(2)
    else:
        _kill_stale("main.py --port", None)
    if log_path is None:
        log_path = ROOT / "scripts" / "comfy_server.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logf = open(log_path, "a", encoding="utf-8")
    _proc = subprocess.Popen(
        [str(VENV_PY), "main.py", "--port", str(COMFY_PORT), "--disable-auto-launch",
         "--preview-method", "auto"],
        cwd=str(COMFY_DIR), stdout=logf, stderr=subprocess.STDOUT,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    t0 = time.time()
    while time.time() - t0 < wait_s:
        if server_up(timeout=5):
            OBJECT_INFO = None
            dev = _comfy_device()
            if "cuda" not in dev.lower():
                raise RuntimeError(
                    f"ComfyUI started on device '{dev}' (CPU) — GPU not used. "
                    f"Check that {VENV_PY} has CUDA torch installed.")
            return True
        time.sleep(2)
    raise RuntimeError("ComfyUI server did not start — see scripts/comfy_server.log")


def object_info(force=False):
    global OBJECT_INFO
    if OBJECT_INFO is None or force:
        OBJECT_INFO = _http_json("/object_info", timeout=30)
    return OBJECT_INFO


def stop_server():
    global _proc, OBJECT_INFO
    OBJECT_INFO = None
    try:
        _http_json("/free", timeout=5, method="POST",
                   payload={"unload_models": True, "free_memory": True})
    except Exception:
        pass
    if _proc is not None:
        _proc.terminate()
        _proc = None


# ------------------------------------------------------- workflow builders --
# Pure functions returning ComfyUI API-format graphs: {id: {class_type, inputs}}

def _tiled_vae(samples_ref, vae_ref):
    """VAEDecodeTiled with the full input set required by current ComfyUI."""
    return {"class_type": "VAEDecodeTiled", "inputs": {
        "samples": samples_ref, "vae": vae_ref,
        "tile_size": 512, "overlap": 64,
        "temporal_size": 64, "temporal_overlap": 8}}


def _virtual_vram(size_gb, gpu_budget_gb):
    """GB of model to keep in system RAM = model size − GPU budget.

    0.0 → whole model loaded into VRAM (DisTorch acts like the plain loader).
    """
    if gpu_budget_gb is None or size_gb is None:
        return 0.0
    return round(max(0.0, float(size_gb) - float(gpu_budget_gb)), 1)


LOG_PATH = ROOT / "scripts" / "comfy_server.log"


def free_backend_models(timeout=10):
    """POST /free — unload cached models on the ComfyUI server.

    Video jobs call this first: leftover models from earlier runs otherwise
    shrink the VRAM available to the (large) text encoder, which forces
    ComfyUI to stream it from system RAM.

    NEVER fires while ComfyUI is busy — unloading models mid-run would push
    the running job's weights into RAM and slow it ~100x. Returns True only
    when a free was actually performed.
    """
    try:
        busy = False
        try:
            queue = _http_json("/queue", timeout=timeout)
            busy = bool(queue.get("queue_running") or queue.get("queue_pending"))
        except Exception:
            pass
        if busy:
            return False
        _http_json("/free", timeout=timeout, method="POST",
                   payload={"unload_models": True, "free_memory": True})
        return True
    except Exception:
        return False


def mark_log_position():
    """Byte offset of the ComfyUI log now — placement parsing starts here."""
    try:
        return LOG_PATH.stat().st_size
    except OSError:
        return 0


def interrupt_generation(prompt_id=None, timeout=10):
    """Stop the currently executing prompt (POST /interrupt) and, when the
    app's own prompt is still only queued, remove it from the queue.

    Returns True when the interrupt request was delivered to ComfyUI.
    """
    ok = False
    try:
        _http_json("/interrupt", timeout=timeout, method="POST", payload={})
        ok = True
    except Exception:
        pass
    if prompt_id:
        try:
            _http_json("/queue", timeout=timeout, method="POST",
                       payload={"delete": [prompt_id]})
        except Exception:
            pass
    return ok


_ROLE_HINTS = (
    ("WanTEModel", "clip"), ("SD1ClipModel", "clip"), ("T5", "clip"),
    ("TEModel", "clip"), ("CLIPL", "clip"),
    ("WAN21", "unet"), ("BaseModel", "unet"), ("UNetModel", "unet"), ("Flux", "unet"),
    ("AutoencoderKL", "vae"), ("RRDBNet", "upscale"), ("VAE", "vae"),
)

_REQ_RE = re.compile(r"Requested to load (\w+)")
_LOAD_RE = re.compile(r"loaded (completely|partially); ([\d.]+) MB usable"
                      r"(?:, ([\d.]+) MB loaded)?(?:, ([\d.]+) MB offloaded)?")
_STAGED_RE = re.compile(r"prepared for dynamic VRAM loading\. (\d+)MB Staged")


def _model_role(name):
    for hint, role in _ROLE_HINTS:
        if hint.lower() in name.lower():
            return role
    return "other"


def read_model_placement(from_offset=0):
    """Real model placement for the current run, parsed from the ComfyUI log.

    ComfyUI logs one 'Requested to load <Model>' line followed by
    'loaded completely/partially; <usable> MB usable[, <loaded> MB loaded]
    [, <offloaded> MB offloaded]' per model. Returns the last entry per model:
    [{"model": "WAN21", "role": "unet", "vram_mb": 850.6, "ram_mb": 0.0}, ...]
    — [] when the log is unreadable or nothing new was logged since from_offset.
    """
    out = {}
    try:
        size = LOG_PATH.stat().st_size
        with open(LOG_PATH, "r", encoding="utf-8", errors="replace") as f:
            f.seek(max(0, min(from_offset, size)))
            pending = None
            for line in f:
                m = _REQ_RE.search(line)
                if m:
                    pending = m.group(1)
                    continue
                m = _LOAD_RE.search(line)
                if m and pending:
                    full, _usable, loaded, off = m.groups()
                    vram = float(loaded) if loaded else 0.0
                    ram = float(off) if off else 0.0
                    out[pending] = {"model": pending, "role": _model_role(pending),
                                    "vram_mb": round(vram, 1), "ram_mb": round(ram, 1)}
                    pending = None
                    continue
                m = _STAGED_RE.search(line)
                if m and pending:
                    out[pending] = {"model": pending, "role": _model_role(pending),
                                    "vram_mb": float(m.group(1)), "ram_mb": 0.0}
                    pending = None
    except OSError:
        return []
    return list(out.values())


SD15_NATIVE_MAX = 832   # sample directly up to this long side; beyond = hires refine
_HIRES_DENOISE = 0.55
UPSCALER_FILENAME = "4x-UltraSharp.pth"


def _find_upscaler():
    """Name of the ESRGAN upscaler model if present (pixel-space detail boost)."""
    for base in (ROOT / "Models" / "upscale_models", COMFY_DIR / "models" / "upscale_models"):
        if (base / UPSCALER_FILENAME).exists():
            return UPSCALER_FILENAME
    return None


def _base_dims(w, h, base_max=576):
    """Native-size start for the hires pipeline (long side base_max, /8)."""
    if w >= h:
        return base_max, max(320, int(round(h * base_max / w / 8)) * 8)
    return max(320, int(round(w * base_max / h / 8)) * 8), base_max


def build_image_workflow(*, unet_gguf, clip_file, vae_file,
                         prompt, negative="", width=512, height=512,
                         steps=2, seed=0, sampler="euler_ancestral", scheduler="simple",
                         cfg=1.0, filename_prefix="image/sd15",
                         unet_size_gb=None, clip_size_gb=None, gpu_budget_gb=None):
    """SD1.5 GGUF text-to-image (API format).

    DisTorch loaders pin gpu_budget_gb of each model in VRAM and offload the
    rest to system RAM (virtual_vram_gb).
    Resolutions beyond SD1.5's native range use an automatic hires fix:
    sample at ~576 px, one latent refine pass capped at ~832 px (in-distribution
    for SD1.5), then a detail-preserving ESRGAN pixel upscale to the target
    size (4x-UltraSharp when installed, plain Lanczos otherwise).
    """
    w, h = int(width), int(height)
    nodes = {
        "1": {"class_type": "UnetLoaderGGUFDisTorchMultiGPU", "inputs": {
            "unet_name": unet_gguf, "device": "cuda:0",
            "virtual_vram_gb": _virtual_vram(unet_size_gb, gpu_budget_gb)}},
        "2": {"class_type": "CLIPLoaderGGUFDisTorchMultiGPU", "inputs": {
            "clip_name": clip_file, "type": "stable_diffusion", "device": "cuda:0",
            "virtual_vram_gb": _virtual_vram(clip_size_gb, gpu_budget_gb)}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": ["2", 0]}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": vae_file}},
        "6": {"class_type": "EmptyLatentImage", "inputs": {
            "width": w, "height": h, "batch_size": 1}},
        "7": {"class_type": "KSampler", "inputs": {
            "model": ["1", 0], "positive": ["3", 0], "negative": ["4", 0],
            "latent_image": ["6", 0], "seed": int(seed), "steps": int(steps),
            "cfg": float(cfg), "sampler_name": sampler, "scheduler": scheduler,
            "denoise": 1.0}},
    }
    last = "7"
    if max(w, h) > SD15_NATIVE_MAX:
        bw, bh = _base_dims(w, h)
        nodes["6"]["inputs"]["width"] = bw
        nodes["6"]["inputs"]["height"] = bh
        # one latent refine hop, capped inside SD1.5's native range
        if w >= h:
            rw, rh = SD15_NATIVE_MAX, max(320, int(round(h * SD15_NATIVE_MAX / w / 8)) * 8)
        else:
            rw, rh = max(320, int(round(w * SD15_NATIVE_MAX / h / 8)) * 8), SD15_NATIVE_MAX
        nodes["u1"] = {"class_type": "LatentUpscale", "inputs": {
            "samples": [last, 0], "upscale_method": "bilinear",
            "width": rw, "height": rh, "crop": "disabled"}}
        nodes["r1"] = {"class_type": "KSampler", "inputs": {
            "model": ["1", 0], "positive": ["3", 0], "negative": ["4", 0],
            "latent_image": ["u1", 0], "seed": int(seed), "steps": int(steps),
            "cfg": float(cfg), "sampler_name": sampler, "scheduler": scheduler,
            "denoise": _HIRES_DENOISE}}
        last = "r1"
        # decode at the small in-range size, then upscale in pixel space
        nodes["8"] = {"class_type": "VAEDecode", "inputs": {"samples": [last, 0], "vae": ["5", 0]}}
        up_name = _find_upscaler()
        if up_name:
            nodes["10"] = {"class_type": "UpscaleModelLoader", "inputs": {"model_name": up_name}}
            nodes["11"] = {"class_type": "ImageUpscaleWithModel", "inputs": {
                "upscale_model": ["10", 0], "image": ["8", 0]}}
            src = "11"
        else:
            src = "8"
        nodes["12"] = {"class_type": "ImageScale", "inputs": {
            "image": [src, 0], "upscale_method": "lanczos",
            "width": w, "height": h, "crop": "disabled"}}
        nodes["9"] = {"class_type": "SaveImage", "inputs": {
            "images": ["12", 0], "filename_prefix": filename_prefix}}
        return nodes

    nodes["8"] = (_tiled_vae([last, 0], ["5", 0])
                  if w * h > 1_228_800 else
                  {"class_type": "VAEDecode", "inputs": {"samples": [last, 0], "vae": ["5", 0]}})
    nodes["9"] = {"class_type": "SaveImage", "inputs": {"images": ["8", 0],
                                                        "filename_prefix": filename_prefix}}
    return nodes


def build_video_workflow(*, unet_gguf, clip_gguf, vae_file,
                         prompt, negative="", width=832, height=480,
                         frames=33, steps=20, seed=0, fps=16,
                         sampler="euler", scheduler="simple", cfg=6.0, shift=8.0,
                         filename_prefix="video/wan",
                         unet_size_gb=None, clip_size_gb=None, gpu_budget_gb=None):
    """Wan 2.1 T2V 1.3B GGUF text-to-video (API format).

    WanImageToVideo with no start_image == pure text-to-video empty latent.
    DisTorch loaders pin gpu_budget_gb of each model in VRAM, rest to RAM.
    """
    return {
        "1": {"class_type": "UnetLoaderGGUFDisTorchMultiGPU", "inputs": {
            "unet_name": unet_gguf, "device": "cuda:0",
            "virtual_vram_gb": _virtual_vram(unet_size_gb, gpu_budget_gb)}},
        "2": {"class_type": "CLIPLoaderGGUFDisTorchMultiGPU", "inputs": {
            "clip_name": clip_gguf, "type": "wan", "device": "cuda:0",
            "virtual_vram_gb": _virtual_vram(clip_size_gb, gpu_budget_gb)}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": ["2", 0]}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": vae_file}},
        "6": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["1", 0], "shift": float(shift)}},
        "7": {"class_type": "WanImageToVideo", "inputs": {
            "positive": ["3", 0], "negative": ["4", 0], "vae": ["5", 0],
            "width": int(width), "height": int(height), "length": int(frames),
            "batch_size": 1}},
        "8": {"class_type": "KSampler", "inputs": {
            "model": ["6", 0], "positive": ["7", 0], "negative": ["7", 1],
            "latent_image": ["7", 2], "seed": int(seed), "steps": int(steps),
            "cfg": float(cfg), "sampler_name": sampler, "scheduler": scheduler,
            "denoise": 1.0}},
        "9": (_tiled_vae(["8", 0], ["5", 0])
               if int(width) * int(height) > 1_228_800 else
               {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["5", 0]}}),
        "10": {"class_type": "CreateVideo", "inputs": {"images": ["9", 0], "fps": float(fps)}},
        "11": {"class_type": "SaveVideo", "inputs": {"video": ["10", 0],
                                                     "filename_prefix": filename_prefix,
                                                     "format": "mp4"}},
    }


def build_audio_workflow(*, checkpoint_file, clip_file, prompt, seconds=8,
                         steps=100, seed=0, sampler="euler_ancestral",
                         scheduler="beta", cfg=2.5, filename_prefix="audio/sfx"):
    """Stable Audio Open text-to-audio (API format).

    The checkpoint carries the transformer + VAE (and the seconds embedders);
    the T5-base text encoder ships as a separate file and is loaded with
    CLIPLoader type 'stable_audio'. Negative conditioning is zeroed out —
    Stable Audio has no negative prompt.
    """
    return {
        "1": {"class_type": "CheckpointLoaderSimple",
              "inputs": {"ckpt_name": checkpoint_file}},
        "2": {"class_type": "CLIPLoader",
              "inputs": {"clip_name": clip_file, "type": "stable_audio"}},
        "3": {"class_type": "CLIPTextEncode",
              "inputs": {"text": prompt, "clip": ["2", 0]}},
        "4": {"class_type": "ConditioningZeroOut",
              "inputs": {"conditioning": ["3", 0]}},
        "5": {"class_type": "EmptyLatentAudio",
              "inputs": {"seconds": float(seconds), "batch_size": 1}},
        "6": {"class_type": "KSampler", "inputs": {
            "model": ["1", 0], "positive": ["3", 0], "negative": ["4", 0],
            "latent_image": ["5", 0], "seed": int(seed), "steps": int(steps),
            "cfg": float(cfg), "sampler_name": sampler, "scheduler": scheduler,
            "denoise": 1.0}},
        "7": {"class_type": "VAEDecodeAudio",
              "inputs": {"samples": ["6", 0], "vae": ["1", 2]}},
        "8": {"class_type": "SaveAudioMP3", "inputs": {
            "audio": ["7", 0], "filename_prefix": filename_prefix, "quality": "V0"}},
    }


def validate_workflow(workflow, info=None):
    """Check all class types exist and all connections point to existing nodes.

    Raises ValueError with a clear message; returns True when valid.
    """
    info = info if info is not None else object_info()
    for node_id, node in workflow.items():
        ct = node.get("class_type")
        if ct not in info:
            raise ValueError(f"node {node_id}: unknown class_type '{ct}'")
        for key, val in node.get("inputs", {}).items():
            if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str):
                src = val[0]
                if src not in workflow:
                    raise ValueError(f"node {node_id}.{key} references missing node '{src}'")
    return True


def model_names_from_object_info(info):
    """Extract available gguf/safetensors names registered by the loaders."""
    def _names(key):
        try:
            return list(info[key]["input"]["required"].values())[0][0]
        except Exception:
            return []
    return {
        "unet": _names("UnetLoaderGGUF") or _names("UnetLoaderGGUFDisTorchMultiGPU"),
        "clip": _names("CLIPLoaderGGUF") or _names("CLIPLoaderGGUFDisTorchMultiGPU"),
        "vae": _names("VAELoader"),
    }


# -------------------------------------------------------------------- jobs --

def new_client_id():
    return uuid.uuid4().hex


def queue_prompt(workflow, client_id=None):
    client_id = client_id or new_client_id()
    res = _http_json("/prompt", timeout=30, method="POST",
                     payload={"prompt": workflow, "client_id": client_id})
    return res["prompt_id"]


def history(prompt_id):
    return _http_json(f"/history/{prompt_id}", timeout=15)


def queue_state():
    try:
        q = _http_json("/queue", timeout=10)
        return {"running": len(q.get("queue_running", [])),
                "pending": len(q.get("queue_pending", []))}
    except Exception:
        return {"running": 0, "pending": 0}


def collect_result_files(history_entry):
    """Extract {filename, subfolder, type} entries from a history record."""
    files = []
    for node_out in (history_entry.get("outputs") or {}).values():
        for key in ("images", "videos", "gifs", "video", "audio"):
            for item in node_out.get(key, []) or []:
                if isinstance(item, dict) and item.get("filename"):
                    files.append(item)
    return files


def download_output(item, dest_dir):
    """Fetch a generated file from ComfyUI's output dir into dest_dir."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    name = item["filename"]
    sub = item.get("subfolder", "")
    q = urllib.parse.urlencode({"filename": name, "subfolder": sub,
                                "type": item.get("type", "output")})
    url = f"{BASE}/view?{q}"
    dest = dest_dir / name
    with urllib.request.urlopen(url, timeout=120) as r, open(dest, "wb") as f:
        f.write(r.read())
    return dest


# ------------------------------------------------------------- websocket ----

def parse_preview_frame(raw):
    """Decode a ComfyUI binary websocket frame into (mimetype, image_bytes).

    Wire format (server.py): struct.pack(">I", event) + payload.
      event 1 PREVIEW_IMAGE                payload = >I image_type (1=JPEG, 2=PNG) + bytes
      event 4 PREVIEW_IMAGE_WITH_METADATA  payload = >I meta_len + meta_json + image bytes
    Returns None for frames that are not decodable previews.
    """
    try:
        if not isinstance(raw, bytes) or len(raw) < 8:
            return None
        import struct
        event = struct.unpack(">I", raw[:4])[0]
        payload = raw[4:]
        if event == 1:  # PREVIEW_IMAGE
            img_type = struct.unpack(">I", payload[:4])[0]
            data = payload[4:]
        elif event == 4:  # PREVIEW_IMAGE_WITH_METADATA
            meta_len = struct.unpack(">I", payload[:4])[0]
            meta = json.loads(payload[4:4 + meta_len].decode("utf-8", "replace"))
            data = payload[4 + meta_len:]
            img_type = 2 if meta.get("image_type") == "image/png" else 1
        else:
            return None
        if not data:
            return None
        # sanity: JPEG starts FF D8, PNG starts 89 50 4E 47
        if data[:2] == b"\xff\xd8":
            mime = "image/jpeg"
        elif data[:4] == b"\x89PNG":
            mime = "image/png"
        else:
            mime = "image/jpeg" if img_type == 1 else "image/png"
        return mime, data
    except Exception:
        return None


def listen_progress(client_id, prompt_id, on_progress, on_done, stop_event,
                    timeout_s=3600, on_preview=None):
    """Follow ComfyUI websocket progress messages until the prompt completes."""
    try:
        import websocket
    except ImportError:
        websocket = None
    if websocket is None:  # fallback: plain history polling
        t0 = time.time()
        while time.time() - t0 < timeout_s and not stop_event.is_set():
            h = history(prompt_id).get(prompt_id)
            if h and h.get("status", {}).get("completed"):
                on_done(h)
                return
            time.sleep(1.5)
        return

    url = f"ws://127.0.0.1:{COMFY_PORT}/ws?clientId={client_id}"
    t0 = time.time()
    try:
        ws = websocket.create_connection(url, timeout=5)
    except Exception:
        ws = None  # server unreachable — fall back to history polling
    if ws is None:
        t0 = time.time()
        while time.time() - t0 < timeout_s and not stop_event.is_set():
            h = history(prompt_id).get(prompt_id)
            if h and h.get("status", {}).get("completed"):
                on_done(h)
                return
            time.sleep(1.5)
        return
    try:
        while time.time() - t0 < timeout_s and not stop_event.is_set():
            try:
                raw = ws.recv()
            except Exception:
                if stop_event.is_set():
                    break
                time.sleep(0.5)
                continue
            if isinstance(raw, bytes):
                if on_preview is not None:
                    pv = parse_preview_frame(raw)
                    if pv is not None:
                        try:
                            on_preview(pv[0], pv[1])
                        except Exception:
                            pass
                continue  # binary preview frames
            try:
                msg = json.loads(raw)
            except Exception:
                continue
            mtype = msg.get("type")
            data = msg.get("data", {}) or {}
            if mtype == "progress" and data.get("prompt_id") in (None, prompt_id):
                on_progress(int(data.get("value", 0)), int(data.get("max", 0)))
            elif mtype == "executing" and data.get("prompt_id") == prompt_id:
                if data.get("node") is None:  # execution finished
                    h = history(prompt_id).get(prompt_id)
                    on_done(h or {})
                    return
            elif mtype == "execution_error" and data.get("prompt_id") == prompt_id:
                h = history(prompt_id).get(prompt_id) or {}
                h["error"] = data
                on_done(h)
                return
        # timeout: check history once more
        h = history(prompt_id).get(prompt_id)
        if h and h.get("status", {}).get("completed"):
            on_done(h)
    finally:
        try:
            ws.close()
        except Exception:
            pass
