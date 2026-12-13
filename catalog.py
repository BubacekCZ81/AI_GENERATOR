"""Model catalog for D:\\VIDEO — GGUF files ONLY.

The app runs on top of a local ComfyUI backend (D:\\VIDEO\\ComfyUI) with the
ComfyUI-GGUF extension. Every big component (transformer/diffusion model AND
text encoders) is a GGUF quantized file; only the tiny VAEs and clip_l are
small safetensors. Nothing else is ever downloaded.

Target hardware: 16 GB RAM / 4 GB VRAM (RTX 3050 Laptop 4 GB verified).
Sizes are the actual download sizes of the exact files listed below.
"""

import json
import os
import re
from pathlib import Path

MAX_RAM_GB = 16
MAX_VRAM_GB = 4

# Base folder for all model files (monkeypatched in tests)
_ROOT = Path(os.environ.get("VIDEO_ROOT", "D:/VIDEO"))
MODELS_BASE = str(_ROOT / "Models")

# Registry of user-added custom GGUF models (monkeypatched in tests)
CUSTOM_JSON = str(_ROOT / "Models" / "custom_models.json")

MODELS = [
    {
        "id": "sd15-gguf-q4",
        "name": "Stable Diffusion 1.5 GGUF (Q4_0)",
        "kind": "image",
        "family": "sd_gguf",
        "size_gb": 2.16,
        "ram_gb": 4.0,
        "vram_gb": 2.5,
        "description": "Small classic image generator. Main GGUF file 1.57 GB "
                       "(sd.cpp-style Q4_0 full checkpoint; text-encoder tensors inside are ignored).",
        "license": "CreativeML Open RAIL-M",
        "files": [
            {"role": "unet", "repo_id": "second-state/stable-diffusion-v1-5-GGUF",
             "filename": "stable-diffusion-v1-5-pruned-emaonly-Q4_0.gguf", "folder": "diffusion_models", "size_gb": 1.57},
            {"role": "clip", "repo_id": "comfyanonymous/flux_text_encoders",
             "filename": "clip_l.safetensors", "folder": "clip", "size_gb": 0.25},
            {"role": "vae", "repo_id": "stabilityai/sd-vae-ft-mse-original",
             "filename": "vae-ft-mse-840000-ema-pruned.safetensors", "folder": "vae", "size_gb": 0.34},
        ],
        "resolutions": [
            # landscape, grouped by aspect ratio
            [1024, 576], [1280, 720], [1920, 1080], [2560, 1440], [3840, 2160],   # 16:9
            [768, 512], [1152, 768],                                              # 3:2
            [640, 480], [1024, 768],                                              # 4:3
            [640, 512],                                                           # 5:4
            # square
            [512, 512], [768, 768], [1024, 1024],                                 # 1:1
            # portrait
            [512, 640],                                                           # 5:4
            [480, 640], [768, 1024],                                              # 4:3
            [512, 768], [768, 1152],                                              # 3:2
            [576, 1024], [720, 1280], [1080, 1920], [1440, 2560], [2160, 3840],   # 9:16
        ],
        "default_resolution": [512, 512],
        "default_steps": 25,
        "steps_range": [10, 40],
        "sampler": "dpmpp_2m",
        "scheduler": "karras",
        "cfg": 7.0,
        "supports_negative_prompt": True,
        "gpu_budget_gb": 2.5,
        "gpu_budget_range": [0.0, 3.9],
        "default_negative_prompt": (
            "blurry, hazy, fog, out of focus, low quality, worst quality, "
            "jpeg artifacts, watermark, text, oversaturated, deformed, ugly"
        ),
        "resolution_notes": "SD 1.5 was trained at 512 px — 512/640 are sharp; "
                            "HD/FHD are upsampled-looking; 4K is very slow and may "
                            "fail on 4 GB VRAM.",
    },
    {
        "id": "wan2.1-t2v-1.3b-gguf-q4",
        "name": "Wan 2.1 T2V 1.3B GGUF (Q4_0)",
        "kind": "video",
        "family": "wan_gguf",
        "size_gb": 3.98,
        "ram_gb": 7.0,
        "vram_gb": 3.0,          # Q4 transformer 0.87GB + umt5 Q3 streaming + VAE tiles
        "description": "Small Wan text-to-video. Transformer GGUF is 0.87 GB (the ~900 MB file); "
                       "umt5-XXL text encoder Q3_K_S (2.86 GB) is the smallest that exists and is "
                       "required to run Wan. 480p, 16 fps.",
        "license": "Apache-2.0",
        "files": [
            {"role": "unet", "repo_id": "samuelchristlie/Wan2.1-T2V-1.3B-GGUF",
             "filename": "Wan2.1-T2V-1.3B-Q4_0.gguf", "folder": "diffusion_models", "size_gb": 0.87},
            {"role": "clip", "repo_id": "city96/umt5-xxl-encoder-gguf",
             "filename": "umt5-xxl-encoder-Q3_K_S.gguf", "folder": "text_encoders", "size_gb": 2.86},
            {"role": "vae", "repo_id": "Kijai/WanVideo_comfy",
             "filename": "Wan2_1_VAE_bf16.safetensors", "folder": "vae", "size_gb": 0.25},
        ],
        "resolutions": [
            # landscape, grouped by aspect ratio
            [832, 480], [1280, 720], [1920, 1080],                                # 16:9
            [704, 544],                                                           # ~4:3
            # square
            [624, 624], [832, 832],                                               # 1:1
            # portrait
            [544, 704],                                                           # ~3:4
            [480, 832], [720, 1280], [1080, 1920],                                # 9:16
        ],
        "default_resolution": [832, 480],
        "default_steps": 20,
        "steps_range": [8, 30],
        "sampler": "euler",
        "scheduler": "simple",
        "cfg": 6.0,
        "shift": 8.0,
        "default_frames": 33,    # ~2 s at 16 fps; length must be 4k+1
        "frames_choices": [17, 33, 65, 97, 161, 241, 321, 481, 961],
        "fps": 16,
        "supports_negative_prompt": True,
        "gpu_budget_gb": 2.0,
        "gpu_budget_range": [0.0, 3.9],
        "resolution_notes": "Wan 1.3B is a 480p model — 832x480 is native quality; "
                            "HD/FHD render but much slower and may fail on 4 GB VRAM. "
                            "4K is not offered for video.",
        "default_negative_prompt": (
            "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，"
            "低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，"
            "毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
        ),
    },
    {
        "id": "musicgen-small",
        "name": "MusicGen Small (text-to-music)",
        "kind": "music",
        "family": "musicgen",
        "size_gb": 2.37,
        "ram_gb": 4.0,
        "vram_gb": 1.3,
        "description": "Meta's MusicGen — describe the music in words and get a short "
                       "audio track (up to 30 s, 32 kHz). Runs directly in the app "
                       "(no ComfyUI), about 1.2 GB VRAM in fp16. Non-commercial license.",
        "license": "CC-BY-NC 4.0 (non-commercial)",
        "files": [
            {"role": "model", "repo_id": "facebook/musicgen-small",
             "filename": "model.safetensors", "folder": "music", "size_gb": 2.36},
            {"role": "config", "repo_id": "facebook/musicgen-small",
             "filename": "config.json", "folder": "music", "size_gb": 0.001},
            {"role": "config", "repo_id": "facebook/musicgen-small",
             "filename": "generation_config.json", "folder": "music", "size_gb": 0.001},
            {"role": "config", "repo_id": "facebook/musicgen-small",
             "filename": "preprocessor_config.json", "folder": "music", "size_gb": 0.001},
            {"role": "config", "repo_id": "facebook/musicgen-small",
             "filename": "special_tokens_map.json", "folder": "music", "size_gb": 0.001},
            {"role": "config", "repo_id": "facebook/musicgen-small",
             "filename": "spiece.model", "folder": "music", "size_gb": 0.001},
            {"role": "config", "repo_id": "facebook/musicgen-small",
             "filename": "tokenizer.json", "folder": "music", "size_gb": 0.003},
            {"role": "config", "repo_id": "facebook/musicgen-small",
             "filename": "tokenizer_config.json", "folder": "music", "size_gb": 0.001},
        ],
        "duration_range": [1, 30],
        "default_duration": 10,
        "guidance_range": [1.0, 10.0],
        "default_guidance": 3.0,
        "top_k_range": [0, 250],
        "default_top_k": 250,
        "supports_negative_prompt": False,
        "gpu_budget_range": [0.0, 0.0],   # music manages its own VRAM; slider hidden
        "kind_notes": "Up to 30 s of 32 kHz stereo audio. ~10-20 s of render per "
                      "second of music on this GPU.",
    },
    {
        "id": "chatmusician-q3",
        "name": "ChatMusician Q3_K_M (melody composer)",
        "kind": "melody",
        "family": "chatmusician",
        "size_gb": 3.3,
        "ram_gb": 0.0,
        "vram_gb": 3.3,
        "description": "Writes original melodies as notes (ABC notation) from a text "
                       "description — chords, structure, motifs. A GGUF language model "
                       "that runs fully in the app on the GPU via llama.cpp; the notes "
                       "are then rendered to audio + MIDI with a built-in synth.",
        "license": "Apache 2.0 (base model MIT)",
        "files": [
            {"role": "model", "repo_id": "MaziyarPanahi/ChatMusician-GGUF",
             "filename": "ChatMusician.Q3_K_M.gguf", "folder": "melody", "size_gb": 3.3},
        ],
        "tokens_range": [256, 1792],
        "default_tokens": 1280,
        "temperature_range": [0.1, 1.5],
        "default_temperature": 0.8,
        "top_p_range": [0.1, 1.0],
        "default_top_p": 0.95,
        "supports_negative_prompt": False,
        "gpu_budget_range": [0.0, 0.0],   # llama.cpp manages its own VRAM
        "kind_notes": "Outputs a playable .wav (built-in synth), plus .mid and .abc "
                      "files you can open in any DAW or notation editor. ~4B model "
                      "quantized to 3.3 GB — fits fully in your 4 GB VRAM.",
    },
    {
        "id": "stable-audio-open",
        "name": "Stable Audio Open (sound effects & one-shots)",
        "kind": "sfx",
        "family": "stable_audio",
        "size_gb": 5.74,
        "ram_gb": 0.0,
        "vram_gb": 1.8,
        "description": "Generates short sounds from text: drum hits, hardstyle kicks, "
                       "cymbals, risers, environmental effects, loops (1-47 s). Trained "
                       "on Freesound and the Free Music Archive stock content. Runs on "
                       "the ComfyUI backend; fp16 in VRAM is ~1.8 GB.",
        "license": "Stability AI Community License (free < $1M revenue)",
        "files": [
            {"role": "model", "repo_id": "Comfy-Org/stable-audio-open-1.0",
             "filename": "stable-audio-open-1.0.safetensors",
             "folder": "checkpoints", "size_gb": 4.85},
            {"role": "clip", "repo_id": "google-t5/t5-base",
             "filename": "model.safetensors", "folder": "text_encoders",
             "size_gb": 0.89},
        ],
        "seconds_range": [1, 47],
        "default_seconds": 8,
        "default_steps": 100,
        "steps_range": [10, 150],
        "cfg": 2.5,
        "sampler": "euler_ancestral",
        "scheduler": "beta",
        "supports_negative_prompt": False,
        "gpu_budget_range": [0.0, 0.0],   # checkpoint load; ComfyUI manages VRAM
        "kind_notes": "Best for one-shots up to ~12 s. Longer than ~20 s gets slow "
                      "and repetitive. The 4.85 GB download is the fp32 checkpoint; "
                      "it runs in ~1.8 GB VRAM after conversion.",
    },
]

# Deliberately NOT offered — too big or not GGUF (user requirement: GGUF only,
# one image + one video generator, small files).
KNOWN_EXCLUDED = {
    "black-forest-labs/FLUX.1-schnell": "smallest GGUF transformer is 4 GB (Q2_K) — over budget",
    "city96/FLUX.1-schnell-gguf": "Q4_0 transformer 6.8 GB — over budget",
    "Wan-AI/Wan2.1-T2V-1.3B-Diffusers": "fp32 safetensors package (~29 GB)",
    "Wan-AI/Wan2.2-TI2V-5B-Diffusers": "too big for 4 GB VRAM",
    "stabilityai/sd-turbo": "SD2.1-based — its UNet needs a 1024-dim OpenCLIP text encoder "
                            "(no GGUF of that encoder); SD1.5 pairs with clip_l",
    "samoudi/sd-turbo-gguf": "same SD2.1 clip mismatch — tested, KSampler dim error",
}


def fits(entry):
    if entry.get("custom"):
        return True  # user-added models are always listed
    return (entry["ram_gb"] <= MAX_RAM_GB) and (entry["vram_gb"] <= MAX_VRAM_GB)


def catalog():
    return [e for e in MODELS if fits(e)] + [e for e in _load_custom() if fits(e)]


def get(model_id):
    for e in MODELS:
        if e["id"] == model_id:
            return e
    for e in _load_custom():
        if e["id"] == model_id:
            return e
    raise KeyError(model_id)


# ------------------------------------------------------------ custom models --

def _load_custom():
    try:
        data = json.loads(Path(CUSTOM_JSON).read_text(encoding="utf-8"))
        return [e for e in data if isinstance(e, dict) and e.get("custom")]
    except Exception:
        return []


def _save_custom(entries):
    p = Path(CUSTOM_JSON)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(entries, indent=1), encoding="utf-8")


def register_custom(entry):
    entries = [e for e in _load_custom() if e["id"] != entry["id"]]
    entries.append(entry)
    _save_custom(entries)
    return entry


def remove_custom(model_id):
    entries = _load_custom()
    kept = [e for e in entries if e["id"] != model_id]
    _save_custom(kept)
    return len(kept) < len(entries)


def safe_filename(name):
    """Sanitize an uploaded filename, keeping the extension."""
    name = (name or "").replace("\\", "/").split("/")[-1]
    stem, dot, ext = name.rpartition(".")
    stem = re.sub(r"[^A-Za-z0-9_\-]+", "_", stem).strip("_") or "model"
    ext = re.sub(r"[^A-Za-z0-9]+", "", ext).lower()
    return f"{stem}.{ext}" if ext else stem


def unique_target(folder, filename):
    """Target path in MODELS_BASE/<folder>; avoid clobbering different files."""
    base = Path(MODELS_BASE) / folder
    base.mkdir(parents=True, exist_ok=True)
    target = base / filename
    if not target.exists():
        return target
    stem, dot, ext = filename.rpartition(".")
    for i in range(2, 100):
        cand = base / f"{stem}_{i}.{ext}" if ext else base / f"{stem}_{i}"
        if not cand.exists():
            return cand
    raise RuntimeError(f"could not find unique name for {filename}")


def make_custom_entry(*, name, family, unet, clip=None, vae=None):
    """Build a catalog entry for a user-supplied GGUF.

    unet/clip/vae: {"filename", "folder", "size_gb"} dicts; clip/vae fall back
    to the family's built-in files (clip_l + SD1.5 VAE / umt5 + Wan VAE).
    """
    base = next(e for e in MODELS if e["id"] == ("sd15-gguf-q4" if family == "sd15"
                                                  else "wan2.1-t2v-1.3b-gguf-q4"))
    import copy
    entry = copy.deepcopy(base)
    slug = re.sub(r"[^a-z0-9]+", "-", (name or "model").lower()).strip("-")[:40] or "model"
    entry_id = f"custom-{slug}"
    existing = {e["id"] for e in MODELS} | {e["id"] for e in _load_custom()}
    n = 2
    while entry_id in existing:
        entry_id = f"custom-{slug}-{n}"
        n += 1
    entry["id"] = entry_id
    entry["name"] = name or entry_id
    entry["custom"] = True
    entry["description"] = (f"Custom GGUF ({family} family) — user-added. "
                            "Generation uses the same DisTorch GPU-offload pipeline.")
    base_files = {f["role"]: dict(f) for f in entry["files"]}
    entry["files"] = [dict(unet, role="unet"),
                      dict(clip, role="clip") if clip else base_files["clip"],
                      dict(vae, role="vae") if vae else base_files["vae"]]
    unet_gb = float(unet.get("size_gb") or 0)
    entry["size_gb"] = round(sum(f.get("size_gb") or 0 for f in entry["files"]), 2)
    entry["vram_gb"] = min(MAX_VRAM_GB, round(unet_gb + 0.5, 1))
    entry["gpu_budget_gb"] = round(max(0.5, min(2.0 if family == "wan" else 2.5, unet_gb)), 1)
    entry["gpu_budget_range"] = [0.0, 3.9]
    return entry


def file_path(entry, role):
    """Absolute path where a model file lives: <MODELS_BASE>/<folder>/<filename>."""
    from pathlib import Path
    for f in entry["files"]:
        if f["role"] == role:
            return Path(MODELS_BASE) / f["folder"] / f["filename"]
    raise KeyError(role)


def clamp_steps(entry, steps):
    lo, hi = entry["steps_range"]
    return max(lo, min(hi, int(steps)))


def clamp_duration(entry, seconds):
    lo, hi = entry.get("duration_range", [1, 30])
    return int(max(lo, min(hi, float(seconds))))


def clamp_guidance(entry, guidance):
    lo, hi = entry.get("guidance_range", [1.0, 10.0])
    return round(max(lo, min(hi, float(guidance))), 2)


def clamp_top_k(entry, top_k):
    lo, hi = entry.get("top_k_range", [0, 250])
    return int(max(lo, min(hi, int(top_k))))


def clamp_seconds(entry, seconds):
    lo, hi = entry.get("seconds_range", [1, 47])
    return int(max(lo, min(hi, float(seconds))))


def clamp_tokens(entry, tokens):
    lo, hi = entry.get("tokens_range", [256, 4096])
    return int(max(lo, min(hi, int(tokens))))


def clamp_temperature(entry, temperature):
    lo, hi = entry.get("temperature_range", [0.1, 1.5])
    return round(max(lo, min(hi, float(temperature))), 2)


def clamp_top_p(entry, top_p):
    lo, hi = entry.get("top_p_range", [0.1, 1.0])
    return round(max(lo, min(hi, float(top_p))), 2)


def clamp_frames(entry, frames):
    choices = entry.get("frames_choices") or []
    if not choices:
        return None
    return min(choices, key=lambda c: abs(c - int(frames)))
