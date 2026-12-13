# 🎬 AI Media Studio

Local web app that turns text into **images, videos, music, melodies and sound
effects** with **GGUF quantized models** — built and tested on small hardware
(16 GB RAM / 4 GB VRAM, RTX 3050 Laptop 4 GB).

Everything runs **on your own computer and offline after setup**: the UI is a
local Flask server, the image/video/sound backend is a local ComfyUI server
(auto-started), and every model is a GGUF quantized file stored in `Models\`.

Maintained by **[BubacekCZ81](https://github.com/BubacekCZ81)**.

---

## What it can do

| Tab | Generator | Output |
|---|---|---|
| 🖼 **Image** | Stable Diffusion 1.5 GGUF (Q4) | PNG, up to 4K via automatic hires-fix, all aspect ratios |
| 🎬 **Video** | Wan 2.1 T2V 1.3B GGUF (Q4) | MP4, 16 fps, 1–60 s |
| 🎵 **Music** | Meta MusicGen (small) | WAV/MP3, up to 30 s |
| 🎼 **Melody** | ChatMusician GGUF via llama.cpp | WAV + MIDI + ABC (open in any DAW) |
| 🥁 **SFX** | Stable Audio Open | MP3 one-shots and loops: kicks, drum loops, synth pads, basslines, risers, ambience — with one-click presets |

Features:

- **Simple mode** (default) — only Model, Prompt, Output, GPU slider and a big
  Generate button; everything technical is folded into **⚙ Advanced**. Made for
  school use.
- **Live progress** — progress bar, live preview while the image is building,
  ETA, Stop button that also unloads the model from VRAM.
- **GPU offload slider** (LM Studio style) — choose exactly how many GB of
  model weights go into VRAM; the rest is offloaded to RAM.
- **Live VRAM / RAM / CPU meters** under the result.
- **Model manager** — installed models with sizes, one-click downloads,
  **Hugging Face browser** (search, inspect files, download into `Models\`),
  and loading of **your own GGUF files** (Custom GGUF).
- **Outputs gallery** — every result saved under `outputs\` with a metadata
  sidecar (model, prompt, seed, settings, timing), playable in-app.

## Requirements

- Windows 10/11
- **Python 3.10 – 3.13** ([python.org](https://www.python.org/downloads/) —
  tick *Add python.exe to PATH*)
- NVIDIA GPU recommended (anything with 4 GB VRAM works; without a GPU it runs
  on CPU, slowly)
- Internet for the one-time setup; ~7 GB disk for dependencies + models

## Install (one click)

1. Download/clone this repo into any folder.
2. Double-click **`INSTALL.bat`**.

It installs everything **into the project folder** (nothing system-wide):

| Step | What it does |
|---|---|
| 1–3 | Finds Python, creates `.venv\`, upgrades pip |
| 4–5 | Detects your GPU, installs PyTorch (CUDA 12.8 build, ~3 GB) |
| 6 | Installs the AI stack from `requirements.txt` |
| 7 | Downloads **ComfyUI** into `ComfyUI\` + the **ComfyUI-GGUF** and **MultiGPU** custom nodes |
| 8 | Installs the melody stack (llama.cpp CUDA wheel, symusic) |
| last | Optional: downloads starter models (SD 1.5 ~2.2 GB, Wan video ~4 GB) into `Models\` |

The installer is safe to re-run — finished steps are skipped.

**Manual alternative:** create a venv, `pip install -r requirements.txt`,
install torch with `--index-url https://download.pytorch.org/whl/cu128`, clone
ComfyUI into `ComfyUI\` and its GGUF custom node into
`ComfyUI\custom_nodes\ComfyUI-GGUF`.

## Start

```
run.bat
```

The UI opens on **http://127.0.0.1:8765**; ComfyUI starts automatically on
port 8188 on first generation.

## Use manual

- **Simple vs Advanced** — the button top right toggles. Simple hides negative
  prompt, steps, sampler sliders, model management and seed.
- **Models** — pick one in the dropdown. Download new ones in the *Models*
  section (Download button per model) or via the **🌐 Hugging Face** button
  (search → inspect files → download). Your own GGUFs: *Custom GGUF* in
  ⚙ Advanced (SD1.5-family = image, Wan = video).
- **Generate** — type a prompt, press **✨ Generate**. Watch the live preview;
  **■ Stop generating** interrupts and frees VRAM.
- **GPU offload** (⚙ Advanced, image/video tabs) — drag to decide how much of
  the model goes to VRAM; green bar = VRAM, grey = RAM offload.
- **SFX presets** — the SFX tab has one-click chips: bassline loop, synth pad,
  drum loop, hardstyle kick, 808, riser, ambience …
- **Outputs** — every file lands in `outputs\{images,videos,music,melody,sfx}`
  with a `.json` sidecar; click any result to open it full size.

## Integration manual

The whole app is driven by a small REST API on port 8765 — you can script it,
wire it into Moodle/any LMS, or drive it from another program.

The app finds its files via the **`VIDEO_ROOT`** environment variable
(default `D:\VIDEO`). Point it at the folder containing `app.py`, `Models\`,
`ComfyUI\`, `outputs\` — `run.bat` and `INSTALL.bat` set it automatically to
their own folder, so the project can live anywhere.

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/models` | GET | model catalog + install state |
| `/api/generate` | POST | start a job — body `{"model_id":"sd15-gguf-q4","kind":"image","prompt":"...","resolution":[1024,576]}` |
| `/api/status` | GET | job progress, result path, live VRAM/RAM/CPU |
| `/api/stop` | POST | interrupt the running job |
| `/api/unload` | POST | free VRAM |
| `/api/outputs` | GET | list generated files |
| `/api/hardware` | GET | GPU/RAM detection |
| `/api/download` | POST | download a catalog model (`{"model_id":...}`) |
| `/api/hf-search` · `/api/hf-files` · `/api/hf-download` | GET/POST | Hugging Face browser |
| `/api/custom-models` | POST/DELETE | register/remove your own GGUFs |

Example:

```bash
curl -X POST http://127.0.0.1:8765/api/generate \
  -H "Content-Type: application/json" \
  -d '{"model_id":"sd15-gguf-q4","kind":"image","prompt":"forest with flowers"}'
# poll http://127.0.0.1:8765/api/status until job.message == "finished"
```

Folder layout (created automatically):

```
Models\            GGUF models (diffusion_models, text_encoders, vae, clip,
                   music, melody, checkpoints, upscale_models)
outputs\           generated files per kind
ComfyUI\           backend (cloned by INSTALL.bat)
.venv\             Python environment (created by INSTALL.bat)
```

## Build a distributable package

```
build.bat                fast build: source + backend + INSTALL.bat, no models
build.bat --with-models  also bundles Models\ (~6 GB)
```

Output: `build\AI-Media-Studio-<timestamp>\` (+ zip). Copy it to a target
machine, run `INSTALL.bat` there, then `run.bat`.

## Files

| File | Purpose |
|---|---|
| `app.py` | Flask web server + REST API + job/download threads |
| `comfy_client.py` | ComfyUI server management + GGUF workflow builders + API client |
| `catalog.py` | model catalog + hardware-fit filter (pure logic) |
| `generator.py` | model file checks, downloads, output saving/metadata |
| `music_gen.py` / `melody_gen.py` | MusicGen + ChatMusician/llama.cpp pipelines |
| `static/index.html` | the web UI (single file) |
| `INSTALL.bat` | installs all dependencies into the project folder |
| `run.bat` | starts the app |
| `build.bat` | creates a distributable build |
| `scripts/fetch_models.py` | downloads catalog models into `Models\` |
| `test_units.py` | 98 unit tests |
| `test_generation.py` | real generation tests (needs downloaded models) |

## Troubleshooting

- **`CUDA available: False`** — reinstall torch:
  `.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 --force-reinstall`
- **Port 8765/8188 busy** — close the other app or edit the port in `app.py`.
- **Model won't download (401)** — the official `stabilityai/*` repos are
  gated; the catalog uses mirrors that work without an account.
- **Melody tab disabled** — llama.cpp had no CUDA wheel for your Python;
  reinstall with `--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124`.
- Re-run **`INSTALL.bat`** any time — it only installs what is missing.
