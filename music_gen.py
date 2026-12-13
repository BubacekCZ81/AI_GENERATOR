"""MusicGen text-to-music generation for D:\\VIDEO.

Runs Meta's MusicGen (transformers) directly in the app process — no ComfyUI.
The model is loaded once and cached; generation is interruptible and reports
progress through a token-counting streamer.
"""

import os
import time
import threading
from pathlib import Path

ROOT = Path(os.environ.get("VIDEO_ROOT", "D:/VIDEO"))
MODEL_DIR = ROOT / "Models" / "music"
OUT_DIR = ROOT / "outputs" / "music"

PIPE = None            # cached (model, processor) after first load
_lock = threading.Lock()
_stop_flag = threading.Event()


class MusicStopped(Exception):
    """Raised inside generation when the user pressed Stop."""


def is_installed():
    return (MODEL_DIR / "model.safetensors").exists() and \
           (MODEL_DIR / "config.json").exists()


def request_stop():
    _stop_flag.set()


def reset_stop():
    _stop_flag.clear()


def unload_model():
    """Drop the cached model and free its VRAM/RAM."""
    global PIPE
    with _lock:
        PIPE = None
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


class _ProgressStreamer:
    """Counts generated audio tokens; aborts generation on stop_flag."""

    def __init__(self, total, on_progress):
        self.count = 0
        self.total = max(1, int(total))
        self.on_progress = on_progress

    def put(self, value):
        self.count += 1
        if _stop_flag.is_set():
            raise MusicStopped()
        if self.on_progress and self.count % 25 == 0:
            try:
                self.on_progress(min(self.count, self.total), self.total)
            except Exception:
                pass

    def end(self):
        pass


def load_model():
    """Load (once) and return (model, processor) on the best available device."""
    global PIPE
    if PIPE is not None:
        return PIPE
    with _lock:
        if PIPE is not None:
            return PIPE
        import torch
        from transformers import AutoProcessor, MusicgenForConditionalGeneration

        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        processor = AutoProcessor.from_pretrained(str(MODEL_DIR))
        model = MusicgenForConditionalGeneration.from_pretrained(
            str(MODEL_DIR), torch_dtype=dtype)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device)
        model.eval()
        PIPE = (model, processor)
        return PIPE


def generate(prompt, seconds=10, guidance=3.0, top_k=250, seed=None,
             on_progress=None):
    """Generate music, write a .wav into outputs/music, return (path, elapsed).

    on_progress(step, total) reports audio-token progress. Raises MusicStopped
    when the user stopped the job.
    """
    reset_stop()
    t0 = time.time()
    import torch

    model, processor = load_model()
    sr = model.config.audio_encoder.sampling_rate      # 32000
    frame_rate = model.config.audio_encoder.frame_rate  # ~50 tokens / s
    total = max(1, int(float(seconds) * float(frame_rate)))

    if seed is not None:
        torch.manual_seed(int(seed) & 0x7FFFFFFF)

    inputs = processor(text=[prompt], padding=True, return_tensors="pt").to(
        model.device)
    gen_kwargs = dict(do_sample=True, guidance_scale=float(guidance),
                      max_new_tokens=total)
    if top_k and int(top_k) > 0:
        gen_kwargs["top_k"] = int(top_k)

    streamer = _ProgressStreamer(total, on_progress)
    try:
        with torch.no_grad():
            audio = model.generate(**inputs, streamer=streamer, **gen_kwargs)
    except MusicStopped:
        raise
    arr = audio[0, 0].float().cpu().numpy()   # mono float32 [-1, 1]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    slug = "".join(c if c.isalnum() else "_" for c in prompt)[:40].strip("_") or "music"
    out = OUT_DIR / f"music_{slug}_{stamp}.wav"
    _write_wav(out, arr, sr)
    return out, round(time.time() - t0, 1)


def _write_wav(path, samples, sample_rate):
    """Write float32 [-1,1] samples as a 16-bit PCM WAV (stdlib only)."""
    import wave
    import numpy as np
    data = np.clip(samples, -1.0, 1.0)
    pcm = (data * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(pcm.tobytes())
