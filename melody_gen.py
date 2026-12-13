"""ChatMusician melody generation for D:\\VIDEO.

A GGUF language model (m-a-p ChatMusician, Qwen2-4B fine-tune) writes melodies
as ABC notation. The ABC is parsed with symusic, rendered to audio with a small
built-in additive synth (no external binaries) and saved as .wav + .mid + .abc.

llama.cpp runs on the GPU through the Vulkan wheel; the whole Q3_K_M file
(~3.3 GB) fits in 4 GB VRAM.
"""

import gc
import os
import re
import time
import threading
from pathlib import Path

ROOT = Path(os.environ.get("VIDEO_ROOT", "D:/VIDEO"))
MODEL_DIR = ROOT / "Models" / "melody"
OUT_DIR = ROOT / "outputs" / "melody"
MODEL_FILE = "ChatMusician.Q3_K_M.gguf"

LLM = None                     # cached llama_cpp.Llama after first load
_lock = threading.Lock()
_stop_flag = threading.Event()


class MelodyStopped(Exception):
    """Raised inside generation when the user pressed Stop."""


def model_path():
    return MODEL_DIR / MODEL_FILE


def is_installed():
    p = model_path()
    return p.exists() and p.stat().st_size > 0


def request_stop():
    _stop_flag.set()


def reset_stop():
    _stop_flag.clear()


def unload_model():
    """Drop the cached model and free its VRAM/RAM."""
    global LLM
    with _lock:
        LLM = None
    gc.collect()


def load_model(seed=None):
    """Load (once) and return the llama_cpp.Llama instance.

    Tries full GPU offload first; a 4 GB card needs a short context and
    quantized KV cache to fit the 3.3 GB Q3_K_M model. If the GPU context
    still can't be created, falls back to partial offload, then to CPU.
    """
    global LLM
    if LLM is not None:
        return LLM
    with _lock:
        if LLM is not None:
            return LLM
        # The CUDA wheel needs the CUDA runtime DLLs that ship inside torch;
        # put every site-packages/<pkg>/lib directory on the DLL search path.
        import glob as _glob
        import sys as _sys
        sp = [_sys.prefix, str(ROOT / ".venv")]
        for base in sp:
            for d in _glob.glob(base + "/Lib/site-packages/*/lib") + \
                     _glob.glob(base + "/lib/python*/site-packages/*/lib"):
                try:
                    os.add_dll_directory(d)
                except Exception:
                    pass
                if d not in os.environ.get("PATH", ""):
                    os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
        from llama_cpp import Llama
        attempts = [
            dict(n_gpu_layers=-1, n_ctx=2048, flash_attn=True,
                 type_k=8, type_v=8),          # whole model in VRAM, small KV
            dict(n_gpu_layers=16, n_ctx=2048),  # half in VRAM, half in RAM
            dict(n_gpu_layers=0, n_ctx=2048),   # CPU only (slow but always works)
        ]
        last = None
        for kw in attempts:
            try:
                LLM = Llama(model_path=str(model_path()),
                            seed=seed if seed is not None else -1,
                            verbose=False, **kw)
                return LLM
            except Exception as e:  # noqa: BLE001
                last = e
                LLM = None
        raise RuntimeError(f"could not create llama.cpp context: {last}")


SYSTEM = ("You are ChatMusician, an AI composer. Reply ONLY with one tune in "
          "ABC notation starting with X:1. No explanations, no markdown.")


def _chat_prompt(user_prompt):
    # Qwen1.5 (ChatML) template, built manually — the GGUF ships no template.
    return (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
            f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n")


def generate(prompt, max_tokens=1536, temperature=0.8, top_p=0.95, seed=None,
             on_progress=None):
    """Generate a melody; return (wav_path, mid_path, abc_text, elapsed).

    on_progress(done_tokens, max_tokens) reports progress. Raises MelodyStopped
    when the user stopped the job.
    """
    reset_stop()
    t0 = time.time()
    llm = load_model()
    if seed is not None:
        try:
            llm.set_seed(int(seed) & 0x7FFFFFFF)
        except Exception:
            pass

    text = ""
    out_path = None
    for chunk in llm.create_completion(
            prompt=_chat_prompt(prompt), max_tokens=int(max_tokens),
            temperature=float(temperature), top_p=float(top_p),
            repeat_penalty=1.15,   # otherwise the model loops the same bars
            stop=["<|im_end|>", "<|endoftext|>", "\n\n\n"], stream=True):
        text += chunk["choices"][0]["text"]
        if _stop_flag.is_set():
            raise MelodyStopped()
        if on_progress and len(text) % 120 < 6:
            try:
                on_progress(min(len(text) // 4, max_tokens), max_tokens)
            except Exception:
                pass

    abc = _extract_abc(text)
    if not abc:
        raise RuntimeError("the model did not return valid ABC notation — try again "
                           "or lower the temperature")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    slug = "".join(c if c.isalnum() else "_" for c in prompt)[:40].strip("_") or "melody"
    base = OUT_DIR / f"melody_{slug}_{stamp}"
    (base.with_suffix(".abc")).write_text(abc, encoding="utf-8")
    mid_path, wav_path = _render(abc, base)
    return wav_path, mid_path, abc, round(time.time() - t0, 1)


def _extract_abc(text):
    """Pull the first complete ABC tune out of the model output."""
    m = re.search(r"X:\d+\s*\n.*?(?:\n\s*\n|$)", text, re.S)
    if not m:
        return None
    abc = m.group(0).strip()
    # a tune needs a key and at least one bar of notes
    if "K:" not in abc or not re.search(r"K:.*\n[^\n]*[A-Ga-g]", abc):
        return None
    return abc


def _render(abc, base):
    """ABC -> (MIDI file, WAV file) via symusic + built-in synth."""
    import wave
    import numpy as np
    import symusic

    score = symusic.Score.from_abc(abc)
    score.dump_midi(str(base.with_suffix(".mid")))

    tpq = score.ticks_per_quarter or 480
    qpm = score.tempos[0].qpm if score.tempos else 120.0
    spq = 60.0 / qpm                      # seconds per quarter note

    end_ticks = max([n.time + n.duration for t in score.tracks for n in t.notes]
                    + [tpq])
    total_s = min(120.0, end_ticks / tpq * spq + 1.0)
    sr = 32000
    buf = np.zeros(int(total_s * sr), dtype=np.float64)

    def _tick_to_s(ticks):
        return ticks / tpq * spq

    for track in score.tracks:
        program = getattr(track, "program", 0) or 0
        is_drums = getattr(track, "is_drum", False)
        for n in track.notes:
            if is_drums:
                _add_hit(buf, _tick_to_s(n.time), n.velocity, sr)
                continue
            _add_note(buf, _tick_to_s(n.time), _tick_to_s(n.duration),
                      n.pitch, n.velocity, program, sr)

    peak = np.max(np.abs(buf)) or 1.0
    if peak > 0.99:
        buf = buf * (0.99 / peak)
    pcm = (buf * 32767.0).astype("<i2")
    wav_path = base.with_suffix(".wav")
    with wave.open(str(wav_path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return base.with_suffix(".mid"), wav_path


def _add_note(buf, start_s, dur_s, pitch, velocity, program, sr):
    """Simple additive piano-ish/bass-ish synth voice."""
    import numpy as np
    i0 = max(0, int(start_s * sr))
    n = max(1, int(min(dur_s, 4.0) * sr))
    if i0 + n > len(buf):
        n = len(buf) - i0
    if n <= 0:
        return
    f = 440.0 * 2 ** ((pitch - 69) / 12.0)
    if f <= 0 or f > sr / 2 - 100:
        return
    t = np.arange(n) / sr
    # timbre: brighter for high programs (leads), rounder for bass/piano
    wave = (np.sin(2 * np.pi * f * t)
            + 0.35 * np.sin(2 * np.pi * 2 * f * t)
            + 0.15 * np.sin(2 * np.pi * 3 * f * t)
            + (0.10 * np.sin(2 * np.pi * 4 * f * t) if program not in (32, 33) else 0.0))
    # decay envelope (piano-like), velocity -> amplitude
    vel = max(0.05, min(1.0, velocity / 127.0))
    env = np.exp(-2.2 * t / max(dur_s, 0.08)) * vel
    attack = np.minimum(1.0, t / 0.008)
    buf[i0:i0 + n] += wave * env * attack * 0.5


def _add_hit(buf, start_s, velocity, sr):
    """A short percussive noise burst for drum tracks."""
    import numpy as np
    i0 = max(0, int(start_s * sr))
    n = int(0.12 * sr)
    if i0 + n > len(buf):
        n = len(buf) - i0
    if n <= 0:
        return
    rng = np.random.default_rng(int(start_s * 1000) % 2**31)
    t = np.arange(n) / sr
    noise = rng.standard_normal(n) * np.exp(-30 * t)
    thump = np.sin(2 * np.pi * 90 * np.exp(-18 * t) * t) * np.exp(-22 * t)
    vel = max(0.05, min(1.0, velocity / 127.0))
    buf[i0:i0 + n] += (noise * 0.4 + thump) * vel * 0.6
