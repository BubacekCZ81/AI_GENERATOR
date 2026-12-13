"""REAL generation tests for D:\\VIDEO — GGUF via local ComfyUI backend.

    .venv\\Scripts\\python.exe test_generation.py            # both models
    .venv\\Scripts\\python.exe test_generation.py sd15       # only sd15 image
    .venv\\Scripts\\python.exe test_generation.py wan        # only wan video

Skips automatically for models whose GGUF files are not downloaded yet.
Starts the ComfyUI server itself (port 8188) if it is not running.
"""

import json
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import catalog  # noqa: E402
import comfy_client  # noqa: E402
import generator  # noqa: E402

SD15 = "sd15-gguf-q4"
WAN = "wan2.1-t2v-1.3b-gguf-q4"

SELECT = [a.lower() for a in sys.argv[1:]] or ["sd15", "wan"]

# Make sure the backend is up before any test runs
comfy_client.ensure_server()


def _generate(model_id, params):
    """Full real generation: build workflow -> queue -> wait -> fetch outputs."""
    t0 = time.time()
    entry = catalog.get(model_id)
    if entry["kind"] == "image":
        wf = comfy_client.build_image_workflow(
            unet_gguf=catalog.file_path(entry, "unet").name,
            clip_file=catalog.file_path(entry, "clip").name,
            vae_file=catalog.file_path(entry, "vae").name,
            prompt=params["prompt"], width=params["width"], height=params["height"],
            steps=params["steps"], seed=params["seed"],
            sampler=entry["sampler"], scheduler=entry["scheduler"], cfg=entry["cfg"],
            unet_size_gb=next(f["size_gb"] for f in entry["files"] if f["role"] == "unet"),
            clip_size_gb=next(f["size_gb"] for f in entry["files"] if f["role"] == "clip"),
            gpu_budget_gb=entry["gpu_budget_gb"])
    else:
        wf = comfy_client.build_video_workflow(
            unet_gguf=catalog.file_path(entry, "unet").name,
            clip_gguf=catalog.file_path(entry, "clip").name,
            vae_file=catalog.file_path(entry, "vae").name,
            prompt=params["prompt"], negative=entry["default_negative_prompt"],
            width=params["width"], height=params["height"],
            frames=params["frames"], steps=params["steps"], seed=params["seed"],
            fps=params["fps"], sampler=entry["sampler"], scheduler=entry["scheduler"],
            cfg=entry["cfg"], shift=entry["shift"],
            unet_size_gb=next(f["size_gb"] for f in entry["files"] if f["role"] == "unet"),
            clip_size_gb=next(f["size_gb"] for f in entry["files"] if f["role"] == "clip"),
            gpu_budget_gb=entry["gpu_budget_gb"])
    comfy_client.validate_workflow(wf)
    client_id = comfy_client.new_client_id()
    prompt_id = comfy_client.queue_prompt(wf, client_id)
    print(f"[{entry['kind']}] queued {prompt_id}; waiting…", flush=True)

    result = {}

    def on_done(hist_entry):
        result["history"] = hist_entry

    stop = __import__("threading").Event()
    comfy_client.listen_progress(client_id, prompt_id,
                                 on_progress=lambda v, m: print(f"  step {v}/{m}", flush=True),
                                 on_done=on_done, stop_event=stop, timeout_s=3600)
    hist = result.get("history") or comfy_client.history(prompt_id).get(prompt_id, {})
    err = hist.get("error") or hist.get("status", {}).get("status_str") == "error"
    files = comfy_client.collect_result_files(hist)
    if err or not files:
        raise RuntimeError(f"generation failed: {json.dumps(hist.get('status', {}))[:400]}")
    kind_dir = "images" if entry["kind"] == "image" else "videos"
    out = comfy_client.download_output(files[0], generator.ROOT / "outputs" / kind_dir)
    elapsed = time.time() - t0
    generator.save_metadata(out, model_id, params, elapsed)
    return Path(out), params["seed"], elapsed


class TestSd15Real(unittest.TestCase):
    """Stable Diffusion 1.5 GGUF Q4_0 → PNG in outputs/images."""

    def test_sd15_generates_valid_png(self):
        if not generator.is_installed(SD15):
            raise unittest.SkipTest(f"{SD15} GGUF files not downloaded yet")
        params = dict(prompt="a photorealistic red apple on a wooden table, soft light",
                      width=512, height=512, steps=25, seed=1234)
        print("\n[sd15] generating 512x512, 25 steps (SD1.5 GGUF Q4_0)…", flush=True)
        out_path, seed, elapsed = _generate(SD15, params)
        print(f"[sd15] finished in {elapsed:.1f}s -> {out_path}")

        p = Path(out_path)
        self.assertTrue(p.exists())
        self.assertEqual(p.parent, generator.IMAGES_DIR)
        self.assertTrue(p.stat().st_size > 20_000, "PNG suspiciously small")

        from PIL import Image
        with Image.open(p) as im:
            self.assertEqual(im.size, (512, 512))
            self.assertEqual(im.mode, "RGB")
            colors = im.convert("RGB").getcolors(maxcolors=1_000_000)
            self.assertGreater(len(colors), 100, "image looks blank")

        meta = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
        self.assertEqual(meta["model"], SD15)
        self.assertEqual(meta["params"]["seed"], 1234)


class TestWanReal(unittest.TestCase):
    """Wan 2.1 T2V 1.3B GGUF Q4_0 → MP4 in outputs/videos."""

    def test_wan_generates_valid_mp4(self):
        if not generator.is_installed(WAN):
            raise unittest.SkipTest(f"{WAN} GGUF files not downloaded yet")
        entry = catalog.get(WAN)
        params = dict(prompt="a calm ocean wave rolling onto a sandy beach, sunny day",
                      width=832, height=480, frames=33, steps=20, fps=16, seed=777)
        print(f"\n[wan] generating 832x480, {params['frames']} frames, "
              f"{params['steps']} steps (SD1.5 GGUF Q4_0)…", flush=True)
        out_path, seed, elapsed = _generate(WAN, params)
        print(f"[wan] finished in {elapsed:.1f}s -> {out_path}")

        p = Path(out_path)
        self.assertTrue(p.exists())
        self.assertEqual(p.parent, generator.VIDEOS_DIR)
        self.assertTrue(p.stat().st_size > 100_000, "MP4 suspiciously small")
        self.assertIn(b"ftyp", p.read_bytes()[:12], "not an MP4 container")

        import imageio
        reader = imageio.get_reader(str(p))
        n, first_shape = 0, None
        for i, frame in enumerate(reader):
            if i == 0:
                first_shape = frame.shape
            n += 1
        reader.close()
        self.assertEqual(n, params["frames"], f"expected {params['frames']} frames, got {n}")
        self.assertEqual(first_shape, (480, 832, 3), f"unexpected frame shape {first_shape}")

        meta = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
        self.assertEqual(meta["model"], WAN)
        self.assertEqual(meta["params"]["seed"], 777)


if __name__ == "__main__":
    suite = unittest.TestSuite()
    if "sd15" in SELECT:
        suite.addTest(TestSd15Real("test_sd15_generates_valid_png"))
    if "wan" in SELECT:
        suite.addTest(TestWanReal("test_wan_generates_valid_mp4"))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
