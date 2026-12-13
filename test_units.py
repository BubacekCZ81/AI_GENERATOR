"""Unit tests for the D:\\VIDEO app — GGUF/ComfyUI architecture.

Run:  .venv\\Scripts\\python.exe -m unittest test_units -v
No ComfyUI server and no downloaded models are required.
"""

import io
import json
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import app as app_module  # noqa: E402
import catalog  # noqa: E402
import comfy_client  # noqa: E402
import generator  # noqa: E402

def _assert_sandbox():
    """Never let tests write into the real D:\\VIDEO\\Models folder."""
    if Path(catalog.MODELS_BASE).resolve() == Path("D:/VIDEO/Models").resolve():
        raise AssertionError("test sandbox broken: MODELS_BASE points at the real Models dir")


SD15 = "sd15-gguf-q4"
WAN = "wan2.1-t2v-1.3b-gguf-q4"


# ------------------------------------------------------------------ catalog --

class TestCatalog(unittest.TestCase):
    REQUIRED = ["id", "name", "kind", "family", "size_gb", "ram_gb", "vram_gb",
                "description", "files"]
    REQUIRED_MEDIA = REQUIRED + ["resolutions", "default_resolution",
                                 "default_steps", "steps_range"]
    REQUIRED_MUSIC = REQUIRED + ["duration_range", "default_duration",
                                 "guidance_range", "default_guidance",
                                 "top_k_range", "default_top_k"]
    REQUIRED_MELODY = REQUIRED + ["tokens_range", "default_tokens",
                                  "temperature_range", "default_temperature",
                                  "top_p_range", "default_top_p"]
    REQUIRED_SFX = REQUIRED + ["seconds_range", "default_seconds",
                               "default_steps", "steps_range"]

    def test_every_entry_has_required_fields(self):
        req_for = {"music": self.REQUIRED_MUSIC, "melody": self.REQUIRED_MELODY,
                   "sfx": self.REQUIRED_SFX}
        for e in catalog.MODELS:
            for f in req_for.get(e["kind"], self.REQUIRED_MEDIA):
                self.assertIn(f, e, f"{e.get('id')} missing field {f}")

    def test_all_entries_fit_target_hardware(self):
        for e in catalog.MODELS:
            self.assertTrue(catalog.fits(e), f"{e['id']} does not fit target hardware")
            self.assertLessEqual(e["ram_gb"], catalog.MAX_RAM_GB)
            self.assertLessEqual(e["vram_gb"], catalog.MAX_VRAM_GB)

    def test_catalog_is_gguf_only(self):
        """Image/video transformers + text encoders are GGUF. The in-app audio
        models are the exception: ChatMusician is a GGUF itself, MusicGen and
        Stable Audio Open ship safetensors (no usable GGUF exists)."""
        for e in catalog.MODELS:
            if e["kind"] == "melody":
                self.assertTrue(any(f["filename"].endswith(".gguf")
                                    for f in e["files"]),
                                f"{e['id']} melody model must be GGUF")
                continue
            if e["kind"] in ("music", "sfx"):
                self.assertTrue(any(f["filename"].endswith(".safetensors")
                                    for f in e["files"]))
                continue
            roles = {f["role"] for f in e["files"]}
            self.assertIn("unet", roles)
            unet = next(f for f in e["files"] if f["role"] == "unet")
            self.assertTrue(unet["filename"].endswith(".gguf"),
                            f"{e['id']} transformer must be a .gguf file")
            clip_roles = [f for f in e["files"] if f["role"].startswith("clip")]
            for f in clip_roles:  # the BIG text encoders must be GGUF;
                if f["size_gb"] > 1:  # tiny clip_l may stay safetensors
                    self.assertTrue(f["filename"].endswith(".gguf"),
                                    f"{e['id']} text encoder must be .gguf, got {f['filename']}")

    def test_big_safetensors_packages_excluded(self):
        ids = {e["id"] for e in catalog.MODELS}
        for mid in catalog.KNOWN_EXCLUDED:
            self.assertNotIn(mid, ids)

    def test_kinds_are_valid(self):
        fam = {"music": "musicgen", "melody": "chatmusician", "sfx": "stable_audio"}
        for e in catalog.MODELS:
            if e["kind"] in fam:
                self.assertEqual(e["family"], fam[e["kind"]])
            else:
                self.assertIn(e["kind"], ("image", "video"))
                self.assertIn(e["family"], ("sd_gguf", "wan_gguf"))

    def test_video_model_frames_are_4k1_and_fps_set(self):
        e = catalog.get(WAN)
        self.assertTrue(e.get("frames_choices"))
        for f in e["frames_choices"]:
            self.assertEqual((f - 1) % 4, 0)
        self.assertTrue(e.get("fps"))
        self.assertTrue(e.get("shift"))

    def test_file_sizes_sum_to_size_gb(self):
        for e in catalog.MODELS:
            total = sum(f["size_gb"] for f in e["files"])
            self.assertAlmostEqual(total, e["size_gb"], delta=0.3,
                                   msg=f"{e['id']} file sizes {total} != {e['size_gb']}")

    def test_file_path_uses_models_base(self):
        e = catalog.get(SD15)
        p = catalog.file_path(e, "unet")
        self.assertEqual(p, Path(catalog.MODELS_BASE) / "diffusion_models" / "stable-diffusion-v1-5-pruned-emaonly-Q4_0.gguf")
        with self.assertRaises(KeyError):
            catalog.file_path(e, "nope")

    def test_get_unknown_raises(self):
        with self.assertRaises(KeyError):
            catalog.get("no/such-model")

    def test_clamp_steps(self):
        e = catalog.get(SD15)
        self.assertEqual(catalog.clamp_steps(e, 999), e["steps_range"][1])
        self.assertEqual(catalog.clamp_steps(e, 0), e["steps_range"][0])

    def test_clamp_frames_picks_nearest_valid(self):
        e = catalog.get(WAN)
        self.assertEqual(catalog.clamp_frames(e, 34), 33)
        self.assertEqual(catalog.clamp_frames(e, 100), 97)
        self.assertEqual(catalog.clamp_frames(e, 2), 17)


# ------------------------------------------------------- workflow builders --

# Minimal fake of ComfyUI's /object_info for validate_workflow tests
FAKE_INFO = {k: {"input": {"required": {}}} for k in [
    "UnetLoaderGGUF", "CLIPLoaderGGUF", "VAELoader", "VAEDecodeTiled",
    "UnetLoaderGGUFDisTorchMultiGPU", "CLIPLoaderGGUFDisTorchMultiGPU",
    "CLIPTextEncode", "EmptyLatentImage", "ModelSamplingSD3", "LatentUpscale",
    "WanImageToVideo", "KSampler", "VAEDecode", "CreateVideo", "SaveImage",
    "SaveVideo", "UpscaleModelLoader", "ImageUpscaleWithModel", "ImageScale",
]}


class TestWorkflowBuilders(unittest.TestCase):
    def test_image_workflow_structure(self):
        wf = comfy_client.build_image_workflow(
            unet_gguf="stable-diffusion-v1-5-pruned-emaonly-Q4_0.gguf",
            clip_file="clip_l.safetensors", vae_file="sd-vae.safetensors",
            prompt="a cat", width=512, height=512, steps=2, seed=42)
        classes = [n["class_type"] for n in wf.values()]
        for expected in ("UnetLoaderGGUFDisTorchMultiGPU", "CLIPLoaderGGUFDisTorchMultiGPU",
                         "CLIPTextEncode", "VAELoader", "EmptyLatentImage", "KSampler",
                         "VAEDecode", "SaveImage"):
            self.assertIn(expected, classes)
        self.assertEqual(wf["1"]["inputs"]["unet_name"], "stable-diffusion-v1-5-pruned-emaonly-Q4_0.gguf")
        self.assertEqual(wf["2"]["inputs"]["clip_name"], "clip_l.safetensors")
        self.assertEqual(wf["2"]["inputs"]["type"], "stable_diffusion")
        # no budget given -> everything in VRAM (virtual_vram_gb 0)
        self.assertEqual(wf["1"]["inputs"]["virtual_vram_gb"], 0.0)
        self.assertEqual(wf["2"]["inputs"]["virtual_vram_gb"], 0.0)
        self.assertEqual(wf["6"]["inputs"]["width"], 512)
        ks = next(n for n in wf.values() if n["class_type"] == "KSampler")["inputs"]
        self.assertEqual(ks["seed"], 42)
        self.assertEqual(ks["cfg"], 1.0)
        self.assertEqual(ks["steps"], 2)

    def test_image_workflow_connections_valid(self):
        wf = comfy_client.build_image_workflow(
            unet_gguf="a.gguf", clip_file="c.safetensors",
            vae_file="d.safetensors", prompt="x")
        self.assertTrue(comfy_client.validate_workflow(wf, info=FAKE_INFO))

    def test_video_workflow_structure(self):
        wf = comfy_client.build_video_workflow(
            unet_gguf="Wan2.1-T2V-1.3B-Q4_0.gguf",
            clip_gguf="umt5-xxl-encoder-Q4_K_S.gguf",
            vae_file="Wan2_1_VAE_bf16.safetensors",
            prompt="ocean wave", width=832, height=480, frames=33, steps=20,
            seed=777, fps=16)
        classes = [n["class_type"] for n in wf.values()]
        for expected in ("UnetLoaderGGUFDisTorchMultiGPU", "CLIPLoaderGGUFDisTorchMultiGPU",
                         "CLIPTextEncode", "VAELoader", "ModelSamplingSD3", "WanImageToVideo",
                         "KSampler", "VAEDecode", "CreateVideo", "SaveVideo"):
            self.assertIn(expected, classes)
        self.assertEqual(wf["2"]["inputs"]["type"], "wan")
        wan = next(n for n in wf.values() if n["class_type"] == "WanImageToVideo")["inputs"]
        self.assertEqual(wan["width"], 832)
        self.assertEqual(wan["height"], 480)
        self.assertEqual(wan["length"], 33)  # 4k+1 frames
        ms = next(n for n in wf.values() if n["class_type"] == "ModelSamplingSD3")["inputs"]
        self.assertEqual(ms["shift"], 8.0)
        cv = next(n for n in wf.values() if n["class_type"] == "CreateVideo")["inputs"]
        self.assertEqual(cv["fps"], 16)
        sv = next(n for n in wf.values() if n["class_type"] == "SaveVideo")["inputs"]
        self.assertEqual(sv["format"], "mp4")

    def test_tiled_vae_used_only_for_large_resolutions(self):
        small = comfy_client.build_image_workflow(
            unet_gguf="a.gguf", clip_file="c.safetensors", vae_file="d.safetensors",
            prompt="x", width=512, height=512)
        self.assertIn("VAEDecode", [n["class_type"] for n in small.values()])
        self.assertNotIn("VAEDecodeTiled", [n["class_type"] for n in small.values()])

        # image hires decodes at the small in-range size -> plain VAEDecode
        hd = comfy_client.build_image_workflow(
            unet_gguf="a.gguf", clip_file="c.safetensors", vae_file="d.safetensors",
            prompt="x", width=1920, height=1080)
        self.assertNotIn("VAEDecodeTiled", [n["class_type"] for n in hd.values()])
        self.assertTrue(comfy_client.validate_workflow(hd, info=FAKE_INFO))

        uhd = comfy_client.build_image_workflow(
            unet_gguf="a.gguf", clip_file="c.safetensors", vae_file="d.safetensors",
            prompt="x", width=3840, height=2160)
        self.assertNotIn("VAEDecodeTiled", [n["class_type"] for n in uhd.values()])

        hd_video = comfy_client.build_video_workflow(
            unet_gguf="a.gguf", clip_gguf="b.gguf", vae_file="d.safetensors",
            prompt="x", width=1920, height=1080, frames=33)
        self.assertIn("VAEDecodeTiled", [n["class_type"] for n in hd_video.values()])
        self.assertTrue(comfy_client.validate_workflow(hd_video, info=FAKE_INFO))

    def test_hires_fix_structure(self):
        # small res: single sampling pass, no latent upscale, no pixel upscale
        small = comfy_client.build_image_workflow(
            unet_gguf="a.gguf", clip_file="c.safetensors", vae_file="d.safetensors",
            prompt="x", width=512, height=512)
        self.assertNotIn("LatentUpscale", [n["class_type"] for n in small.values()])
        self.assertNotIn("ImageScale", [n["class_type"] for n in small.values()])

        with mock.patch.object(comfy_client, "_find_upscaler", return_value="4x-UltraSharp.pth"):
            hd = comfy_client.build_image_workflow(
                unet_gguf="a.gguf", clip_file="c.safetensors", vae_file="d.safetensors",
                prompt="x", width=1920, height=1080)
        classes = [n["class_type"] for n in hd.values()]
        self.assertIn("LatentUpscale", classes)
        self.assertIn("UpscaleModelLoader", classes)
        self.assertIn("ImageUpscaleWithModel", classes)
        self.assertIn("ImageScale", classes)
        # exactly one latent refine hop, capped inside the native range
        ups = [n for n in hd.values() if n["class_type"] == "LatentUpscale"]
        self.assertEqual(len(ups), 1)
        self.assertLessEqual(max(ups[0]["inputs"]["width"], ups[0]["inputs"]["height"]),
                             comfy_client.SD15_NATIVE_MAX)
        dn = [n["inputs"]["denoise"] for n in hd.values() if n["class_type"] == "KSampler"]
        self.assertEqual(dn, [1.0, 0.55])
        # decode happens at the small size; pixel chain reaches the exact target
        self.assertEqual(hd["8"]["inputs"]["samples"][0], "r1")
        self.assertEqual(hd["12"]["inputs"]["width"], 1920)
        self.assertEqual(hd["12"]["inputs"]["height"], 1080)
        self.assertEqual(hd["9"]["inputs"]["images"][0], "12")
        self.assertTrue(comfy_client.validate_workflow(hd, info=FAKE_INFO))

        # without the upscaler file: lanczos fallback, still exact target
        with mock.patch.object(comfy_client, "_find_upscaler", return_value=None):
            fb = comfy_client.build_image_workflow(
                unet_gguf="a.gguf", clip_file="c.safetensors", vae_file="d.safetensors",
                prompt="x", width=1920, height=1080)
        self.assertNotIn("UpscaleModelLoader", [n["class_type"] for n in fb.values()])
        self.assertEqual(fb["12"]["inputs"]["image"][0], "8")
        self.assertTrue(comfy_client.validate_workflow(fb, info=FAKE_INFO))

        # UHD: same single latent hop, exact 3840x2160 pixel target
        with mock.patch.object(comfy_client, "_find_upscaler", return_value=None):
            uhd = comfy_client.build_image_workflow(
                unet_gguf="a.gguf", clip_file="c.safetensors", vae_file="d.safetensors",
                prompt="x", width=3840, height=2160)
        self.assertEqual([n for n in uhd.values()
                          if n["class_type"] == "LatentUpscale"][0]["inputs"]["width"], 832)
        self.assertEqual(uhd["12"]["inputs"]["width"], 3840)
        self.assertTrue(comfy_client.validate_workflow(uhd, info=FAKE_INFO))

    def test_new_resolution_and_duration_options(self):
        img = catalog.get(SD15)
        res = {tuple(r) for r in img["resolutions"]}
        for want in ((1280, 720), (1920, 1080), (3840, 2160), (1080, 1920), (1024, 768)):
            self.assertIn(want, res, f"missing {want} for image model")
        vid = catalog.get(WAN)
        res = {tuple(r) for r in vid["resolutions"]}
        for want in ((1280, 720), (1920, 1080)):
            self.assertIn(want, res, f"missing {want} for video model")
        self.assertIn(961, vid["frames_choices"])  # 60 s at 16 fps
        self.assertEqual((961 - 1) % 4, 0)

    def test_video_workflow_connections_valid(self):
        wf = comfy_client.build_video_workflow(
            unet_gguf="a.gguf", clip_gguf="b.gguf", vae_file="c.safetensors", prompt="x")
        self.assertTrue(comfy_client.validate_workflow(wf, info=FAKE_INFO))

    def test_validate_rejects_unknown_class(self):
        wf = {"1": {"class_type": "NoSuchNode", "inputs": {}}}
        with self.assertRaises(ValueError):
            comfy_client.validate_workflow(wf, info=FAKE_INFO)

    def test_gpu_budget_offload_math(self):
        # budget >= size -> whole model in VRAM (virtual_vram_gb 0)
        wf = comfy_client.build_image_workflow(
            unet_gguf="a.gguf", clip_file="c.safetensors", vae_file="d.safetensors",
            prompt="x", unet_size_gb=1.57, clip_size_gb=0.25, gpu_budget_gb=2.5)
        self.assertEqual(wf["1"]["inputs"]["virtual_vram_gb"], 0.0)
        self.assertEqual(wf["2"]["inputs"]["virtual_vram_gb"], 0.0)
        self.assertEqual(wf["1"]["inputs"]["device"], "cuda:0")

        # budget < size -> remainder offloaded to RAM, rounded to 0.1
        wf = comfy_client.build_video_workflow(
            unet_gguf="a.gguf", clip_gguf="b.gguf", vae_file="c.safetensors",
            prompt="x", unet_size_gb=0.87, clip_size_gb=2.86, gpu_budget_gb=2.0)
        self.assertEqual(wf["1"]["inputs"]["virtual_vram_gb"], 0.0)
        self.assertEqual(wf["2"]["inputs"]["virtual_vram_gb"], 0.9)

        # tiny budget -> everything over budget goes to RAM
        wf = comfy_client.build_image_workflow(
            unet_gguf="a.gguf", clip_file="c.safetensors", vae_file="d.safetensors",
            prompt="x", unet_size_gb=1.57, clip_size_gb=0.25, gpu_budget_gb=1.0)
        self.assertEqual(wf["1"]["inputs"]["virtual_vram_gb"], 0.6)
        self.assertEqual(wf["2"]["inputs"]["virtual_vram_gb"], 0.0)

        # budget 0 -> everything offloaded to RAM
        wf = comfy_client.build_video_workflow(
            unet_gguf="a.gguf", clip_gguf="b.gguf", vae_file="c.safetensors",
            prompt="x", unet_size_gb=0.87, clip_size_gb=2.86, gpu_budget_gb=0.0)
        self.assertEqual(wf["1"]["inputs"]["virtual_vram_gb"], 0.9)
        self.assertEqual(wf["2"]["inputs"]["virtual_vram_gb"], 2.9)

        # negative budget clamps to 0, not negative
        wf = comfy_client.build_video_workflow(
            unet_gguf="a.gguf", clip_gguf="b.gguf", vae_file="c.safetensors",
            prompt="x", unet_size_gb=0.87, clip_size_gb=2.86, gpu_budget_gb=99.0)
        self.assertEqual(wf["1"]["inputs"]["virtual_vram_gb"], 0.0)
        self.assertEqual(wf["2"]["inputs"]["virtual_vram_gb"], 0.0)

    def test_catalog_has_gpu_budget_fields(self):
        for mid in (SD15, WAN):
            e = catalog.get(mid)
            self.assertIn("gpu_budget_gb", e)
            self.assertEqual(len(e["gpu_budget_range"]), 2)
            lo, hi = e["gpu_budget_range"]
            self.assertEqual(lo, 0.0, mid)  # slider allows full offload
            self.assertEqual(hi, 3.9, mid)  # slider tops out near the 4 GB card
            self.assertLessEqual(lo, e["gpu_budget_gb"], mid)
            self.assertLessEqual(e["gpu_budget_gb"], hi, mid)

    def test_validate_rejects_dangling_connection(self):
        wf = {"1": {"class_type": "KSampler", "inputs": {"model": ["99", 0]}}}
        with self.assertRaises(ValueError):
            comfy_client.validate_workflow(wf, info=FAKE_INFO)

    def test_model_names_extraction(self):
        info = {
            "UnetLoaderGGUF": {"input": {"required": {"unet_name": (["a.gguf"],)}}},
            "CLIPLoaderGGUF": {"input": {"required": {"clip_name": (["b.gguf"],)}}},
            "VAELoader": {"input": {"required": {"vae_name": (["c.safetensors"],)}}},
        }
        names = comfy_client.model_names_from_object_info(info)
        self.assertEqual(names["unet"], ["a.gguf"])
        self.assertEqual(names["clip"], ["b.gguf"])
        self.assertEqual(names["vae"], ["c.safetensors"])

    def test_parse_preview_frame_jpeg(self):
        import struct as _struct
        frame = _struct.pack(">I", 1) + _struct.pack(">I", 1) + b"\xff\xd8\xff\xe0jpegdata\xff\xd9"
        out = comfy_client.parse_preview_frame(frame)
        self.assertEqual(out[0], "image/jpeg")
        self.assertEqual(out[1], b"\xff\xd8\xff\xe0jpegdata\xff\xd9")

    def test_parse_preview_frame_png(self):
        import struct as _struct
        frame = _struct.pack(">I", 1) + _struct.pack(">I", 2) + b"\x89PNG\r\n\x1a\nrest"
        out = comfy_client.parse_preview_frame(frame)
        self.assertEqual(out[0], "image/png")
        self.assertEqual(out[1], b"\x89PNG\r\n\x1a\nrest")

    def test_parse_preview_frame_with_metadata(self):
        import struct as _struct
        meta = json.dumps({"image_type": "image/png", "prompt_id": "abc"}).encode()
        payload = _struct.pack(">I", len(meta)) + meta + b"\x89PNGDATA"
        frame = _struct.pack(">I", 4) + payload
        out = comfy_client.parse_preview_frame(frame)
        self.assertEqual(out[0], "image/png")
        self.assertEqual(out[1], b"\x89PNGDATA")

    def test_parse_preview_frame_rejects_garbage(self):
        self.assertIsNone(comfy_client.parse_preview_frame(b"short"))
        self.assertIsNone(comfy_client.parse_preview_frame(b"\x00" * 4 + b"\x00\x00\x00\x09"))  # unknown event
        self.assertIsNone(comfy_client.parse_preview_frame(None))
        import struct as _struct
        # event 1 but empty image payload
        self.assertIsNone(comfy_client.parse_preview_frame(_struct.pack(">I", 1) + _struct.pack(">I", 1)))


# ------------------------------------------------------------- file logic --

class TestInstalledAndOutputs(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        patcher = mock.patch.object(catalog, "MODELS_BASE", str(self.tmp))
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _touch_model_files(self, model_id, sizes=None):
        _assert_sandbox()
        e = catalog.get(model_id)
        for i, f in enumerate(e["files"]):
            p = Path(catalog.MODELS_BASE) / f["folder"] / f["filename"]
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"x" * ((sizes or {}).get(f["role"], 10)))

    def test_is_installed_false_when_missing(self):
        self.assertFalse(generator.is_installed(SD15))

    def test_is_installed_true_when_all_files_present(self):
        self._touch_model_files(WAN)
        self.assertTrue(generator.is_installed(WAN))

    def test_is_installed_false_when_file_empty(self):
        e = catalog.get(WAN)
        self._touch_model_files(WAN)
        p = Path(catalog.MODELS_BASE) / e["files"][0]["folder"] / e["files"][0]["filename"]
        p.write_bytes(b"")
        self.assertFalse(generator.is_installed(WAN))

    def test_installed_size_gb(self):
        self._touch_model_files(SD15, sizes={"unet": 1_570_000_000})
        size = generator.installed_size_gb(SD15)
        self.assertGreaterEqual(size, 1.5)

    def test_sanitize(self):
        out = generator._sanitize('a/b\\c:d*e?f"g<h>i|j k')
        for ch in '\\/:*?"<>|':
            self.assertNotIn(ch, out)
        self.assertEqual(generator._sanitize("///"), "output")

    def test_unique_path(self):
        d = self.tmp / "out"
        d.mkdir()
        p1 = generator._unique_path(d, "img_x", "png")
        p1.touch()
        p2 = generator._unique_path(d, "img_x", "png")
        self.assertNotEqual(p1, p2)

    def test_metadata_sidecar(self):
        f = self.tmp / "img_a.png"
        f.write_bytes(b"x")
        mp = generator.save_metadata(f, WAN, {"prompt": "hi", "seed": 1}, 1.23)
        data = json.loads(mp.read_text(encoding="utf-8"))
        self.assertEqual(data["model"], WAN)
        self.assertEqual(data["params"]["seed"], 1)
        self.assertIn("ComfyUI", data["backend"])

    def test_list_outputs_both_kinds(self):
        generator.IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        generator.VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
        img = generator.IMAGES_DIR / "img_probe.png"
        vid = generator.VIDEOS_DIR / "vid_probe.mp4"
        img.write_bytes(b"x")
        vid.write_bytes(b"y")
        try:
            outs = generator.list_outputs()
            kinds = {o["kind"] for o in outs}
            self.assertIn("image", kinds)
            self.assertIn("video", kinds)
        finally:
            img.unlink(missing_ok=True)
            vid.unlink(missing_ok=True)


# ----------------------------------------------------------- comfy client --

class TestComfyClient(unittest.TestCase):
    def test_collect_result_files_multiple_keys(self):
        hist = {"outputs": {
            "9": {"images": [{"filename": "a.png", "subfolder": "image", "type": "output"}]},
            "11": {"videos": [{"filename": "b.mp4", "subfolder": "video", "type": "output"}]},
        }}
        files = comfy_client.collect_result_files(hist)
        self.assertEqual(len(files), 2)
        self.assertEqual({f["filename"] for f in files}, {"a.png", "b.mp4"})

    def test_collect_empty(self):
        self.assertEqual(comfy_client.collect_result_files({"outputs": {}}), [])
        self.assertEqual(comfy_client.collect_result_files({}), [])

    def test_queue_prompt_payload(self):
        with mock.patch.object(comfy_client, "_http_json",
                               return_value={"prompt_id": "abc-123"}) as hj:
            pid = comfy_client.queue_prompt({"1": {}}, client_id="cid")
            self.assertEqual(pid, "abc-123")

    def test_free_backend_models_posts_free(self):
        def fake_http(path, **kw):
            if path == "/queue":
                return {"queue_running": [], "queue_pending": []}
            self.assertEqual(path, "/free")
            self.assertEqual(kw["payload"],
                             {"unload_models": True, "free_memory": True})
            self.assertEqual(kw["method"], "POST")
            return {}
        with mock.patch.object(comfy_client, "_http_json", side_effect=fake_http):
            self.assertTrue(comfy_client.free_backend_models())

    def test_free_backend_models_skips_when_busy(self):
        # unloading models mid-run would push the running job's weights to
        # RAM — the free must be skipped while the queue is busy
        def fake_http(path, **kw):
            if path == "/queue":
                return {"queue_running": [{"prompt_id": "x"}], "queue_pending": []}
            raise AssertionError(f"must not call {path} while busy")
        with mock.patch.object(comfy_client, "_http_json", side_effect=fake_http):
            self.assertFalse(comfy_client.free_backend_models())

    def test_free_backend_models_swallows_errors(self):
        with mock.patch.object(comfy_client, "_http_json",
                               side_effect=OSError("down")):
            self.assertFalse(comfy_client.free_backend_models())

    def test_interrupt_generation_posts_interrupt_and_deletes_pending(self):
        calls = []

        def fake_http(path, **kw):
            calls.append((path, kw.get("method"), kw.get("payload")))
            return {}

        with mock.patch.object(comfy_client, "_http_json", side_effect=fake_http):
            ok = comfy_client.interrupt_generation("pid-1")
        self.assertTrue(ok)
        self.assertIn(("/interrupt", "POST", {}), calls)
        self.assertIn(("/queue", "POST", {"delete": ["pid-1"]}), calls)

    def test_interrupt_generation_never_raises(self):
        with mock.patch.object(comfy_client, "_http_json",
                               side_effect=OSError("down")):
            self.assertFalse(comfy_client.interrupt_generation("pid-1"))

    def test_http_json_accepts_empty_200(self):
        # ComfyUI's POST /interrupt returns 200 with an empty body
        resp = mock.MagicMock()
        resp.__enter__.return_value.read.return_value = b""
        resp.__enter__.return_value.status = 200
        with mock.patch.object(comfy_client.urllib.request, "urlopen",
                               return_value=resp):
            self.assertEqual(comfy_client._http_json("/interrupt", method="POST", payload={}), {})

    def test_read_model_placement_parses_log(self):
        log = (
            "[INFO] Requested to load AutoencoderKL\n"
            "[INFO] loaded completely; 300.0 MB usable, 250.0 MB loaded\n"
            "[INFO] Requested to load WanVAE\n"
            "[INFO] Model WanVAE prepared for dynamic VRAM loading. 241MB Staged. 0 patches attached.\n"
            "[INFO] Requested to load WanTEModel\n"
            "[INFO] loaded partially; 1829.38 MB usable, 0.00 MB loaded, "
            "3900.69 MB offloaded, 6043.38 MB buffer reserved, lowvram patches: 0\n"
            "[INFO] Requested to load WAN21\n"
            "[INFO] loaded completely; 856.81 MB usable, 850.62 MB loaded, full load: True\n"
        )
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "comfy_server.log"
            log_path.write_text("Requested to load SD1ClipModel\n"
                                "loaded completely; 100.0 MB usable, 90.0 MB loaded\n")
            old_size = log_path.stat().st_size
            with mock.patch.object(comfy_client, "LOG_PATH", log_path):
                # old run's entry is visible from offset 0
                pre = comfy_client.read_model_placement(0)
                self.assertEqual(len(pre), 1)
                self.assertEqual(pre[0]["role"], "clip")
                self.assertEqual(pre[0]["vram_mb"], 90.0)
                # mark position, append the new run's lines, parse from mark
                pos = comfy_client.mark_log_position()
                self.assertEqual(pos, old_size)
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(log)
                pl = comfy_client.read_model_placement(pos)
                by_model = {p["model"]: p for p in pl}
                self.assertEqual(by_model["WanTEModel"]["role"], "clip")
                self.assertEqual(by_model["WanTEModel"]["vram_mb"], 0.0)
                self.assertEqual(by_model["WanTEModel"]["ram_mb"], 3900.7)
                self.assertEqual(by_model["WAN21"]["role"], "unet")
                self.assertEqual(by_model["WAN21"]["vram_mb"], 850.6)
                self.assertEqual(by_model["WAN21"]["ram_mb"], 0.0)
                self.assertEqual(by_model["AutoencoderKL"]["role"], "vae")
                self.assertEqual(by_model["AutoencoderKL"]["vram_mb"], 250.0)
                self.assertEqual(by_model["WanVAE"]["role"], "vae")
                self.assertEqual(by_model["WanVAE"]["vram_mb"], 241.0)

    def test_read_model_placement_missing_log(self):
        with mock.patch.object(comfy_client, "LOG_PATH",
                               Path("Z:/nonexistent/comfy.log")):
            self.assertEqual(comfy_client.read_model_placement(), [])

    def test_download_output_writes_file(self):
        class FakeResp:
            def read(self, n=-1):
                return b"PNGDATA"

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False
        tmp = Path(tempfile.mkdtemp())
        try:
            with mock.patch.object(comfy_client.urllib.request, "urlopen",
                                   return_value=FakeResp()):
                dest = comfy_client.download_output(
                    {"filename": "x.png", "subfolder": "", "type": "output"}, tmp)
            self.assertEqual(dest.read_bytes(), b"PNGDATA")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_listen_progress_fallback_polling(self):
        calls = {"progress": 0, "done": 0}

        def hist_side(prompt_id):
            return {prompt_id: {"status": {"completed": True},
                                "outputs": {"9": {"images": [{"filename": "f.png"}]}}}}

        with mock.patch.object(comfy_client, "history", side_effect=hist_side):
            stop = mock.MagicMock()
            stop.is_set.return_value = False
            comfy_client.listen_progress("cid", "pid",
                                         on_progress=lambda v, m: calls.__setitem__("progress", calls["progress"] + 1),
                                         on_done=lambda h: calls.__setitem__("done", calls["done"] + 1),
                                         stop_event=stop, timeout_s=2)
        self.assertEqual(calls["done"], 1)

    def test_server_up_false_when_unreachable(self):
        with mock.patch.object(comfy_client, "_http_json", side_effect=OSError("refused")):
            self.assertFalse(comfy_client.server_up(timeout=0.1))


# ------------------------------------------------------------- API tests --

class TestAPI(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        patcher = mock.patch.object(catalog, "MODELS_BASE", str(self.tmp))
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher2 = mock.patch.object(catalog, "CUSTOM_JSON", str(self.tmp / "custom_models.json"))
        patcher2.start()
        self.addCleanup(patcher2.stop)
        self.client = app_module.app.test_client()
        app_module.STATE["download"].update(active=False, model_id=None, error=None)
        app_module.STATE["job"].update(active=False, stage="idle", model_id=None,
                                       result=None, error=None, step=0, total_steps=0)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_open_folder_endpoint(self):
        with mock.patch("os.startfile", create=True) as sf:
            r = self.client.post("/api/open-folder")
            self.assertEqual(r.status_code, 200)
            self.assertIn("outputs", r.get_json()["opened"])
            sf.assert_called_once()

    def _install(self, model_id):
        _assert_sandbox()
        e = catalog.get(model_id)
        for f in e["files"]:
            p = Path(catalog.MODELS_BASE) / f["folder"] / f["filename"]
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"data")

    def test_models_endpoint_lists_gguf_catalog(self):
        r = self.client.get("/api/models")
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        ids = {m["id"] for m in data}
        self.assertIn(SD15, ids)
        self.assertIn(WAN, ids)
        for m in data:
            if m["kind"] in ("music", "sfx"):
                continue  # in-app audio models ship safetensors, no usable GGUF
            self.assertTrue(any(f["filename"].endswith(".gguf") for f in m["files"]))

    def test_hardware_endpoint(self):
        r = self.client.get("/api/hardware")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["max_ram_gb"], 16)
        self.assertEqual(r.get_json()["max_vram_gb"], 4)

    def test_download_unknown_400(self):
        self.assertEqual(self.client.post("/api/download",
                                          json={"model_id": "x/y"}).status_code, 400)

    def test_download_while_active_409(self):
        app_module.STATE["download"]["active"] = True
        self.assertEqual(self.client.post("/api/download",
                                          json={"model_id": SD15}).status_code, 409)

    def test_download_already_installed_409(self):
        self._install(SD15)
        self.assertEqual(self.client.post("/api/download",
                                          json={"model_id": SD15}).status_code, 409)

    def test_generate_unknown_model_400(self):
        self.assertEqual(self.client.post(
            "/api/generate", json={"model_id": "x/y", "prompt": "hi"}).status_code, 400)

    def test_generate_not_installed_400(self):
        self.assertEqual(self.client.post(
            "/api/generate", json={"model_id": SD15, "prompt": "hi"}).status_code, 400)

    def test_generate_missing_prompt_400(self):
        self._install(SD15)
        self.assertEqual(self.client.post(
            "/api/generate", json={"model_id": SD15, "prompt": "  "}).status_code, 400)

    def test_generate_bad_resolution_400(self):
        self._install(SD15)
        for res in ("123x999", "nonsense", "256x256"):
            self.assertEqual(self.client.post(
                "/api/generate",
                json={"model_id": SD15, "prompt": "hi", "resolution": res}).status_code, 400)

    def test_generate_bad_seed_400(self):
        self._install(SD15)
        self.assertEqual(self.client.post(
            "/api/generate",
            json={"model_id": SD15, "prompt": "hi", "seed": "abc"}).status_code, 400)

    def test_generate_busy_409(self):
        self._install(SD15)
        app_module.STATE["job"]["active"] = True
        try:
            self.assertEqual(self.client.post(
                "/api/generate", json={"model_id": SD15, "prompt": "hi"}).status_code, 409)
        finally:
            app_module.STATE["job"]["active"] = False

    def test_stop_endpoint_sets_event_and_interrupts(self):
        self._install(SD15)
        app_module.STATE["job"]["active"] = True
        ev = __import__("threading").Event()
        app_module.STOP["event"] = ev
        app_module.STOP["requested"] = False
        app_module.STOP["prompt_id"] = "pid-9"
        try:
            with mock.patch.object(app_module.comfy_client, "interrupt_generation",
                                   return_value=True) as ig:
                r = self.client.post("/api/stop")
                self.assertEqual(r.status_code, 200)
                self.assertTrue(r.get_json()["stopping"])
                self.assertTrue(app_module.STOP["requested"])
                self.assertTrue(ev.is_set())
                ig.assert_called_once_with("pid-9")
        finally:
            app_module.STATE["job"]["active"] = False
            app_module.STOP["requested"] = False

    def test_stop_endpoint_409_when_idle(self):
        self.assertEqual(self.client.post("/api/stop").status_code, 409)

    def test_generate_video_frames_clamped(self):
        self._install(WAN)
        with mock.patch.object(app_module, "_run_generation_job") as job:
            r = self.client.post("/api/generate", json={
                "model_id": WAN, "prompt": "hi", "resolution": "832x480",
                "frames": 100, "steps": 999, "seed": "5"})
            self.assertEqual(r.status_code, 202)
            params = r.get_json()["params"]
            self.assertEqual(params["frames"], 97)
            self.assertEqual(params["steps"], 30)

    def test_generate_image_default_negative_applied(self):
        # SD1.5 with an empty negative produced hazy output — the model's
        # recommended default must be applied server-side.
        self._install(SD15)
        with mock.patch.object(app_module, "_run_generation_job"):
            r = self.client.post("/api/generate", json={"model_id": SD15, "prompt": "hi"})
            self.assertEqual(r.status_code, 202)
            params = r.get_json()["params"]
            self.assertEqual(params["negative_prompt"],
                             catalog.get(SD15)["default_negative_prompt"])

    def test_generate_image_user_negative_kept(self):
        self._install(SD15)
        with mock.patch.object(app_module, "_run_generation_job"):
            r = self.client.post(
                "/api/generate",
                json={"model_id": SD15, "prompt": "hi", "negative_prompt": "custom neg"})
            self.assertEqual(r.status_code, 202)
            self.assertEqual(r.get_json()["params"]["negative_prompt"], "custom neg")

    def test_generate_video_frames_seed_and_kind(self):
        self._install(WAN)
        with mock.patch.object(app_module, "_run_generation_job"):
            r = self.client.post("/api/generate", json={
                "model_id": WAN, "prompt": "hi", "resolution": "832x480",
                "frames": 100, "steps": 999, "seed": "5"})
            params = r.get_json()["params"]
            self.assertEqual(params["seed"], 5)
            self.assertEqual(params["kind"], "video")

    def test_generate_success_end_to_end_mocked_comfy(self):
        from PIL import Image
        self._install(SD15)

        def fake_run(model_id, params):
            out_dir = generator.IMAGES_DIR
            out_dir.mkdir(parents=True, exist_ok=True)
            p = out_dir / f"img_mock_{int(time.time()*1000)}.png"
            Image.new("RGB", (4, 4)).save(p)
            generator.save_metadata(p, model_id, params, 0.5)
            app_module._set_job(stage="done", active=False, result=str(p).replace("\\", "/"),
                                message="finished", elapsed=0.5)

        with mock.patch.object(app_module, "_run_generation_job", side_effect=fake_run):
            r = self.client.post("/api/generate", json={
                "model_id": SD15, "prompt": "a cat", "resolution": "512x512", "seed": "9"})
            self.assertEqual(r.status_code, 202)
            self.assertEqual(r.get_json()["params"]["seed"], 9)
            st = self.client.get("/api/status").get_json()
            self.assertEqual(st["job"]["stage"], "done")
            self.assertTrue(Path(st["job"]["result"]).exists())
            outs = self.client.get("/api/outputs").get_json()
            self.assertTrue(any(o["name"] == Path(st["job"]["result"]).name for o in outs))
            Path(st["job"]["result"]).unlink(missing_ok=True)
            Path(st["job"]["result"]).with_suffix(".json").unlink(missing_ok=True)

    def test_index_page_served(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"D:\\VIDEO", r.data)


# ------------------------------------------------------------ custom ggufs --

class TestCustomModels(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        for attr, name in (("MODELS_BASE", "models"), ("CUSTOM_JSON", "custom_models.json")):
            p = mock.patch.object(catalog, attr, str(self.tmp / name))
            p.start()
            self.addCleanup(p.stop)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_sd15_defaults_use_builtin_clip_and_vae(self):
        e = catalog.make_custom_entry(
            name="My SD", family="sd15",
            unet={"filename": "mine.gguf", "folder": "diffusion_models", "size_gb": 1.1})
        self.assertTrue(e["custom"])
        self.assertEqual(e["kind"], "image")
        roles = {f["role"]: f["filename"] for f in e["files"]}
        self.assertEqual(roles["unet"], "mine.gguf")
        self.assertEqual(roles["clip"], "clip_l.safetensors")
        self.assertEqual(roles["vae"], "vae-ft-mse-840000-ema-pruned.safetensors")
        self.assertEqual(e["id"], "custom-my-sd")
        catalog.register_custom(e)
        self.assertEqual(catalog.get(e["id"])["name"], "My SD")

    def test_wan_entry_with_custom_clip(self):
        e = catalog.make_custom_entry(
            name="Wan 14B", family="wan",
            unet={"filename": "w14b.gguf", "folder": "diffusion_models", "size_gb": 9.0},
            clip={"filename": "umt5_q8.gguf", "folder": "text_encoders", "size_gb": 4.5})
        self.assertEqual(e["kind"], "video")
        roles = {f["role"]: f["filename"] for f in e["files"]}
        self.assertEqual(roles["clip"], "umt5_q8.gguf")
        self.assertEqual(roles["vae"], "Wan2_1_VAE_bf16.safetensors")
        self.assertEqual(e["vram_gb"], 4.0)  # capped at MAX_VRAM_GB
        self.assertTrue(catalog.fits(e))     # custom models bypass the hardware filter

    def test_register_remove_roundtrip_and_catalog(self):
        e = catalog.make_custom_entry(
            name="Test", family="sd15",
            unet={"filename": "t.gguf", "folder": "diffusion_models", "size_gb": 0.5})
        catalog.register_custom(e)
        ids = {m["id"] for m in catalog.catalog()}
        self.assertIn(e["id"], ids)
        self.assertTrue(catalog.remove_custom(e["id"]))
        self.assertNotIn(e["id"], {m["id"] for m in catalog.catalog()})
        with self.assertRaises(KeyError):
            catalog.get(e["id"])

    def test_duplicate_names_get_unique_ids(self):
        a = catalog.make_custom_entry(name="Dup", family="sd15",
                                      unet={"filename": "a.gguf", "folder": "diffusion_models", "size_gb": 0.1})
        catalog.register_custom(a)
        b = catalog.make_custom_entry(name="Dup", family="sd15",
                                      unet={"filename": "b.gguf", "folder": "diffusion_models", "size_gb": 0.1})
        catalog.register_custom(b)
        self.assertNotEqual(a["id"], b["id"])
        self.assertEqual(b["id"], "custom-dup-2")

    def test_safe_filename_and_unique_target(self):
        self.assertEqual(catalog.safe_filename("My Model (v2)!.GGUF"), "My_Model_v2.gguf")
        t1 = catalog.unique_target("diffusion_models", "same.gguf")
        t1.write_bytes(b"x")
        t2 = catalog.unique_target("diffusion_models", "same.gguf")
        self.assertNotEqual(t1, t2)
        self.assertEqual(t2.name, "same_2.gguf")


class TestCustomAPI(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        for attr, name in (("MODELS_BASE", "models"), ("CUSTOM_JSON", "custom_models.json")):
            p = mock.patch.object(catalog, attr, str(self.tmp / name))
            p.start()
            self.addCleanup(p.stop)
        self.client = app_module.app.test_client()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _upload(self, gguf_bytes=b"GGUF" + b"\x00" * 500, name="Test model", family="sd15"):
        return self.client.post("/api/custom-models", data={
            "name": name, "family": family,
            "unet": (io.BytesIO(gguf_bytes), "mymodel.gguf"),
        }, content_type="multipart/form-data")

    def test_upload_list_delete_roundtrip(self):
        _assert_sandbox()
        r = self._upload()
        self.assertEqual(r.status_code, 201, r.get_json())
        entry = r.get_json()
        self.assertEqual(entry["id"], "custom-test-model")
        self.assertTrue(entry["custom"])
        # file landed in the sandboxed models dir
        p = Path(catalog.MODELS_BASE) / "diffusion_models" / "mymodel.gguf"
        self.assertTrue(p.exists())
        # shows up in /api/models
        ids = {m["id"] for m in self.client.get("/api/models").get_json()}
        self.assertIn(entry["id"], ids)
        # delete
        d = self.client.delete(f"/api/custom-models/{entry['id']}")
        self.assertEqual(d.status_code, 200)
        ids = {m["id"] for m in self.client.get("/api/models").get_json()}
        self.assertNotIn(entry["id"], ids)

    def test_upload_rejects_non_gguf_magic(self):
        r = self._upload(gguf_bytes=b"NOPE" + b"\x00" * 100)
        self.assertEqual(r.status_code, 400)
        self.assertIn("not a valid GGUF", r.get_json()["error"])

    def test_upload_rejects_missing_unet(self):
        r = self.client.post("/api/custom-models", data={
            "name": "x", "family": "sd15"}, content_type="multipart/form-data")
        self.assertEqual(r.status_code, 400)

    def test_upload_rejects_bad_family(self):
        r = self._upload(family="flux")
        self.assertEqual(r.status_code, 400)

    def test_delete_builtin_rejected(self):
        r = self.client.delete(f"/api/custom-models/{SD15}")
        self.assertEqual(r.status_code, 400)


class TestMusicAndHF(unittest.TestCase):
    """Music tab (MusicGen) + Hugging Face browser endpoints."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        for mod, attr in ((catalog, "MODELS_BASE"), (generator, "MODELS_DIR")):
            p = mock.patch.object(mod, attr, str(self.tmp) if attr == "MODELS_BASE"
                                  else self.tmp)
            p.start()
            self.addCleanup(p.stop)
        patcher = mock.patch.object(catalog, "CUSTOM_JSON", str(self.tmp / "custom_models.json"))
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher2 = mock.patch.object(generator, "ROOT", self.tmp)
        patcher2.start()
        self.addCleanup(patcher2.stop)
        self.client = app_module.app.test_client()
        app_module.STATE["download"].update(active=False, model_id=None, error=None)
        app_module.STATE["job"].update(active=False, stage="idle", model_id=None,
                                       result=None, error=None, step=0, total_steps=0)
        app_module.HF_DL.update(active=False, repo_id=None, error=None, done=False)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _install_music(self):
        e = catalog.get("musicgen-small")
        _assert_sandbox()
        for f in e["files"]:
            p = Path(catalog.MODELS_BASE) / f["folder"] / f["filename"]
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"x" * 10)

    def test_clamp_duration_guidance_top_k(self):
        e = catalog.get("musicgen-small")
        self.assertEqual(catalog.clamp_duration(e, 0), 1)
        self.assertEqual(catalog.clamp_duration(e, 999), 30)
        self.assertEqual(catalog.clamp_duration(e, 12.4), 12)
        self.assertEqual(catalog.clamp_guidance(e, 0.1), 1.0)
        self.assertEqual(catalog.clamp_guidance(e, 55), 10.0)
        self.assertEqual(catalog.clamp_top_k(e, -5), 0)
        self.assertEqual(catalog.clamp_top_k(e, 9999), 250)

    def test_music_generate_validates_and_starts(self):
        self._install_music()
        with mock.patch.object(app_module, "_run_music_job") as job:
            r = self.client.post("/api/generate", json={
                "model_id": "musicgen-small", "prompt": "lofi hip hop",
                "duration": 999, "guidance": 3.0, "top_k": 250, "seed": "random"})
            self.assertEqual(r.status_code, 202)
            self.assertEqual(r.get_json()["params"]["duration"], 30)  # clamped
            self.assertNotIn("steps", r.get_json()["params"])
            job.start()  # silence "never awaited" style lints; thread may have run
        app_module.STATE["job"].update(active=False)

    def test_music_generate_requires_prompt(self):
        self._install_music()
        r = self.client.post("/api/generate", json={
            "model_id": "musicgen-small", "prompt": "  "})
        self.assertEqual(r.status_code, 400)

    def test_music_generate_bad_seed(self):
        self._install_music()
        with mock.patch.object(app_module, "_run_music_job"):
            r = self.client.post("/api/generate", json={
                "model_id": "musicgen-small", "prompt": "x", "seed": "abc"})
            self.assertEqual(r.status_code, 400)
        app_module.STATE["job"].update(active=False)

    def test_music_generate_not_installed(self):
        r = self.client.post("/api/generate", json={
            "model_id": "musicgen-small", "prompt": "x"})
        self.assertEqual(r.status_code, 400)
        self.assertIn("not installed", r.get_json()["error"])

    def test_list_outputs_includes_music(self):
        mdir = self.tmp / "outputs" / "music"
        mdir.mkdir(parents=True, exist_ok=True)
        (mdir / "song.wav").write_bytes(b"RIFF")
        items = generator.list_outputs()
        wav = [i for i in items if i["kind"] == "music"]
        self.assertTrue(wav)
        self.assertEqual(wav[0]["url"], "/outputs/music/song.wav")

    def test_hf_search_requires_q(self):
        self.assertEqual(self.client.get("/api/hf-search").status_code, 400)

    def test_hf_files_requires_repo(self):
        self.assertEqual(self.client.get("/api/hf-files").status_code, 400)
        self.assertEqual(
            self.client.get("/api/hf-files?repo=noname").status_code, 400)

    def test_hf_folder_for(self):
        self.assertEqual(app_module._hf_folder_for("model.safetensors", "musicgen"), "music")
        self.assertEqual(app_module._hf_folder_for("big-model-Q4_K_M.gguf", "sd15"),
                         "diffusion_models")
        self.assertEqual(app_module._hf_folder_for("clip_l.gguf", "sd15"), "clip")
        self.assertEqual(app_module._hf_folder_for("umt5-xxl.gguf", "wan"), "text_encoders")
        self.assertEqual(app_module._hf_folder_for("vae.sd", "sd15"), "vae")

    def test_hf_download_validates(self):
        self.assertEqual(self.client.post("/api/hf-download", json={
            "repo_id": "noname", "files": ["a.gguf"]}).status_code, 400)
        self.assertEqual(self.client.post("/api/hf-download", json={
            "repo_id": "a/b", "files": []}).status_code, 400)
        self.assertEqual(self.client.post("/api/hf-download", json={
            "repo_id": "a/b", "files": ["a.gguf"], "family": "flux"}).status_code, 400)

    def test_hf_download_starts(self):
        with mock.patch.object(app_module, "_do_hf_download"):
            r = self.client.post("/api/hf-download", json={
                "repo_id": "owner/repo", "files": ["model-Q4_K_M.gguf"],
                "family": "sd15", "name": "My model"})
        self.assertEqual(r.status_code, 202)
        self.assertEqual(r.get_json()["file_count"], 1)
        app_module.HF_DL.update(active=False, done=False)

    def test_hf_download_busy_conflict(self):
        app_module.HF_DL.update(active=True)
        r = self.client.post("/api/hf-download", json={
            "repo_id": "a/b", "files": ["a.gguf"]})
        self.assertEqual(r.status_code, 409)
        app_module.HF_DL.update(active=False, done=False)

    # ---------------- melody (ChatMusician) ----------------

    def _install_melody(self):
        _assert_sandbox()
        p = Path(catalog.MODELS_BASE) / "melody" / "ChatMusician.Q3_K_M.gguf"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * 10)

    def test_melody_clamps(self):
        e = catalog.get("chatmusician-q3")
        self.assertEqual(catalog.clamp_tokens(e, 1), 256)
        self.assertEqual(catalog.clamp_tokens(e, 99999), 1792)
        self.assertEqual(catalog.clamp_temperature(e, 99), 1.5)
        self.assertEqual(catalog.clamp_temperature(e, 0.01), 0.1)
        self.assertEqual(catalog.clamp_top_p(e, 2.0), 1.0)

    def test_melody_generate_validates(self):
        self._install_melody()
        with mock.patch.object(app_module, "_run_melody_job"):
            r = self.client.post("/api/generate", json={
                "model_id": "chatmusician-q3", "prompt": "a happy folk jig",
                "max_tokens": 99, "temperature": 55})
            self.assertEqual(r.status_code, 202)
            p = r.get_json()["params"]
            self.assertEqual(p["max_tokens"], 256)     # clamped
            self.assertEqual(p["temperature"], 1.5)    # clamped
        app_module.STATE["job"].update(active=False)

    def test_melody_generate_requires_install(self):
        r = self.client.post("/api/generate", json={
            "model_id": "chatmusician-q3", "prompt": "x"})
        self.assertEqual(r.status_code, 400)

    def test_abc_render_end_to_end(self):
        import melody_gen
        import wave
        import tempfile
        abc = ("X:1\nT:t\nM:4/4\nL:1/8\nK:G\n"
               "D2G2 ABcA|BAGE D2D2|D2G2 ABcA|BAGE D4|")
        base = Path(tempfile.mkdtemp()) / "t"
        mid, wav = melody_gen._render(abc, base)
        self.assertTrue(mid.exists())
        w = wave.open(str(wav))
        self.assertGreater(w.getnframes(), 0)
        w.close()

    # ---------------- sfx (Stable Audio Open) ----------------

    def test_sfx_clamps(self):
        e = catalog.get("stable-audio-open")
        self.assertEqual(catalog.clamp_seconds(e, 0), 1)
        self.assertEqual(catalog.clamp_seconds(e, 999), 47)
        self.assertEqual(catalog.clamp_steps(e, 5), 10)
        self.assertEqual(catalog.clamp_steps(e, 5000), 150)

    def test_sfx_generate_validates(self):
        self._install_melody()  # helper just creates files; reuse pattern below
        _assert_sandbox()
        e = catalog.get("stable-audio-open")
        for f in e["files"]:
            p = Path(catalog.MODELS_BASE) / f["folder"] / f["filename"]
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"x" * 10)
        with mock.patch.object(app_module, "_run_generation_job"):
            r = self.client.post("/api/generate", json={
                "model_id": "stable-audio-open", "prompt": "hardstyle kick",
                "seconds": 999, "steps": 9999})
            self.assertEqual(r.status_code, 202)
            p = r.get_json()["params"]
            self.assertEqual(p["seconds"], 47)
            self.assertEqual(p["steps"], 150)
        app_module.STATE["job"].update(active=False)

    def test_audio_workflow_builds(self):
        wf = comfy_client.build_audio_workflow(
            checkpoint_file="model.safetensors", clip_file="t5.safetensors",
            prompt="kick", seconds=8, steps=100, seed=1)
        self.assertIn("CheckpointLoaderSimple", wf["1"]["class_type"])
        self.assertEqual(wf["2"]["class_type"], "CLIPLoader")
        self.assertEqual(wf["8"]["class_type"], "SaveAudioMP3")
        # all connection references point at existing nodes
        for node in wf.values():
            for v in node["inputs"].values():
                if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str):
                    self.assertIn(v[0], wf, f"dangling connection to {v[0]}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
