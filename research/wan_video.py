"""SOMAR video lab. One local stable-diffusion.cpp CPU job per participant.

Set --engine, --models, --shared and --ffmpeg to trusted local paths.
The laboratory uses the 75c49f8 CLI. All model downloads are separate.
"""
import argparse
import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time

ENC = "umt5-xxl-encoder-Q4_K_M.gguf"
VAE21 = "Wan2_1_VAE_fp32.safetensors"
VAE22 = "wan2.2_vae.safetensors"
A14 = "Wan2.2-T2V-A14B-{}Noise-Q4_0.gguf"
ANISORA = "AniSora-v3-Q4_K_M.gguf"
VISION = "clip_vision_h.safetensors"
LORA = "wan2.2_t2v_lightx2v_4steps_lora_v1.1_{}_noise"
CHECKSUMS = {
    # woctordho/AniSora-v3-GGUF at c17882c2 and Comfy-Org/Wan_2.1_ComfyUI_repackaged at ddc3310a.
    ANISORA: "83d47d29a5527163b6989a130e1609c160568bbcd61f7d2729584fbe05ba31ea",
    VISION: "64a7ef761bfccbadbaa3da77366aac4185a6c58fa5de5f589b42a65bcc21f161",
    ENC: "17cf97a5bbbc60a646d6105b832b6f657ce904a8a1ad970e4b59df0c67584a40",
    VAE21: "fd1531e31cdd20af005a9fb66e69afe4ea481a6db9b07cd889ece2e1ca2e67b9",
    VAE22: "e40321bd36b9709991dae2530eb4ac303dd168276980d3e9bc4b6e2b75fed156",
    "Wan2.1-T2V-1.3B-Q8_0.gguf": "30a44f695b4275a915810120360d6fd26152ec303c2226b5152ec33a93c380e4",
    "Wan2.2-TI2V-5B-Q5_K_M.gguf": "4424633a876511b9be58a41119f7c9d762ea92b3cb74649cdb43cac850e42dba",
    A14.format("High"): "3bf215a4b67bf19cab96ecdaa1cf0cc8f66143e33e2b6bbab038e3ab0e48b89a",
    A14.format("Low"): "892a353ea21c6d8a55ab558e2f5cc72cc4ab360485b9f328c3bc780aac2d38c1",
    LORA.format("high") + ".safetensors": "698321cb86bd30c4af06c9b84e656a1048c8cb54e06d50694536fb5de37fde41",
    LORA.format("low") + ".safetensors": "ec95216e614b3c132c11bfb387b11feedf62163150ccc9068bca8a189771e75a",
}
MODELS = {
    "1.3b": ("Wan2.1-T2V-1.3B-Q8_0.gguf", VAE21, 16, 16),
    "5b": ("Wan2.2-TI2V-5B-Q5_K_M.gguf", VAE22, 32, 24),
    "a14b": (A14.format("Low"), VAE21, 16, 16),
    "anisora-v3": (ANISORA, VAE21, 16, 16),
}


def inputs(a):
    model, vae, _, _ = MODELS[a.profile]
    shared = a.shared or a.models
    yield a.models / model
    yield shared / ENC
    yield (a.models if vae == VAE22 else shared) / vae
    if a.profile == "anisora-v3":
        yield shared / VISION
    if a.profile == "a14b":
        yield a.models / A14.format("High")
        if a.lightning:
            for part in ("low", "high"):
                yield a.models / (LORA.format(part) + ".safetensors")


def plan(a, output):
    _, _, align, fps = MODELS[a.profile]
    if min(a.width, a.height) < 64 or a.width % align or a.height % align:
        raise ValueError(f"Expected dimensions divisible by {align} and >= 64")
    if a.frames < 5 or (a.frames - 1) % 4:
        raise ValueError("Use 4n+1 frames, n >= 1")
    if a.threads < 1 or a.steps < 1 or a.shift <= 0 or a.cfg < 1:
        raise ValueError("Invalid sampling configuration")
    if a.lightning and (a.profile != "a14b" or a.steps != 4 or a.cfg != 1):
        raise ValueError("Lightning preset requires a14b, four steps and CFG 1")
    if not a.prompt.strip() or "<lora:" in a.prompt.lower() or "<lora:" in a.negative.lower():
        raise ValueError("Use plain text. LoRA selection belongs to the preset.")
    paths = list(inputs(a))
    args = [a.engine, "-M", "vid_gen", "--backend", "cpu", "-t", a.threads,
            "--diffusion-model", paths[0], "--t5xxl", paths[1], "--vae", paths[2],
            "--mmap", "--attn-type", "flash", "--sampling-method", "euler",
            "--scheduler", "simple", "--cfg-scale", a.cfg, "--flow-shift", a.shift,
            "--video-frames", a.frames, "-W", a.width, "-H", a.height, "--fps", fps,
            "-s", a.seed, "--output", output]
    prompt = a.prompt
    steps = a.steps
    if a.profile == "a14b":
        high = a.high if a.high is not None else steps // 2
        if not 0 < high < steps:
            raise ValueError("Both noise stages must run")
        steps -= high
        args.extend(["--high-noise-diffusion-model", paths[3], "--high-noise-steps", high])
        if a.lightning:
            args.extend(["--lora-model-dir", a.models, "--lora-apply-mode", "forward"])
            prompt += f"<lora:{paths[4].stem}:1><lora:|high_noise|{paths[5].stem}:1>"
    if a.profile == "anisora-v3":
        if not a.image:
            raise ValueError("AniSora v3 requires a starting image")
        args.extend(["--clip_vision", paths[3]])
    if a.image:
        if a.profile not in ("5b", "anisora-v3") or not a.image.is_file():
            raise ValueError("A reference image requires an image-to-video profile and a readable file")
        args.extend(["-i", a.image.resolve()])
    if a.tile:
        args.extend(["--vae-tiling", "--vae-tile-size", a.tile, "--vae-tile-overlap", 0.25])
    if a.ram:
        args.extend(["--max-ram", a.ram])
    if a.dry_run:
        args.append("--dry-run")
    args.extend(["--steps", steps, "-p", prompt, "-n", a.negative])
    return list(map(str, args))


def free_mib():
    if os.name == "nt":
        class Status(ctypes.Structure):
            _fields_ = [("size", ctypes.c_uint32), ("load", ctypes.c_uint32),
                        ("total", ctypes.c_uint64), ("available", ctypes.c_uint64),
                        ("rest", ctypes.c_uint64 * 5)]
        result = Status()
        result.size = ctypes.sizeof(result)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(result)):
            raise ctypes.WinError()
        return result.available // 1048576
    return int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) // 1024


def bound_resident_memory(child, mib):
    """Only cap the CPU worker. File-backed weights may be mapped beyond this size."""
    if not mib:
        return
    if os.name != "nt" or mib < 64:
        raise ValueError("--ws-mib requires Windows and at least 64 MiB")
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    limit = api.SetProcessWorkingSetSizeEx
    limit.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint32)
    limit.restype = ctypes.c_int
    # QUOTA_LIMITS_HARDWS_MAX_ENABLE. This never changes a system setting.
    if not limit(int(child._handle), 1024 * 1024, mib * 1024 * 1024, 4):
        raise ctypes.WinError(ctypes.get_last_error())
    print(f"Worker resident memory cap: {mib} MiB", flush=True)


def guarded(command, a, env):
    thermal = next((f.parent / "temp1_input" for f in Path("/sys/class/hwmon").glob("*/name")
                    if f.read_text().strip() == "k10temp"), None) if os.name != "nt" else None
    if a.require_thermal and thermal is None:
        raise RuntimeError("No k10temp sensor")
    reserve = a.reserve
    low = free_mib()
    if low < reserve:
        raise MemoryError("Memory reserve unavailable")
    start = time.monotonic()
    peak = None
    paused = False
    print(f"Starting {a.profile}, {a.width}x{a.height}, {a.frames} frames, "
          f"temperature sensor={bool(thermal)}", flush=True)
    flags = (subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
             if os.name == "nt" else 0)
    p = subprocess.Popen(command, env=env, creationflags=flags, stdin=subprocess.DEVNULL)
    try:
        bound_resident_memory(p, a.ws_mib)
        while p.poll() is None:
            free = free_mib()
            low = min(free, low)
            if free < reserve:
                raise MemoryError("Stopping before exhausting RAM")
            if thermal:
                t = int(thermal.read_text()) / 1000
                peak = max(t, peak or t)
                if not paused and t >= a.pause:
                    p.send_signal(signal.SIGSTOP)
                    paused = True
                    since = time.monotonic()
                    print(f"Cooling at {t:.1f} C", flush=True)
                if paused and t <= a.resume:
                    p.send_signal(signal.SIGCONT)
                    paused = False
                if paused and time.monotonic() - since > 180:
                    raise RuntimeError("Cooling timed out")
            time.sleep(0.45)
        if p.returncode:
            raise RuntimeError(f"Engine exit {p.returncode}")
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
        print(f"engine_seconds={time.monotonic()-start:.1f} min_available_mib={low} "
              f"peak_c={peak}", flush=True)


def encode(a, folder, target):
    frames = sorted(folder.glob("*.png"))
    if len(frames) != a.frames or any(not (folder / f"{i:03d}.png").is_file()
                                     for i in range(a.frames)):
        raise RuntimeError(f"Expected {a.frames} consecutive frames, found {len(frames)}")
    rate = MODELS[a.profile][3]
    subprocess.run([a.ffmpeg, "-nostdin", "-v", "error", "-xerror", "-framerate", str(rate),
                    "-start_number", "0", "-i", str(folder / "%03d.png"), "-an",
                    "-c:v", "libx264", "-threads", str(a.threads), "-preset", "slow",
                    "-crf", "14", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target)],
                   check=True)
    subprocess.run([a.ffmpeg, "-nostdin", "-v", "error", "-xerror", "-i", str(target),
                    "-f", "null", "-"], check=True)


def run(a):
    if a.pause <= a.resume or a.reserve < 1:
        raise ValueError("Check temperature and memory thresholds")
    if a.output.suffix.lower() != ".mp4" or a.output.exists():
        raise ValueError("Provide a new .mp4 destination")
    for path in inputs(a):
        if not path.is_file():
            raise FileNotFoundError(path.name)
        if a.verify:
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != CHECKSUMS[path.name]:
                    raise ValueError(f"Unexpected file: {path.name}")
    if not a.dry_run and not shutil.which(str(a.ffmpeg)):
        raise FileNotFoundError("FFmpeg")
    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), OMP_WAIT_POLICY="PASSIVE")
    if os.name != "nt":
        env["LD_LIBRARY_PATH"] = str(a.engine.resolve().parent)
    with tempfile.TemporaryDirectory(prefix="somar-wan-") as work:
        folder = Path(work)
        guarded(plan(a, folder / "%03d.png"), a, env)
        if not a.dry_run:
            temp = folder / "clip.mp4"
            encode(a, folder, temp)
            with temp.open("rb") as src, a.output.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            print(f"Saved {a.output.name} at {MODELS[a.profile][3]} fps", flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile", choices=MODELS)
    for flag in ("engine", "models", "output"):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument("--shared", type=Path)
    p.add_argument("--image", type=Path, help="Initial frame for 5b or anisora-v3 (required for AniSora)")
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--ws-mib", type=int, default=0, help="Windows worker resident memory limit")
    p.add_argument("--prompt", required=True)
    p.add_argument("--negative", default="flickering, frozen, low quality, blurry, watermark, text")
    for name, default in (("seed", 321), ("threads", 4), ("width", 256), ("height", 160),
                          ("frames", 9), ("steps", 14), ("high", None), ("reserve", 1200),
                          ("tile", 0), ("pause", 72), ("resume", 62)):
        p.add_argument("--" + name, type=int, default=default)
    for name, default in (("shift", 3.0), ("cfg", 5.0), ("ram", 0.0)):
        p.add_argument("--" + name, type=float, default=default)
    for name in ("require-thermal", "verify", "lightning", "dry-run"):
        p.add_argument("--" + name, action="store_true")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
