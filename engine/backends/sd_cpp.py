"""MIT-licensed stable-diffusion.cpp adapter (zero-Python GGUF / Vulkan / CUDA / CPU)."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import time
from typing import Callable

from engine.backends.base import EngineBackend, GenerationRequest, GenerationResult
from engine.backends.ffmpeg_local import build_contact_sheet
from engine.models import classify_component_role


def find_sd_cli() -> str | None:
    exe = shutil.which("sd-cli") or shutil.which("sd")
    if exe:
        return exe
    local = Path(__file__).resolve().parents[2] / "tools" / "sd-cpp" / "sd-cli.exe"
    return str(local) if local.is_file() else None


def _wan22_pair(model_path: str) -> tuple[str | None, str]:
    p = Path(model_path)
    name = p.name
    low_name = name.lower()
    if "low_noise" in low_name:
        idx = low_name.index("low_noise")
        cand = p.parent / (name[:idx] + "high_noise" + name[idx + 9:])
        if cand.is_file():
            return str(cand), str(p)
    elif "high_noise" in low_name:
        idx = low_name.index("high_noise")
        cand = p.parent / (name[:idx] + "low_noise" + name[idx + 10:])
        if cand.is_file():
            return str(p), str(cand)
    return None, model_path


class SdCppBackend(EngineBackend):
    """Wraps a local `sd-cli` / `sd` binary from leejet/stable-diffusion.cpp (MIT)."""

    name = "sd_cpp"
    kind = "vulkan"
    license = "MIT"
    required_vram_mib = 4096

    def probe(self) -> dict:
        exe = find_sd_cli()
        return {
            "name": self.name,
            "kind": self.kind,
            "license": self.license,
            "available": bool(exe),
            "reason": "sd-cli ready" if exe else "stable-diffusion.cpp (sd-cli) is not on this PC: put its files in tools/sd-cpp",
            "binary": exe,
        }

    def build_command(
        self,
        exe: str,
        req: GenerationRequest,
        output_path: Path,
        *,
        steps: int = 20,
        cfg_scale: float | None = None,
        low_vram: bool | None = None,
        vram_gb: float | None = None,
        ram_tier: str | None = None,
        lora_dir: str | None = None,
    ) -> list[str]:
        if not req.model_path:
            raise ValueError("sd_cpp backend requires a model_path (.gguf or .safetensors)")
        arch_low = (req.architecture or "").lower()
        high_path, main_path = _wan22_pair(req.model_path) if arch_low == "wan" else (None, req.model_path)
        preset = req.inference_preset or {}
        if high_path and "4step" in Path(main_path).name.lower() and cfg_scale is None:
            eff_cfg = 1.0
        else:
            eff_cfg = cfg_scale if cfg_scale is not None else float(preset.get("guidance_scale", 4.5))
        model_flag = "--diffusion-model" if main_path.lower().endswith(".gguf") else "-m"
        prompt_text = req.prompt
        if req.lora_paths and "<lora:" not in prompt_text:
            tags = " ".join(f"<lora:{Path(lp).stem}:0.8>" for lp in req.lora_paths if lp)
            if tags:
                prompt_text = f"{prompt_text} {tags}".strip()
        cmd = [exe]
        if req.task != "t2i":
            frames = max(9, int(round(float(req.duration_sec or 1.5) * float(req.fps or 16))) + 1)
            cmd.extend(["-M", "vid_gen", "--fps", str(int(req.fps or 16)), "--video-frames", str(frames)])
            if req.start_image:
                cmd.extend(["-i", req.start_image])
        if high_path:
            cmd.extend(["--high-noise-diffusion-model", high_path, "--high-noise-steps", str(max(1, int(steps) // 2))])
        cmd.extend([
            model_flag,
            main_path,
            "-p",
            prompt_text,
            "-W",
            str(req.width),
            "-H",
            str(req.height),
            "--steps",
            str(int(steps)),
            "--cfg-scale",
            f"{eff_cfg:.2f}",
            "--seed",
            str(req.seed),
            "-o",
            str(output_path),
        ])
        if preset.get("scheduler") == "flow_match_euler" or arch_low in ("flux", "ltx", "wan", "z-image", "minimax-h3", "moss-image"):
            cmd.extend(["--sampling-method", "euler", "--diffusion-fa"])
            flow_shift = preset.get("flow_shift")
            if flow_shift is not None:
                cmd.extend(["--flow-shift", f"{float(flow_shift):.2f}"])
        if arch_low == "moss-image":
            cmd.extend(["--scheduler", "discrete", "--rng", "cpu", "--sampler-rng", "cpu"])
            tok = Path(req.model_path).parent / "tokenizer.json"
            if tok.is_file():
                cmd.extend(["--tokenizer", str(tok)])
        if req.negative_prompt:
            cmd.extend(["-n", req.negative_prompt])
        if req.vae_path:
            cmd.extend(["--vae", req.vae_path])
        if req.vision_encoder_path:
            cmd.extend(["--clip-vision", req.vision_encoder_path])
        if req.text_encoders:
            emitted_flags: set[str] = set()
            for slot, enc_path in sorted(req.text_encoders.items()):
                if not enc_path:
                    continue
                eff_slot = slot
                if slot in ("primary", "secondary"):
                    _, detected = classify_component_role("text-encoder", Path(enc_path).stem)
                    eff_slot = detected or slot
                flag: str | None = None
                if eff_slot in ("t5xxl", "umt5"):
                    flag = "--t5xxl"
                elif eff_slot == "clip_l":
                    flag = "--clip_l"
                elif eff_slot == "clip_g":
                    flag = "--clip_g"
                elif eff_slot in ("qwen", "gemma", "llm"):
                    flag = "--llm"
                if flag and flag not in emitted_flags:
                    cmd.extend([flag, enc_path])
                    emitted_flags.add(flag)
        if low_vram is True:
            cmd.extend(["--offload-to-cpu", "--clip-on-cpu", "--vae-tiling"])
        elif low_vram is None and vram_gb is not None:
            if vram_gb <= 4.5 or ram_tier == "8gb":
                cmd.extend(["--offload-to-cpu", "--clip-on-cpu", "--vae-on-cpu", "--vae-tiling"])
            elif vram_gb <= 8.5:
                cmd.extend(["--offload-to-cpu", "--clip-on-cpu", "--vae-tiling"])
            elif vram_gb >= 12.0:
                cmd.extend(["--vae-tiling"])
            else:
                cmd.extend(["--offload-to-cpu", "--clip-on-cpu", "--vae-tiling"])
        elif low_vram is None:
            if high_path and "q4_k" in Path(main_path).name.lower():
                cmd.extend(["--clip-on-cpu", "--vae-tiling"])
            else:
                cmd.extend(["--offload-to-cpu", "--clip-on-cpu", "--vae-tiling"])
        if lora_dir:
            cmd.extend(["--lora-model-dir", lora_dir])
        elif req.lora_paths:
            cmd.extend(["--lora-model-dir", str(Path(req.lora_paths[0]).parent)])
        return cmd

    def generate(
        self,
        req: GenerationRequest,
        output_dir: Path,
        progress_cb: Callable[[float], None] | None = None,
    ) -> GenerationResult:
        exe = find_sd_cli()
        if not exe:
            raise RuntimeError("stable-diffusion.cpp (sd-cli) is not on this PC: put its files in tools/sd-cpp")
        output_dir.mkdir(parents=True, exist_ok=True)
        suffix = ".png" if req.task == "t2i" else ".mp4"
        out_path = output_dir / f"{req.job_id}{suffix}"
        cmd = self.build_command(exe, req, out_path, steps=req.steps)
        t0 = time.perf_counter()
        if progress_cb:
            progress_cb(0.1)
        try:
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=600)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("sd-cli render timed out after 600s") from exc
        if res.returncode != 0 or not out_path.is_file():
            raise RuntimeError(f"sd-cli failed: {res.stderr[-400:]}")
        sheet = None
        if suffix == ".mp4":
            sheet = build_contact_sheet(out_path, output_dir / f"{req.job_id}_sheet.png", req.duration_sec)
        if progress_cb:
            progress_cb(1.0)
        return GenerationResult(
            backend=self.name,
            media_path=out_path,
            contact_sheet_path=sheet,
            duration_sec=0.0 if req.task == "t2i" else req.duration_sec,
            render_ms=int((time.perf_counter() - t0) * 1000),
            provenance={"backend": self.name, "license": self.license, "seed": req.seed, "model_path": req.model_path},
        )
