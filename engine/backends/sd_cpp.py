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


class SdCppBackend(EngineBackend):
    """Wraps a local `sd-cli` / `sd` binary from leejet/stable-diffusion.cpp (MIT)."""

    name = "sd_cpp"
    kind = "vulkan"
    license = "MIT"
    required_vram_mib = 4096

    def probe(self) -> dict:
        exe = shutil.which("sd-cli") or shutil.which("sd")
        return {
            "name": self.name,
            "kind": self.kind,
            "license": self.license,
            "available": bool(exe),
            "reason": "sd-cli ready" if exe else "stable-diffusion.cpp binary (sd-cli) not installed on PATH",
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
        preset = req.inference_preset or {}
        eff_cfg = cfg_scale if cfg_scale is not None else float(preset.get("guidance_scale", 4.5))
        model_flag = "--diffusion-model" if req.model_path.lower().endswith(".gguf") else "-m"
        cmd = [
            exe,
            model_flag,
            req.model_path,
            "-p",
            req.prompt,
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
        ]
        arch_low = (req.architecture or "").lower()
        if preset.get("scheduler") == "flow_match_euler" or arch_low in ("flux", "ltx", "wan", "z-image", "minimax-h3"):
            cmd.extend(["--sampling-method", "euler", "--diffusion-fa"])
            flow_shift = preset.get("flow_shift")
            if flow_shift is not None:
                cmd.extend(["--flow-shift", f"{float(flow_shift):.2f}"])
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
        exe = shutil.which("sd-cli") or shutil.which("sd")
        if not exe:
            raise RuntimeError("stable-diffusion.cpp (sd-cli) is not installed on PATH")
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
