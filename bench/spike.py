"""Dual-mode MythicFrame Speed & VRAM spike harness.

Usage:
  python -m bench.spike --mode igpu                    # Runs full timed render + contact sheet + safety gate
  python -m bench.spike --mode cuda --model <id>       # Single native CUDA benchmark vs ComfyUI baselines
  python -m bench.spike --mode cuda --model <id> --matrix  # A/B/C ablation (quality / balanced / fast)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from engine.backends.base import GenerationRequest
from engine.backends.registry import BackendRegistry
from engine.config import probe_hardware
from engine.safety import AdmissionPolicy, MemoryReading, VramCoordinator, evaluate_admission

COMFY_BASELINES_SEC = {
    "ltx_25_t2v_warm_s": (54.0, 57.0),
    "ltx_25_i2v_warm_s": (82.0, 82.0),
    "h3_config_a_s": (88.0, 100.0),
}
TARGET_MAX_COMMIT_GIB = 32.0
TARGET_MAX_VRAM_GIB = 15.2


def run_igpu_spike(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    hw = probe_hardware()
    registry = BackendRegistry()
    backend = registry.resolve("ffmpeg_local")
    coord = VramCoordinator(lock_file=out_dir / "gpu.lock")

    t0 = time.perf_counter()
    assert coord.acquire_gpu("spike_igpu", 0)
    try:
        decision = evaluate_admission(
            MemoryReading(vram_free_mib=None, commit_headroom_mib=16384),
            AdmissionPolicy(mode="enforce", min_vram_mib=12000, min_commit_headroom_mib=3072),
            requires_vram=False,
        )
        res = backend.generate(
            GenerationRequest(
                job_id="spike_igpu_clip",
                task="t2v",
                prompt="MythicFrame iGPU verification clip",
                width=640,
                height=360,
                duration_sec=2.0,
                fps=24,
                seed=101,
            ),
            out_dir,
        )
    finally:
        coord.release_gpu("spike_igpu")
    total_ms = int((time.perf_counter() - t0) * 1000)

    report = {
        "mode": "igpu",
        "gpu_class": hw["gpu_class"],
        "backend": res.backend,
        "admission": {"allowed": decision.allowed, "status": decision.status},
        "vram_released": not coord.status()["busy"],
        "render_ms": res.render_ms,
        "total_ms": total_ms,
        "media_path": str(res.media_path),
        "media_bytes": res.media_path.stat().st_size,
        "contact_sheet_path": str(res.contact_sheet_path) if res.contact_sheet_path else None,
        "contact_sheet_exists": bool(res.contact_sheet_path and res.contact_sheet_path.is_file()),
        "passed": res.media_path.is_file() and bool(res.contact_sheet_path and res.contact_sheet_path.is_file()),
    }
    (out_dir / "igpu_spike.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_cuda_spike(out_dir: Path, model_path: str | None = None, *, matrix: bool = False) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    hw = probe_hardware()
    registry = BackendRegistry()
    cuda_status = next(b for b in registry.list_status() if b["name"] == "torch_cuda")

    report: dict = {
        "mode": "cuda",
        "gpu_class": hw["gpu_class"],
        "torch_cuda_status": cuda_status,
        "comfy_baselines_sec": COMFY_BASELINES_SEC,
        "pass_gates": {
            "max_commit_gib": TARGET_MAX_COMMIT_GIB,
            "max_vram_gib": TARGET_MAX_VRAM_GIB,
            "target_speed": "<= ComfyUI baseline (aim 20-40% faster)",
        },
        "status": "ready_for_gpu_host" if not cuda_status["available"] else "ready_to_benchmark",
        "runs": [],
    }

    if cuda_status["available"] and model_path:
        backend = registry.resolve("torch_cuda")
        profiles = ("quality", "balanced", "fast") if matrix else ("balanced",)
        for idx, prof in enumerate(profiles):
            res = backend.generate(
                GenerationRequest(
                    job_id=f"spike_cuda_{prof}",
                    task="t2v",
                    prompt="Wide sunlit canyon at dawn, slow steady camera push-in",
                    width=832,
                    height=480,
                    duration_sec=5.0,
                    fps=24,
                    seed=42 + idx * 7,
                    model_path=model_path,
                ),
                out_dir,
                accel_profile=prof,
            )
            peak_vram = float(res.provenance.get("peak_vram_gib", 0.0))
            render_sec = round(res.render_ms / 1000.0, 2)
            report["runs"].append(
                {
                    "accel_profile": prof,
                    "render_sec": render_sec,
                    "peak_vram_gib": peak_vram,
                    "accelerators": res.provenance.get("accelerators", []),
                    "passed_vram_gate": peak_vram <= TARGET_MAX_VRAM_GIB,
                    "passed_speed_gate": render_sec <= COMFY_BASELINES_SEC["ltx_25_t2v_warm_s"][1],
                    "media_path": str(res.media_path),
                }
            )
        report["status"] = "benchmarked"
        md_lines = [
            "# MythicFrame CUDA Ablation Report",
            "",
            "| Profile | Render (s) | Peak VRAM (GiB) | Accelerators | VRAM Gate | Speed Gate |",
            "|---|---:|---:|---|---|---|",
        ]
        for r in report["runs"]:
            md_lines.append(
                f"| `{r['accel_profile']}` | {r['render_sec']} | {r['peak_vram_gib']} | "
                f"{', '.join(r['accelerators']) or 'none'} | {'PASS' if r['passed_vram_gate'] else 'FAIL'} | "
                f"{'PASS' if r['passed_speed_gate'] else 'FAIL'} |"
            )
        (out_dir / "cuda_spike.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    (out_dir / "cuda_spike.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="MythicFrame dual-mode speed & VRAM spike")
    parser.add_argument("--mode", choices=["igpu", "cuda"], default="igpu")
    parser.add_argument("--model", type=str, default=None, help="Local model path or repo id for --mode cuda")
    parser.add_argument("--matrix", action="store_true", help="Run quality/balanced/fast ablation matrix")
    parser.add_argument("--out-dir", type=str, default=".mythicframe/bench")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    report = (
        run_igpu_spike(out_dir)
        if args.mode == "igpu"
        else run_cuda_spike(out_dir, model_path=args.model, matrix=args.matrix)
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
