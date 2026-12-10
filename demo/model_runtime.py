"""Startup GPU pre-loading, warm-up, and live inference runtime for FoveaProof."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

import streamlit as st
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
PIPELINE_REPO_ROOT = Path(
    os.environ.get(
        "FOVEAPROOF_PIPELINE_REPO",
        str(REPO_ROOT),
    )
)


def _ensure_pipeline_on_path() -> None:
    repo_str = str(PIPELINE_REPO_ROOT)
    if PIPELINE_REPO_ROOT.exists() and repo_str not in sys.path:
        sys.path.insert(0, repo_str)


@st.cache_resource(show_spinner="Đang pre-load & warm-up Vintern-1B-v3_5 vào GPU...")
def get_preloaded_runtime(
    model_name: str = "5CD-AI/Vintern-1B-v3_5",
    dtype: str = "bf16",
) -> dict[str, Any]:
    """Pre-load the frozen Vintern VLM onto GPU once per server process and run warm-up."""
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    _ensure_pipeline_on_path()

    try:
        import torch
    except Exception as exc:
        return {"ready": False, "device": "cpu", "error": f"Không nạp được PyTorch: {exc}"}

    if not torch.cuda.is_available():
        return {
            "ready": False,
            "device": "cpu",
            "device_name": "CPU-only",
            "error": "Chưa phát hiện GPU CUDA trong tiến trình Python hiện tại.",
        }

    try:
        from experiments.rel_fovea.adapters import build_adapter
        from experiments.rel_fovea.config import RelFoveaConfig
        from experiments.rel_fovea.localization import GENERIC_PROMPT
        from experiments.rel_fovea.pipeline import RelFoveaPipeline

        t0 = time.perf_counter()
        adapter = build_adapter(model_name=model_name, dtype=dtype, device="cuda")
        cfg = RelFoveaConfig(model_name=model_name, dtype=dtype)
        pipeline = RelFoveaPipeline(adapter=adapter, config=cfg)
        t_load = time.perf_counter() - t0

        # Warm up both vision+LLM prefix scoring and attention-hook path before first user click
        t1 = time.perf_counter()
        dummy = Image.new("RGB", (224, 224), color=(128, 128, 128))
        with torch.inference_mode():
            _ = adapter.score_candidates_single_view(dummy, "warm-up", ["ok"])
            _ = adapter.extract_rel_attention(dummy, "warm-up?", GENERIC_PROMPT)
        adapter.clear_cache()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        t_warm = time.perf_counter() - t1

        cap = adapter.capability_report()
        vram_gb = float(torch.cuda.memory_allocated() / (1024 ** 3))
        device_name = torch.cuda.get_device_name(0)
        return {
            "ready": True,
            "device": "cuda",
            "device_name": device_name,
            "model_name": model_name,
            "dtype": dtype,
            "attn_impl": cap.get("attn_implementation", "sdpa"),
            "vram_gb": vram_gb,
            "load_s": t_load,
            "warmup_s": t_warm,
            "adapter": adapter,
            "pipeline": pipeline,
            "error": None,
        }
    except Exception as exc:
        return {
            "ready": False,
            "device": "cuda",
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unknown",
            "error": f"Lỗi khi nạp model lên GPU: {exc}",
        }


def run_live_foveaproof(
    runtime: dict[str, Any],
    image: Image.Image,
    question: str,
) -> dict[str, Any]:
    """Execute live end-to-end FoveaProof inference on the pre-loaded GPU model."""
    import torch

    if not runtime or not runtime.get("ready"):
        raise RuntimeError(runtime.get("error") or "GPU runtime chưa sẵn sàng.")

    pipeline = runtime["pipeline"]
    adapter = runtime["adapter"]
    adapter.clear_cache()
    with torch.inference_mode():
        res = pipeline.run(image.convert("RGB"), question.strip())
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "sample_key": "live_gpu_inference",
        "image_name": "uploaded_image",
        "question": question.strip(),
        "pred_answer": res.pred_text,
        "pred_bbox": res.stage1_bbox,
        "secondary_bbox": res.secondary_bbox,
        "best_view_name": res.best_view_name,
        "gate_active": bool(res.gate_active),
        "delta_cf_h0": float(res.delta_cf_h0),
        "candidates": list(res.candidates),
        "candidate_scores": list(res.candidate_scores),
        "timing": dict(res.timing),
        "diagnostics": dict(res.diagnostics),
    }
