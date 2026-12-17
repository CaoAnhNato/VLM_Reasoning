#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Benchmark Runner for R-FOVEA (`experiments/rel_fovea/run_benchmark.py`).

Implements:
- Pure forward-only `torch.inference_mode()` execution with CUDA/cuDNN guard
  (zero `output_attentions`, zero `"eager"`, zero gradient tracking, zero `re.sub`
  or stopword lists).
- Strict Zero GT Leakage: `_run_pipeline_inference(pipeline, image, question)` receives
  ONLY `(pipeline, image, question)`; GT fields are read ONLY after inference to compute
  Stage-1 & Stage-2 metrics via unmodified `scripts/benchmark/metrics.py`.
- Full CLI parity: `--tune60`, `--holdout140`, `--dev200`, `--full`, `--limit`,
  `--model-name`, `--dtype`, `--hf-token`, `--device`, `--focus-mode`,
  `--max-new-tokens`, `--tau-sal`, `--p-ctx`, `--lambda-cf`, `--tau-len`,
  `--dataset`, `--data-dir`, `--output-dir`, `--ram-stage-dir`, `--multi-proc`,
  `--num-workers`, `--worker-id`, `--checkpoint`, `--resume`, `--overwrite`,
  `--mock`, `--aggregate`.
- Sharded capability telemetry (`meta_shard_{worker_id}.json`) with zero adapter
  re-loading during `aggregate_shards`.
- Unseen-340-image slice metrics logged on `--full` runs (`unseen_340_images`).
- Output artifacts: `predictions.jsonl`, `summary_metrics.json`, `config_used.json`,
  `sha256sum.txt`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime
import gc
import glob
import hashlib
import importlib
import inspect
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from PIL import Image, ImageDraw
import torch

from experiments.rel_fovea.adapters import (
    _configure_cuda_and_cudnn_guard,
    build_adapter,
)
from experiments.rel_fovea.config import (
    TUNABLE_PARAM_NAMES,
    VALID_DTYPES,
    VALID_FOCUS_MODES,
    RelFoveaConfig,
    resolve_model_arch,
    resolve_torch_dtype,
)
from scripts.benchmark.metrics import (
    MetricsAggregator,
    compute_stage1_metrics,
    compute_stage2_metrics,
)

DEFAULT_DATASET_PATH = os.path.join(
    "results", "swintextspotter_auto_annot", "answer_bboxes_400_verified.json"
)
_LOCAL_SPLITS_MANIFEST = os.path.join("experiments", "rel_fovea", "splits_manifest.json")
DEFAULT_SPLITS_MANIFEST_PATH = (
    _LOCAL_SPLITS_MANIFEST
    if os.path.isfile(os.path.join(THIS_DIR, "splits_manifest.json"))
    else os.path.join("experiments", "pcv_mbr", "splits_manifest.json")
)
_LOCAL_DEV200_MANIFEST = os.path.join("experiments", "rel_fovea", "dev_200_manifest.json")
DEFAULT_DEV200_MANIFEST_PATH = (
    _LOCAL_DEV200_MANIFEST
    if os.path.isfile(os.path.join(THIS_DIR, "dev_200_manifest.json"))
    else os.path.join("experiments", "deep_foveation_r2r", "dev_200_manifest.json")
)
DEFAULT_DATA_DIR = os.path.join("data", "vitextvqa")
DEFAULT_OUTPUT_DIR = os.path.join("results", "rel_fovea")
DEFAULT_MODEL_NAME = "5CD-AI/Vintern-1B-v3_5"


# ==============================================================================
# ENVIRONMENT, HF AUTH & TELEMETRY HELPERS
# ==============================================================================


def _authenticate_hf(hf_token: Optional[str]) -> Optional[str]:
    token = (
        hf_token
        or os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or None
    )
    if token:
        os.environ["HF_TOKEN"] = token
        try:
            from huggingface_hub import login

            login(token=token, add_to_git_credential=False)
        except Exception:
            pass
    return token


def _collect_env_probe() -> Dict[str, Any]:
    """Collect JSON-serializable PyTorch / transformers / CUDA runtime versions."""
    transformers_version = None
    try:
        import transformers

        transformers_version = str(getattr(transformers, "__version__", None))
    except Exception:
        transformers_version = None

    cuda_avail = bool(torch.cuda.is_available())
    device_name = None
    if cuda_avail:
        try:
            device_name = str(torch.cuda.get_device_name(0))
        except Exception:
            device_name = None

    return {
        "python_version": platform.python_version(),
        "torch_version": str(getattr(torch, "__version__", "")),
        "transformers_version": transformers_version,
        "cuda_available": cuda_avail,
        "cuda_version": getattr(torch.version, "cuda", None),
        "cudnn_enabled": bool(torch.backends.cudnn.enabled) if hasattr(torch.backends, "cudnn") else None,
        "device_name": device_name,
    }


# ==============================================================================
# PATH & DATASET / MANIFEST LOADING
# ==============================================================================


def _resolve_repo_path(path_str: str) -> str:
    if os.path.isabs(path_str):
        return path_str
    return os.path.join(PROJECT_ROOT, path_str)


def _discover_candidate_image_dirs(
    data_dir: str,
    ram_stage_dir: Optional[str] = None,
) -> List[str]:
    resolved_data_dir = _resolve_repo_path(data_dir)
    dirs: List[str] = []
    if ram_stage_dir and os.path.isdir(ram_stage_dir):
        dirs.append(ram_stage_dir)

    xany_root = os.path.join(PROJECT_ROOT, "data", "xanylabeling_workspace")
    if os.path.isdir(xany_root):
        for entry in sorted(os.listdir(xany_root)):
            sub = os.path.join(xany_root, entry)
            if os.path.isdir(sub):
                dirs.append(sub)

    dirs.extend([
        os.path.join(PROJECT_ROOT, "data", "vitextvqa", "st_images"),
        os.path.join(PROJECT_ROOT, "data", "vitextvqa"),
        os.path.join(resolved_data_dir, "st_images"),
        resolved_data_dir,
        os.path.join(data_dir, "st_images"),
        data_dir,
    ])
    seen: Set[str] = set()
    out: List[str] = []
    for d in dirs:
        norm_d = os.path.normpath(d)
        if norm_d not in seen:
            seen.add(norm_d)
            out.append(d)
    return out


def _find_image_on_disk(image_name: str, candidate_dirs: Sequence[str]) -> Optional[str]:
    for d in candidate_dirs:
        if not d or not os.path.isdir(d):
            continue
        p = os.path.join(d, image_name)
        if os.path.isfile(p) and os.path.getsize(p) > 0:
            return p
    return None


def _ensure_local_images_from_hf(
    missing_names: Set[str],
    cache_dir: str,
    hf_token: Optional[str] = None,
) -> Dict[str, str]:
    """Download missing ViTextVQA images from HuggingFace ZIP (never called in `--mock`)."""
    os.makedirs(cache_dir, exist_ok=True)
    resolved: Dict[str, str] = {}
    if not missing_names:
        return resolved

    try:
        from huggingface_hub import HfFileSystem

        fs = HfFileSystem(token=hf_token or os.environ.get("HF_TOKEN"))
        zip_uri = "datasets/nhonhoccode/ViTextVQA/images.zip"
        print(f"[DATA] Fetching {len(missing_names)} missing images from {zip_uri}...")
        with fs.open(zip_uri, "rb") as zf_stream:
            with zipfile.ZipFile(zf_stream) as zf:
                name_lookup = {
                    os.path.basename(n): n for n in zf.namelist() if not n.endswith("/")
                }
                for target in sorted(missing_names):
                    if target in name_lookup:
                        dst = os.path.join(cache_dir, target)
                        with open(dst, "wb") as out_f:
                            out_f.write(zf.read(name_lookup[target]))
                        resolved[target] = dst
    except Exception as e:
        print(f"[DATA WARN] Remote image fetch encountered exception: {e}")

    return resolved


def _stage_images_to_ram_dir(
    resolved_map: Dict[str, str],
    ram_stage_dir: Optional[str],
    num_threads: int = 5,
) -> Dict[str, str]:
    """Copy local images into `/dev/shm` RAM disk when `ram_stage_dir` is enabled."""
    if not ram_stage_dir:
        return resolved_map
    os.makedirs(ram_stage_dir, exist_ok=True)
    to_copy: List[Tuple[str, str, str]] = []
    out_map = dict(resolved_map)

    for iname, src_p in resolved_map.items():
        if not src_p or not os.path.isfile(src_p):
            continue
        dst_p = os.path.join(ram_stage_dir, iname)
        if os.path.isfile(dst_p) and os.path.getsize(dst_p) > 0:
            out_map[iname] = dst_p
        else:
            to_copy.append((iname, src_p, dst_p))

    if to_copy:
        def _copy_one(item: Tuple[str, str, str]) -> Tuple[str, str]:
            iname, s_p, d_p = item
            shutil.copy2(s_p, d_p)
            return iname, d_p

        with ThreadPoolExecutor(max_workers=max(1, num_threads)) as ex:
            futs = [ex.submit(_copy_one, item) for item in to_copy]
            for fut in as_completed(futs):
                iname, d_p = fut.result()
                out_map[iname] = d_p

    return out_map


def load_benchmark_dataset(
    dataset_path: str,
    data_dir: str = DEFAULT_DATA_DIR,
    ram_stage_dir: Optional[str] = None,
    hf_token: Optional[str] = None,
    mock: bool = False,
) -> List[Dict[str, Any]]:
    """Load ViTextVQA verified dataset JSON with multi-directory image discovery."""
    resolved_ds = _resolve_repo_path(dataset_path)
    if not os.path.isfile(resolved_ds):
        raise FileNotFoundError(f"Dataset file not found: {resolved_ds}")

    with open(resolved_ds, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    candidate_dirs = _discover_candidate_image_dirs(data_dir, ram_stage_dir=ram_stage_dir)
    samples: List[Dict[str, Any]] = []

    if isinstance(raw_data, dict) and "images" in raw_data:
        images_list = raw_data["images"]
        resolved_map: Dict[str, str] = {}
        missing_names: Set[str] = set()
        for img in images_list:
            iname = str(img["image_name"])
            p = _find_image_on_disk(iname, candidate_dirs)
            if p:
                resolved_map[iname] = p
            else:
                missing_names.add(iname)

        if missing_names and not mock:
            fallback_cache = os.path.join(_resolve_repo_path(data_dir), "st_images")
            resolved_map.update(
                _ensure_local_images_from_hf(missing_names, fallback_cache, hf_token=hf_token)
            )

        if ram_stage_dir and not mock:
            resolved_map = _stage_images_to_ram_dir(resolved_map, ram_stage_dir)

        for img in images_list:
            iname = str(img["image_name"])
            img_path = resolved_map.get(iname) or _find_image_on_disk(iname, candidate_dirs)
            w = int(img.get("width", 0) or 0)
            h = int(img.get("height", 0) or 0)
            for q in img.get("quests", []):
                qid = int(q["question_id"])
                gts = list(q.get("gt_answers", []))
                ver_gts = list(q.get("verified_all_answers") or gts)
                samples.append({
                    "sample_key": f"{qid}_{iname}",
                    "question_id": qid,
                    "image_name": iname,
                    "image_path": img_path,
                    "image_size": [w, h],
                    "question": str(q["question"]),
                    "gt_answers": gts,
                    "verified_all_answers": ver_gts,
                    "gt_bbox": list(q.get("answer_region_bbox", [0, 0, 0, 0])),
                    "sub_bboxes": list(q.get("sub_bboxes", [])),
                })
    elif isinstance(raw_data, list):
        for idx, item in enumerate(raw_data):
            iname = os.path.basename(
                str(item.get("image_name") or item.get("image_path") or f"{idx}.jpg")
            )
            img_path = _find_image_on_disk(iname, candidate_dirs)
            qid = int(item.get("question_id") or item.get("id") or idx)
            gts = (
                item.get("gt_answers")
                or item.get("ground_truths")
                or item.get("answers")
                or [item.get("answer", "")]
            )
            if isinstance(gts, str):
                gts = [gts]
            samples.append({
                "sample_key": f"{qid}_{iname}",
                "question_id": qid,
                "image_name": iname,
                "image_path": img_path,
                "image_size": list(item.get("image_size", [0, 0])),
                "question": str(item.get("question", "")),
                "gt_answers": list(gts),
                "verified_all_answers": list(item.get("verified_all_answers") or gts),
                "gt_bbox": list(item.get("answer_region_bbox", item.get("gt_bbox", [0, 0, 0, 0]))),
                "sub_bboxes": list(item.get("sub_bboxes", [])),
            })
    else:
        raise ValueError(f"Unsupported dataset JSON schema in {resolved_ds}")

    for idx, s in enumerate(samples):
        s["index"] = idx
    return samples


def _load_tune60_image_set(splits_manifest_path: str = DEFAULT_SPLITS_MANIFEST_PATH) -> Set[str]:
    resolved = _resolve_repo_path(splits_manifest_path)
    if not os.path.isfile(resolved):
        return set()
    with open(resolved, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "tune_60_images" in data:
        return {str(x) for x in data["tune_60_images"]}
    if isinstance(data, dict) and "tune_60" in data:
        return {str(e["image_name"]) for e in data["tune_60"] if "image_name" in e}
    return set()


def filter_samples_by_split(
    samples: List[Dict[str, Any]],
    split_name: str,
) -> List[Dict[str, Any]]:
    """Filter samples strictly by `question_id` from split manifest (zero GT leakage)."""
    if split_name == "full":
        return samples

    if split_name in ("tune_60", "holdout_140"):
        manifest_path = _resolve_repo_path(DEFAULT_SPLITS_MANIFEST_PATH)
        if not os.path.isfile(manifest_path):
            raise FileNotFoundError(f"Splits manifest not found: {manifest_path}")
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest_data = json.load(f)
        entries = manifest_data.get(split_name, [])
    elif split_name == "dev_200":
        manifest_path = _resolve_repo_path(DEFAULT_DEV200_MANIFEST_PATH)
        if not os.path.isfile(manifest_path):
            raise FileNotFoundError(f"dev_200 manifest not found: {manifest_path}")
        with open(manifest_path, "r", encoding="utf-8") as f:
            entries = json.load(f)
    else:
        raise ValueError(f"Unsupported split_name: {split_name!r}")

    target_qids = {int(entry["question_id"]) for entry in entries}
    filtered = [s for s in samples if int(s["question_id"]) in target_qids]
    for new_idx, s in enumerate(filtered):
        s["index"] = new_idx
    return filtered


def _preflight_images(samples: Sequence[Dict[str, Any]]) -> None:
    missing: List[str] = []
    seen: Set[str] = set()
    for s in samples:
        name = s["image_name"]
        if name in seen:
            continue
        seen.add(name)
        p = s.get("image_path")
        if not p or not os.path.isfile(p):
            missing.append(name)
    if missing:
        raise FileNotFoundError(
            f"Preflight failed: {len(missing)}/{len(seen)} images missing on disk: {missing[:5]}"
        )


def _cap_mock_image_size(raw_w: int, raw_h: int) -> Tuple[int, int]:
    w0 = int(raw_w) if int(raw_w) > 0 else 256
    h0 = int(raw_h) if int(raw_h) > 0 else 256
    long_side = max(w0, h0)
    if long_side > 256:
        scale = 256.0 / float(long_side)
        return max(64, int(round(w0 * scale))), max(64, int(round(h0 * scale)))
    return max(64, w0), max(64, h0)


def _synthesize_mock_image(image_name: str, image_size: Sequence[int]) -> Image.Image:
    raw_w = int(image_size[0]) if len(image_size) >= 2 and int(image_size[0]) > 0 else 256
    raw_h = int(image_size[1]) if len(image_size) >= 2 and int(image_size[1]) > 0 else 256
    w, h = _cap_mock_image_size(raw_w, raw_h)
    digest = hashlib.md5(image_name.encode("utf-8")).digest()
    bg = (64 + (digest[0] % 128), 64 + (digest[1] % 128), 64 + (digest[2] % 128))
    img = Image.new("RGB", (w, h), color=bg)
    # Deterministic synthetic foreground patch derived strictly from image_name hash
    draw = ImageDraw.Draw(img)
    rw = max(16, w // 6)
    rh = max(16, h // 8)
    rx = int((digest[3] / 255.0) * max(1, w - rw - 16)) + 8
    ry = int((digest[4] / 255.0) * max(1, h - rh - 16)) + 8
    fg = (255 - bg[0], 255 - bg[1], 255 - bg[2])
    draw.rectangle([rx, ry, rx + rw, ry + rh], fill=fg)
    return img


# ==============================================================================
# PIPELINE BUILDER & INFERENCE BOUNDARY (ZERO GT LEAKAGE)
# ==============================================================================


def _build_pipeline(adapter: Any, cfg: RelFoveaConfig) -> Any:
    pipeline_mod = importlib.import_module("experiments.rel_fovea.pipeline")
    pipeline_cls = getattr(pipeline_mod, "RelFoveaPipeline")
    sig = inspect.signature(pipeline_cls.__init__)
    params = sig.parameters
    kwargs: Dict[str, Any] = {}
    if "adapter" in params:
        kwargs["adapter"] = adapter
    if "config" in params:
        kwargs["config"] = cfg
    elif "cfg" in params:
        kwargs["cfg"] = cfg
    if kwargs:
        return pipeline_cls(**kwargs)
    return pipeline_cls(adapter, cfg)


def _run_pipeline_inference(
    pipeline: Any,
    image: Image.Image,
    question: str,
) -> Any:
    """
    Isolated forward-only inference boundary: accepts ONLY `(pipeline, image, question)`.
    Never accesses ground-truth answers or bounding boxes.
    """
    with torch.inference_mode():
        return pipeline.run(image, question)


# ==============================================================================
# ARTIFACT & METRICS WRITERS
# ==============================================================================


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_sha256_manifest(output_dir: str, filenames: Sequence[str]) -> str:
    lines: List[str] = []
    for fname in filenames:
        fpath = os.path.join(output_dir, fname)
        if os.path.isfile(fpath):
            lines.append(f"{_sha256_file(fpath)}  {fname}")
    sha_path = os.path.join(output_dir, "sha256sum.txt")
    with open(sha_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))
    return sha_path


def _atomic_write_json(path: str, payload: Any) -> None:
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def _load_existing_records(jsonl_path: str, ckpt_path: str) -> Tuple[List[Dict[str, Any]], Set[str]]:
    records: List[Dict[str, Any]] = []
    seen: Set[str] = set()

    if os.path.isfile(jsonl_path):
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                key = str(rec.get("sample_key") or f"{rec.get('question_id')}_{rec.get('image_name')}")
                if key not in seen:
                    seen.add(key)
                    records.append(rec)
    elif os.path.isfile(ckpt_path):
        try:
            with open(ckpt_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for rec in data.get("records", []):
                key = str(rec.get("sample_key") or f"{rec.get('question_id')}_{rec.get('image_name')}")
                if key not in seen:
                    seen.add(key)
                    records.append(rec)
        except Exception:
            pass

    return records, seen


def _compute_composite_pct(summary_dict: Dict[str, Any]) -> float:
    s2 = summary_dict.get("stage2", {})
    f1_pct = float(s2.get("f1_verified_pct", 0.0))
    sub_pct = float(s2.get("substring_match_verified_pct", 0.0))
    return round(0.5 * (f1_pct + sub_pct), 2)


def _compute_unseen_340_summary(
    records_sorted: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    tune60_imgs = _load_tune60_image_set(DEFAULT_SPLITS_MANIFEST_PATH)
    unseen_recs = [r for r in records_sorted if str(r.get("image_name", "")) not in tune60_imgs]
    agg = MetricsAggregator()
    gate_cnt = 0
    sec_cnt = 0
    for rec in unseen_recs:
        agg.update(
            stage1_metrics=rec.get("stage1_metrics"),
            stage2_metrics=rec.get("stage2_metrics"),
            latency_s=rec.get("latency_s"),
        )
        if rec.get("gate_active"):
            gate_cnt += 1
        if rec.get("secondary_bbox") is not None:
            sec_cnt += 1
    out = agg.summary()
    n_unseen = max(1, len(unseen_recs))
    out["composite_pct"] = _compute_composite_pct(out)
    out["unique_images_count"] = len({str(r.get("image_name", "")) for r in unseen_recs})
    out["gate_active_count"] = int(gate_cnt)
    out["gate_active_rate_pct"] = round((float(gate_cnt) / n_unseen) * 100.0, 2)
    out["secondary_region_count"] = int(sec_cnt)
    out["secondary_region_rate_pct"] = round((float(sec_cnt) / n_unseen) * 100.0, 2)
    return out


def _write_master_outputs(
    output_dir: str,
    records: List[Dict[str, Any]],
    cfg: RelFoveaConfig,
    run_meta: Dict[str, Any],
    capability_telemetry: Dict[str, Any],
    env_probe: Dict[str, Any],
) -> Dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)
    records_sorted = sorted(
        records,
        key=lambda r: (int(r.get("index", 0)), int(r.get("question_id", 0))),
    )

    agg = MetricsAggregator()
    gate_active_cnt = 0
    secondary_region_cnt = 0
    for rec in records_sorted:
        s2 = compute_stage2_metrics(
            pred_answer=rec["pred_answer"],
            gt_answers=rec["gt_answers"],
            verified_answers=rec["verified_all_answers"],
            question=rec["question"],
        )
        rec["stage2_metrics"] = s2
        agg.update(
            stage1_metrics=rec.get("stage1_metrics"),
            stage2_metrics=s2,
            latency_s=rec.get("latency_s"),
        )
        if rec.get("gate_active"):
            gate_active_cnt += 1
        if rec.get("secondary_bbox") is not None:
            secondary_region_cnt += 1

    pred_path = os.path.join(output_dir, "predictions.jsonl")
    tmp_pred = pred_path + ".tmp"
    with open(tmp_pred, "w", encoding="utf-8") as f:
        for rec in records_sorted:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp_pred, pred_path)

    summary = agg.summary()
    n_eval = max(1, summary["total_evaluated_samples"])
    summary["composite_pct"] = _compute_composite_pct(summary)
    summary["gate_active_count"] = int(gate_active_cnt)
    summary["gate_active_rate_pct"] = round((float(gate_active_cnt) / n_eval) * 100.0, 2)
    summary["secondary_region_count"] = int(secondary_region_cnt)
    summary["secondary_region_rate_pct"] = round((float(secondary_region_cnt) / n_eval) * 100.0, 2)
    summary["peak_vram_allocated_gb"] = float(run_meta.get("peak_vram_allocated_gb", 0.0))
    summary["peak_vram_reserved_gb"] = float(run_meta.get("peak_vram_reserved_gb", 0.0))
    summary["capability_telemetry"] = dict(capability_telemetry)
    summary["env_probe"] = dict(env_probe)

    if run_meta.get("split") == "full":
        summary["unseen_340_images"] = _compute_unseen_340_summary(records_sorted)

    timestamp_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    summary["run_metadata"] = {
        **run_meta,
        "total_evaluated_samples": summary["total_evaluated_samples"],
        "timestamp_utc": timestamp_utc,
    }
    _atomic_write_json(os.path.join(output_dir, "summary_metrics.json"), summary)

    config_payload = {
        "config": cfg.to_dict(),
        "tunable_params": {k: getattr(cfg, k) for k in TUNABLE_PARAM_NAMES},
        "capability_telemetry": dict(capability_telemetry),
        "env_probe": dict(env_probe),
        **run_meta,
        "total_evaluated_samples": summary["total_evaluated_samples"],
        "timestamp_utc": timestamp_utc,
    }
    _atomic_write_json(os.path.join(output_dir, "config_used.json"), config_payload)

    _write_sha256_manifest(
        output_dir,
        ["predictions.jsonl", "summary_metrics.json", "config_used.json"],
    )
    return summary


# ==============================================================================
# WORKER & COORDINATOR EXECUTION
# ==============================================================================


def _shard_samples_by_image(
    samples: List[Dict[str, Any]],
    num_workers: int,
    worker_id: int,
) -> List[Dict[str, Any]]:
    if num_workers <= 1:
        return samples
    if not (0 <= worker_id < num_workers):
        raise ValueError(f"Invalid worker_id {worker_id} for num_workers={num_workers}")
    img_to_idx: Dict[str, int] = {}
    for s in samples:
        name = s["image_name"]
        if name not in img_to_idx:
            img_to_idx[name] = len(img_to_idx)
    return [s for s in samples if img_to_idx[s["image_name"]] % num_workers == worker_id]


def _group_by_image(samples: List[Dict[str, Any]]) -> List[Tuple[str, List[Dict[str, Any]]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for s in samples:
        key = s.get("image_path") or s["image_name"]
        grouped.setdefault(str(key), []).append(s)
    return list(grouped.items())


def _build_run_metadata(
    args: argparse.Namespace,
    cfg: RelFoveaConfig,
    device: str,
    torch_dtype: torch.dtype,
    total_time_s: float,
    peak_vram_alloc_gb: float = 0.0,
    peak_vram_res_gb: float = 0.0,
) -> Dict[str, Any]:
    return {
        "model_name": cfg.model_name,
        "arch": resolve_model_arch(cfg.model_name),
        "focus_mode": cfg.focus_mode,
        "max_new_tokens": int(cfg.max_new_tokens),
        "split": cfg.split,
        "limit": int(args.limit),
        "dataset": args.dataset,
        "data_dir": args.data_dir,
        "output_dir": args.output_dir,
        "device": device,
        "dtype": str(torch_dtype).replace("torch.", ""),
        "mock": bool(args.mock),
        "multi_proc": int(args.multi_proc),
        "num_workers": int(args.num_workers),
        "total_time_s": round(float(total_time_s), 3),
        "peak_vram_allocated_gb": round(float(peak_vram_alloc_gb), 3),
        "peak_vram_reserved_gb": round(float(peak_vram_res_gb), 3),
    }


def _read_existing_telemetry(
    meta_path: Optional[str],
    output_dir: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    candidates = [meta_path, os.path.join(output_dir, "config_used.json"), os.path.join(output_dir, "summary_metrics.json")]
    for p in candidates:
        if p and os.path.isfile(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)
                tel = data.get("capability_telemetry")
                env = data.get("env_probe")
                if isinstance(tel, dict) and tel:
                    return tel, env if isinstance(env, dict) else {}
            except Exception:
                pass
    return {}, {}


def run_worker(args: argparse.Namespace, cfg: RelFoveaConfig) -> Dict[str, Any]:
    t_run0 = time.perf_counter()
    output_dir = _resolve_repo_path(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    device = "cpu" if args.mock else (args.device if torch.cuda.is_available() else "cpu")
    torch_dtype = torch.float32 if args.mock else resolve_torch_dtype(cfg.dtype, device=device)

    if not args.mock:
        _configure_cuda_and_cudnn_guard()

    hf_token = None if args.mock else _authenticate_hf(args.hf_token)
    env_probe = _collect_env_probe()

    is_sharded = int(args.num_workers) > 1
    if is_sharded:
        jsonl_path = os.path.join(output_dir, f"predictions_shard_{args.worker_id}.jsonl")
        ckpt_path = args.checkpoint or os.path.join(output_dir, f"checkpoint_shard_{args.worker_id}.json")
        meta_path = os.path.join(output_dir, f"meta_shard_{args.worker_id}.json")
    else:
        jsonl_path = os.path.join(output_dir, "predictions.jsonl")
        ckpt_path = args.checkpoint or os.path.join(output_dir, "checkpoint.json")
        meta_path = None

    if args.overwrite:
        to_remove = [
            jsonl_path,
            ckpt_path,
            os.path.join(output_dir, "summary_metrics.json"),
            os.path.join(output_dir, "config_used.json"),
            os.path.join(output_dir, "sha256sum.txt"),
        ]
        if meta_path:
            to_remove.append(meta_path)
        for p in to_remove:
            if os.path.isfile(p):
                os.remove(p)

    # 1. Load dataset & filter by split
    samples = load_benchmark_dataset(
        args.dataset,
        data_dir=args.data_dir,
        ram_stage_dir=None if args.mock else args.ram_stage_dir,
        hf_token=hf_token,
        mock=args.mock,
    )
    samples = filter_samples_by_split(samples, cfg.split)
    if args.limit and int(args.limit) > 0:
        samples = samples[: int(args.limit)]
    if is_sharded:
        samples = _shard_samples_by_image(samples, int(args.num_workers), int(args.worker_id))

    # 2. Resume support
    records: List[Dict[str, Any]] = []
    completed_keys: Set[str] = set()
    if args.resume and not args.overwrite:
        records, completed_keys = _load_existing_records(jsonl_path, ckpt_path)

    agg = MetricsAggregator()
    for rec in records:
        s2 = compute_stage2_metrics(
            pred_answer=rec["pred_answer"],
            gt_answers=rec["gt_answers"],
            verified_answers=rec["verified_all_answers"],
            question=rec["question"],
        )
        rec["stage2_metrics"] = s2
        agg.update(
            stage1_metrics=rec.get("stage1_metrics"),
            stage2_metrics=s2,
            latency_s=rec.get("latency_s"),
        )

    remaining = [s for s in samples if s["sample_key"] not in completed_keys]

    if torch.cuda.is_available() and not args.mock:
        torch.cuda.reset_peak_memory_stats()

    adapter = None
    pipeline = None
    capability_telemetry: Dict[str, Any] = {}

    if remaining:
        if not args.mock:
            _preflight_images(remaining)
        adapter = build_adapter(
            model_name=cfg.model_name,
            dtype=torch_dtype,
            device=device,
            hf_token=hf_token,
            mock=bool(args.mock),
        )
        capability_telemetry = dict(adapter.capability_report())
        pipeline = _build_pipeline(adapter, cfg)

        grouped = _group_by_image(remaining)
        for img_idx, (_, q_list) in enumerate(grouped, start=1):
            first_item = q_list[0]
            img_path = first_item.get("image_path")
            if args.mock:
                if img_path and os.path.isfile(img_path):
                    try:
                        with Image.open(img_path) as im:
                            image = im.convert("RGB")
                        capped_size = _cap_mock_image_size(image.size[0], image.size[1])
                        if image.size != capped_size:
                            resamp = getattr(Image, "Resampling", Image).BILINEAR
                            image = image.resize(capped_size, resamp)
                    except Exception:
                        image = _synthesize_mock_image(
                            first_item["image_name"], first_item["image_size"]
                        )
                else:
                    image = _synthesize_mock_image(
                        first_item["image_name"], first_item["image_size"]
                    )
            else:
                if not img_path or not os.path.isfile(img_path):
                    raise FileNotFoundError(f"Missing image file: {img_path}")
                with Image.open(img_path) as im:
                    image = im.convert("RGB")

            with open(jsonl_path, "a", encoding="utf-8") as jf:
                for item in q_list:
                    # ZERO GT LEAKAGE: inference receives ONLY (pipeline, image, question)
                    question = str(item["question"])
                    t0 = time.perf_counter()
                    res = _run_pipeline_inference(pipeline, image, question)
                    elapsed = time.perf_counter() - t0

                    pred_answer = str(getattr(res, "pred_text", "") or "")
                    pred_bbox = [
                        int(x)
                        for x in getattr(res, "stage1_bbox", [0, 0, image.size[0], image.size[1]])
                    ]
                    raw_sec_bbox = getattr(res, "secondary_bbox", None)
                    secondary_bbox = [int(x) for x in raw_sec_bbox] if raw_sec_bbox is not None else None
                    best_view_name = str(getattr(res, "best_view_name", "V_0"))
                    gate_active = bool(getattr(res, "gate_active", False))
                    delta_cf_h0 = float(getattr(res, "delta_cf_h0", 0.0))
                    candidates = list(getattr(res, "candidates", []))
                    candidate_scores = [float(x) for x in getattr(res, "candidate_scores", [])]
                    timing = dict(getattr(res, "timing", {}))
                    diagnostics = dict(getattr(res, "diagnostics", {}))

                    # POST-INFERENCE SCORING ONLY via unmodified scripts/benchmark/metrics.py
                    gts = item["gt_answers"]
                    gts_ver = item["verified_all_answers"]
                    gt_bbox = item["gt_bbox"]
                    sub_bboxes = item["sub_bboxes"]

                    s1_metrics = compute_stage1_metrics(pred_bbox, gt_bbox, sub_bboxes)
                    s2_metrics = compute_stage2_metrics(
                        pred_answer=pred_answer,
                        gt_answers=gts,
                        verified_answers=gts_ver,
                        question=question,
                    )
                    agg.update(stage1_metrics=s1_metrics, stage2_metrics=s2_metrics, latency_s=elapsed)

                    record = {
                        "sample_key": item["sample_key"],
                        "index": int(item["index"]),
                        "question_id": int(item["question_id"]),
                        "image_name": item["image_name"],
                        "question": question,
                        "gt_answers": gts,
                        "verified_all_answers": gts_ver,
                        "gt_bbox": gt_bbox,
                        "pred_bbox": pred_bbox,
                        "secondary_bbox": secondary_bbox,
                        "pred_answer": pred_answer,
                        "stage1_metrics": s1_metrics,
                        "stage2_metrics": s2_metrics,
                        "latency_s": round(float(elapsed), 4),
                        "best_view_name": best_view_name,
                        "gate_active": gate_active,
                        "delta_cf_h0": round(delta_cf_h0, 6),
                        "candidates": candidates,
                        "candidate_scores": candidate_scores,
                        "timing": timing,
                        "diagnostics": diagnostics,
                    }
                    records.append(record)
                    completed_keys.add(item["sample_key"])
                    jf.write(json.dumps(record, ensure_ascii=False) + "\n")

            if hasattr(adapter, "clear_cache"):
                try:
                    adapter.clear_cache()
                except Exception:
                    pass

            if (img_idx % 25 == 0) or (img_idx == len(grouped)):
                _atomic_write_json(
                    ckpt_path,
                    {
                        "checkpoint_version": "1.0",
                        "model_name": cfg.model_name,
                        "split": cfg.split,
                        "total_completed": len(records),
                        "completed_sample_keys": list(completed_keys),
                        "summary_metrics": agg.summary(),
                        "records": records,
                    },
                )
            del image
            if not args.mock:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    else:
        prev_tel, prev_env = _read_existing_telemetry(meta_path, output_dir)
        if prev_tel:
            capability_telemetry = prev_tel
        elif args.mock:
            tmp_adapter = build_adapter(
                model_name=cfg.model_name,
                dtype=torch_dtype,
                device="cpu",
                mock=True,
            )
            capability_telemetry = dict(tmp_adapter.capability_report())
            del tmp_adapter
        if prev_env:
            env_probe = prev_env

    peak_alloc = (
        torch.cuda.max_memory_allocated() / (1024 ** 3)
        if torch.cuda.is_available() and not args.mock
        else 0.0
    )
    peak_res = (
        torch.cuda.max_memory_reserved() / (1024 ** 3)
        if torch.cuda.is_available() and not args.mock
        else 0.0
    )

    del pipeline, adapter
    gc.collect()
    if torch.cuda.is_available() and not args.mock:
        torch.cuda.empty_cache()

    total_time_s = time.perf_counter() - t_run0
    run_meta = _build_run_metadata(
        args,
        cfg,
        device,
        torch_dtype,
        total_time_s,
        peak_vram_alloc_gb=peak_alloc,
        peak_vram_res_gb=peak_res,
    )

    if is_sharded:
        _atomic_write_json(
            ckpt_path,
            {
                "checkpoint_version": "1.0",
                "model_name": cfg.model_name,
                "split": cfg.split,
                "worker_id": int(args.worker_id),
                "num_workers": int(args.num_workers),
                "total_completed": len(records),
                "completed_sample_keys": list(completed_keys),
                "summary_metrics": agg.summary(),
                "records": records,
            },
        )
        if meta_path:
            _atomic_write_json(
                meta_path,
                {
                    "worker_id": int(args.worker_id),
                    "num_workers": int(args.num_workers),
                    "peak_vram_allocated_gb": round(float(peak_alloc), 3),
                    "peak_vram_reserved_gb": round(float(peak_res), 3),
                    "total_time_s": round(float(total_time_s), 3),
                    "capability_telemetry": capability_telemetry,
                    "env_probe": env_probe,
                },
            )
        print(
            f"[WORKER {args.worker_id}/{args.num_workers}] Finished {len(records)} samples "
            f"in {total_time_s:.2f}s | Peak VRAM={peak_alloc:.2f} GB"
        )
        return agg.summary()

    summary = _write_master_outputs(
        output_dir,
        records,
        cfg,
        run_meta,
        capability_telemetry=capability_telemetry,
        env_probe=env_probe,
    )
    s2 = summary["stage2"]
    print(
        f"[DONE] model={cfg.model_name} split={cfg.split} mode={cfg.focus_mode} "
        f"N={summary['total_evaluated_samples']} "
        f"F1={s2['f1_verified_pct']:.2f}% Sub={s2['substring_match_verified_pct']:.2f}% "
        f"Comp={summary['composite_pct']:.2f}% EM={s2['exact_match_verified_pct']:.2f}% "
        f"ANLS={s2['anls_verified_pct']:.2f}% Gate={summary['gate_active_rate_pct']:.1f}% "
        f"R2={summary['secondary_region_rate_pct']:.1f}% "
        f"PeakVRAM={peak_alloc:.2f}GB ({total_time_s:.2f}s)"
    )
    if "unseen_340_images" in summary:
        u = summary["unseen_340_images"]
        u2 = u["stage2"]
        print(
            f"[UNSEEN-340] N={u['total_evaluated_samples']} imgs={u['unique_images_count']} "
            f"F1={u2['f1_verified_pct']:.2f}% Sub={u2['substring_match_verified_pct']:.2f}% "
            f"Comp={u['composite_pct']:.2f}% EM={u2['exact_match_verified_pct']:.2f}% "
            f"ANLS={u2['anls_verified_pct']:.2f}%"
        )
    return summary


def aggregate_shards(
    args: argparse.Namespace,
    cfg: RelFoveaConfig,
    total_time_s: float = 0.0,
) -> Dict[str, Any]:
    """Merge sharded predictions & `meta_shard_{k}.json` telemetry without loading an adapter."""
    output_dir = _resolve_repo_path(args.output_dir)
    num_workers = max(1, int(args.multi_proc or args.num_workers))
    device = "cpu" if args.mock else (args.device if torch.cuda.is_available() else "cpu")
    torch_dtype = torch.float32 if args.mock else resolve_torch_dtype(cfg.dtype, device=device)

    all_records: List[Dict[str, Any]] = []
    seen_keys: Set[str] = set()
    peak_alloc = 0.0
    peak_res = 0.0
    capability_telemetry: Dict[str, Any] = {}
    env_probe: Dict[str, Any] = {}
    shard_times: List[float] = []

    for k in range(num_workers):
        shard_jsonl = os.path.join(output_dir, f"predictions_shard_{k}.jsonl")
        shard_ckpt = os.path.join(output_dir, f"checkpoint_shard_{k}.json")
        recs_k, _ = _load_existing_records(shard_jsonl, shard_ckpt)
        for rec in recs_k:
            key = str(rec.get("sample_key") or f"{rec.get('question_id')}_{rec.get('image_name')}")
            if key not in seen_keys:
                seen_keys.add(key)
                all_records.append(rec)

        meta_k = os.path.join(output_dir, f"meta_shard_{k}.json")
        if os.path.isfile(meta_k):
            try:
                with open(meta_k, "r", encoding="utf-8") as mf:
                    mdata = json.load(mf)
                peak_alloc += float(mdata.get("peak_vram_allocated_gb", 0.0))
                peak_res += float(mdata.get("peak_vram_reserved_gb", 0.0))
                if "total_time_s" in mdata:
                    shard_times.append(float(mdata["total_time_s"]))
                if not capability_telemetry and isinstance(mdata.get("capability_telemetry"), dict):
                    if mdata["capability_telemetry"]:
                        capability_telemetry = dict(mdata["capability_telemetry"])
                if not env_probe and isinstance(mdata.get("env_probe"), dict):
                    if mdata["env_probe"]:
                        env_probe = dict(mdata["env_probe"])
            except Exception:
                pass

    if not env_probe:
        env_probe = _collect_env_probe()

    eff_total_time = float(total_time_s) if total_time_s > 0.0 else (max(shard_times) if shard_times else 0.0)
    run_meta = _build_run_metadata(
        args,
        cfg,
        device,
        torch_dtype,
        eff_total_time,
        peak_vram_alloc_gb=peak_alloc,
        peak_vram_res_gb=peak_res,
    )
    summary = _write_master_outputs(
        output_dir,
        all_records,
        cfg,
        run_meta,
        capability_telemetry=capability_telemetry,
        env_probe=env_probe,
    )
    s2 = summary["stage2"]
    print(
        f"[MERGED {num_workers} SHARDS] N={summary['total_evaluated_samples']} "
        f"F1={s2['f1_verified_pct']:.2f}% Sub={s2['substring_match_verified_pct']:.2f}% "
        f"Comp={summary['composite_pct']:.2f}% EM={s2['exact_match_verified_pct']:.2f}% "
        f"ANLS={s2['anls_verified_pct']:.2f}%"
    )
    if "unseen_340_images" in summary:
        u = summary["unseen_340_images"]
        u2 = u["stage2"]
        print(
            f"[UNSEEN-340] N={u['total_evaluated_samples']} imgs={u['unique_images_count']} "
            f"F1={u2['f1_verified_pct']:.2f}% Sub={u2['substring_match_verified_pct']:.2f}% "
            f"Comp={u['composite_pct']:.2f}%"
        )
    return summary


def run_multiprocess_coordinator(args: argparse.Namespace, cfg: RelFoveaConfig) -> Dict[str, Any]:
    num_workers = int(args.multi_proc)
    output_dir = _resolve_repo_path(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    t0 = time.perf_counter()

    if not args.mock:
        _authenticate_hf(args.hf_token)
        _ = load_benchmark_dataset(
            args.dataset,
            data_dir=args.data_dir,
            ram_stage_dir=args.ram_stage_dir,
            hf_token=args.hf_token,
            mock=False,
        )

    if args.overwrite:
        for pattern in (
            "predictions_shard_*.jsonl*",
            "checkpoint_shard_*.json*",
            "meta_shard_*.json*",
            "predictions.jsonl*",
            "checkpoint.json*",
            "summary_metrics.json*",
            "config_used.json*",
            "sha256sum.txt",
        ):
            for f in glob.glob(os.path.join(output_dir, pattern)):
                try:
                    os.remove(f)
                except OSError:
                    pass

    procs: List[subprocess.Popen] = []
    for k in range(num_workers):
        cmd = [
            sys.executable,
            "-m",
            "experiments.rel_fovea.run_benchmark",
            "--model-name",
            cfg.model_name,
            "--dtype",
            cfg.dtype,
            "--focus-mode",
            cfg.focus_mode,
            "--max-new-tokens",
            str(cfg.max_new_tokens),
            "--tau-sal",
            str(cfg.tau_sal),
            "--p-ctx",
            str(cfg.p_ctx),
            "--lambda-cf",
            str(cfg.lambda_cf),
            "--tau-len",
            str(cfg.tau_len),
            "--dataset",
            args.dataset,
            "--data-dir",
            args.data_dir,
            "--output-dir",
            args.output_dir,
            "--device",
            args.device,
            "--multi-proc",
            "0",
            "--num-workers",
            str(num_workers),
            "--worker-id",
            str(k),
        ]
        if cfg.split == "tune_60":
            cmd.append("--tune60")
        elif cfg.split == "holdout_140":
            cmd.append("--holdout140")
        elif cfg.split == "dev_200":
            cmd.append("--dev200")
        else:
            cmd.append("--full")
        if args.limit and int(args.limit) > 0:
            cmd.extend(["--limit", str(args.limit)])
        if args.ram_stage_dir:
            cmd.extend(["--ram-stage-dir", args.ram_stage_dir])
        if args.hf_token:
            cmd.extend(["--hf-token", args.hf_token])
        if args.overwrite:
            cmd.append("--overwrite")
        if not args.resume:
            cmd.append("--no-resume")
        if args.mock:
            cmd.append("--mock")
        if args.no_rel_att:
            cmd.append("--no-rel-att")
        if args.no_r2:
            cmd.append("--no-r2")
        if args.no_joint_multiview:
            cmd.append("--no-joint-multiview")
        if args.no_visual_cd:
            cmd.append("--no-visual-cd")
        if bool(cfg.enable_cf_proof):
            cmd.append("--enable-cf-proof")
        if bool(args.no_cf_proof):
            cmd.append("--no-cf-proof")

        env = os.environ.copy()
        env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
        env["PYTHONIOENCODING"] = "utf-8"
        procs.append(subprocess.Popen(cmd, cwd=PROJECT_ROOT, env=env))

    failures: List[Tuple[int, int]] = []
    for k, p in enumerate(procs):
        rc = p.wait()
        if rc != 0:
            failures.append((k, rc))
    if failures:
        raise RuntimeError(f"Worker subprocess(es) failed: {failures}")

    total_time_s = time.perf_counter() - t0
    return aggregate_shards(args, cfg, total_time_s=total_time_s)


# ==============================================================================
# CLI ENTRYPOINT
# ==============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="R-FOVEA Cross-Model ViTextVQA Benchmark Runner"
    )
    parser.add_argument("--tune60", action="store_true", help="Evaluate on tune_60 split.")
    parser.add_argument("--holdout140", action="store_true", help="Evaluate on holdout_140 split.")
    parser.add_argument("--dev200", action="store_true", help="Evaluate on dev_200 split.")
    parser.add_argument("--full", action="store_true", help="Evaluate on all 1,222 questions.")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of questions.")

    parser.add_argument("--model-name", "--model_name", dest="model_name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--dtype", type=str, default="bf16", choices=sorted(VALID_DTYPES))
    parser.add_argument("--hf-token", "--hf_token", dest="hf_token", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--focus-mode",
        "--focus_mode",
        dest="focus_mode",
        type=str,
        default="crop_joint",
        choices=sorted(VALID_FOCUS_MODES),
    )
    parser.add_argument(
        "--max-new-tokens",
        "--max_new_tokens",
        dest="max_new_tokens",
        type=int,
        default=48,
    )

    # Strictly 4 tunable method hyperparameters
    parser.add_argument("--tau-sal", "--tau_sal", dest="tau_sal", type=float, default=None)
    parser.add_argument("--p-ctx", "--p_ctx", dest="p_ctx", type=float, default=None)
    parser.add_argument("--lambda-cf", "--lambda_cf", dest="lambda_cf", type=float, default=None)
    parser.add_argument("--tau-len", "--tau_len", dest="tau_len", type=float, default=None)

    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--data-dir", "--data_dir", dest="data_dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", "--output_dir", dest="output_dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--ram-stage-dir",
        "--ram_stage_dir",
        dest="ram_stage_dir",
        type=str,
        default="/dev/shm/vitextvqa_400_ram" if os.path.isdir("/dev/shm") else None,
    )

    parser.add_argument("--multi-proc", "--multi_proc", dest="multi_proc", type=int, default=0)
    parser.add_argument("--num-workers", "--num_workers", dest="num_workers", type=int, default=1)
    parser.add_argument("--worker-id", "--worker_id", dest="worker_id", type=int, default=0)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--resume", dest="resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--no-rel-att", dest="no_rel_att", action="store_true", help="Ablation: disable A_q/A_gen relative attention.")
    parser.add_argument("--no-r2", dest="no_r2", action="store_true", help="Ablation: disable secondary disjoint region R_2.")
    parser.add_argument("--no-joint-multiview", dest="no_joint_multiview", action="store_true", help="Ablation: disable joint [V_0 + V_crop] multiview.")
    parser.add_argument("--no-visual-cd", dest="no_visual_cd", action="store_true", help="Ablation: disable Mean-RGB Visual-CD decoding.")
    parser.add_argument(
        "--enable-cf-proof",
        dest="enable_cf_proof",
        action="store_true",
        default=False,
        help="Opt-in: enable Blurred-ROI counterfactual miss gate (v14 defaults to False).",
    )
    parser.add_argument("--no-cf-proof", dest="no_cf_proof", action="store_true", help="Backward-compatible flag: force-disable Blurred-ROI counterfactual gate.")
    return parser


def _resolve_split_name(args: argparse.Namespace) -> str:
    flags = [
        ("tune_60", bool(args.tune60)),
        ("holdout_140", bool(args.holdout140)),
        ("dev_200", bool(args.dev200)),
        ("full", bool(args.full)),
    ]
    selected = [name for name, active in flags if active]
    if len(selected) > 1:
        raise ValueError(f"Specify at most one split flag, got: {selected}")
    return selected[0] if selected else "full"


def _build_config_from_args(args: argparse.Namespace) -> RelFoveaConfig:
    defaults = RelFoveaConfig()
    split_name = _resolve_split_name(args)
    return RelFoveaConfig(
        tau_sal=defaults.tau_sal if args.tau_sal is None else float(args.tau_sal),
        p_ctx=defaults.p_ctx if args.p_ctx is None else float(args.p_ctx),
        lambda_cf=defaults.lambda_cf if args.lambda_cf is None else float(args.lambda_cf),
        tau_len=defaults.tau_len if args.tau_len is None else float(args.tau_len),
        focus_mode=str(args.focus_mode),
        model_name=str(args.model_name),
        dtype="fp32" if args.mock else str(args.dtype),
        split=split_name,
        output_dir=str(args.output_dir),
        max_new_tokens=int(args.max_new_tokens),
        enable_rel_attention=not bool(args.no_rel_att),
        enable_secondary_region=not bool(args.no_r2),
        enable_joint_multiview=not bool(args.no_joint_multiview),
        enable_visual_cd=not bool(args.no_visual_cd),
        enable_cf_proof=bool(args.enable_cf_proof) and not bool(args.no_cf_proof),
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    cfg = _build_config_from_args(args)

    if args.aggregate:
        aggregate_shards(args, cfg)
        return

    if args.multi_proc and int(args.multi_proc) > 1:
        run_multiprocess_coordinator(args, cfg)
        return

    run_worker(args, cfg)


if __name__ == "__main__":
    main()
