"""Data loading, curated showcase presets, and verified benchmark tables for FoveaProof."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent

DEFAULT_PREDICTIONS_PATH = Path(
    os.environ.get(
        "FOVEAPROOF_PREDICTIONS",
        str(REPO_ROOT / "results" / "rel_fovea" / "predictions.jsonl"),
    )
)
DEFAULT_IMAGES_DIR = Path(
    os.environ.get(
        "FOVEAPROOF_IMAGES_DIR",
        str(REPO_ROOT / "data" / "vitextvqa" / "st_images"),
    )
)
FIGURES_DIR = REPO_ROOT / "docs" / "figures" / "foveaproof"

# Ordered showcase presets covering watermark, diacritic, uppercase, address, R2 secondary, and Gate=0
CURATED_PRESETS: dict[str, str] = {
    "Báo Đà Nẵng (Watermark)": "7909_2709.jpg",
    "Bánh đa cá rô đồng (Diacritic)": "10835_3628.jpg",
    "Ấm áp như lòng mẹ (Slogan)": "7623_2617.jpg",
    "59 KP7, Thống Nhất (Address)": "2313_874.jpg",
    "Bán sỉ và lẻ (Secondary R̃₂)": "76_22.jpg",
    "Kiến thức (Gate Skipped)": "374_126.jpg",
}

PRESET_DESCRIPTIONS: dict[str, str] = {
    "7909_2709.jpg": "Chữ watermark nhỏ góc dưới phải ảnh; baseline V₀ đoán nhầm dấu thành 'Báo Đàn Ang'.",
    "10835_3628.jpg": "Biển hiệu san sát trên phố; V₀ nhìn toàn cục đọc lệch dấu thành 'Bánh đa cá đỏ đồng'.",
    "7623_2617.jpg": "Chữ viết hoa ở khoảng cách xa bị mất dấu nặng/hỏi; Focus Map phóng to sửa đúng hoàn toàn.",
    "2313_874.jpg": "Số nhà nhỏ trên băng rôn; V₀ đọc nhầm số '58' và 'Thông Nhất', FoveaProof sửa thành '59 KP7, Thống Nhất'.",
    "76_22.jpg": "Kích hoạt cả vùng chính R̃₁ và vùng phụ rời R̃₂ để phân tách hai tiệm kề nhau, thắng ở V_0+V_crop.",
    "374_126.jpg": "Làm mờ vùng khoanh không làm giảm log-likelihood của h₀ (Δ_CF < 0), cổng tự chẩn đoán tắt zoom (Gate = 0).",
}

# Verified benchmark table on FULL_1222 (400 verified images / 1,222 questions)
BENCHMARK_TABLE: list[dict[str, Any]] = [
    {"method": "Aya-Vision-8B", "group": "External VLM (3B–8B)", "f1": 22.59, "sub": 19.80, "comp": 21.20, "em": 4.09, "anls": 12.94, "vqa": None},
    {"method": "EraX-VL-2B-V1.5", "group": "External VLM (1B–2B)", "f1": 34.38, "sub": 51.88, "comp": 43.13, "em": 1.55, "anls": 10.22, "vqa": None},
    {"method": "ED / FastED (1B)", "group": "Same-Backbone Training-Free", "f1": 42.19, "sub": 39.61, "comp": 40.90, "em": 13.67, "anls": 27.72, "vqa": None},
    {"method": "Vintern-3B-beta", "group": "External VLM (3B–8B)", "f1": 44.82, "sub": 62.36, "comp": 53.59, "em": 10.64, "anls": 22.15, "vqa": None},
    {"method": "Vintern-1B-v3_5 (Gốc)", "group": "Base 1B", "f1": 48.30, "sub": 57.69, "comp": 52.99, "em": 15.22, "anls": 30.01, "vqa": None},
    {"method": "ZoomEye (1B)", "group": "Same-Backbone Training-Free", "f1": 50.49, "sub": 50.57, "comp": 50.53, "em": 21.11, "anls": 37.75, "vqa": None},
    {"method": "Qwen2.5-VL-7B-Instruct", "group": "External VLM (3B–8B)", "f1": 51.11, "sub": 62.03, "comp": 56.57, "em": 16.94, "anls": 31.93, "vqa": None},
    {"method": "EraX-VL-7B-V1.5", "group": "External VLM (3B–8B)", "f1": 51.69, "sub": 61.87, "comp": 56.78, "em": 18.25, "anls": 33.24, "vqa": None},
    {"method": "Qwen2.5-VL-3B-Instruct", "group": "External VLM (3B–8B)", "f1": 53.17, "sub": 56.55, "comp": 54.86, "em": 23.65, "anls": 39.23, "vqa": None},
    {"method": "PAI (1B)", "group": "Same-Backbone Training-Free", "f1": 54.28, "sub": 59.41, "comp": 56.85, "em": 23.40, "anls": 41.24, "vqa": None},
    {"method": "AvisC (1B)", "group": "Same-Backbone Training-Free", "f1": 56.02, "sub": 55.73, "comp": 55.88, "em": 24.22, "anls": 45.09, "vqa": None},
    {"method": "Zoom-Contrast (1B)", "group": "Same-Backbone Training-Free", "f1": 64.12, "sub": 62.19, "comp": 63.16, "em": 36.99, "anls": 55.55, "vqa": None},
    {"method": "Vintern-1B (V₀ Concise)", "group": "V₀ Concise Baseline", "f1": 70.19, "sub": 60.64, "comp": 65.42, "em": 47.46, "anls": 65.99, "vqa": 47.30},
    {"method": "FoveaProof (Đề xuất, 1B)", "group": "FoveaProof (Proposed)", "f1": 73.50, "sub": 64.65, "comp": 69.08, "em": 51.64, "anls": 68.12, "vqa": 51.47},
]

SPLIT_TABLE: list[dict[str, Any]] = [
    {"split": "TUNE_60 (manifest)", "n": 60, "v0_f1": 78.15, "v0_sub": 68.33, "fp_f1": 82.53, "fp_sub": 76.67, "fp_em": 63.33, "fp_anls": 78.49, "oracle_f1": 89.47, "oracle_sub": 85.00},
    {"split": "HOLDOUT_140 (manifest)", "n": 140, "v0_f1": 70.83, "v0_sub": 58.57, "fp_f1": 74.68, "fp_sub": 62.14, "fp_em": 52.86, "fp_anls": 68.88, "oracle_f1": 82.82, "oracle_sub": 75.00},
    {"split": "DEV_200 (manifest)", "n": 200, "v0_f1": 73.03, "v0_sub": 61.50, "fp_f1": 77.03, "fp_sub": 66.50, "fp_em": 56.00, "fp_anls": 71.76, "oracle_f1": 84.82, "oracle_sub": 78.00},
    {"split": "UNSEEN_340 (ngoài tune)", "n": 1026, "v0_f1": 70.13, "v0_sub": 60.43, "fp_f1": 72.90, "fp_sub": 64.23, "fp_em": 51.27, "fp_anls": 67.21, "oracle_f1": 81.91, "oracle_sub": 75.15},
    {"split": "FULL_1222 (gt_answers)", "n": 1222, "v0_f1": 67.32, "v0_sub": 56.38, "fp_f1": 70.43, "fp_sub": 59.90, "fp_em": 46.56, "fp_anls": 66.45, "oracle_f1": 79.21, "oracle_sub": 70.29},
    {"split": "FULL_1222 (verified_all_answers)", "n": 1222, "v0_f1": 70.19, "v0_sub": 60.64, "fp_f1": 73.50, "fp_sub": 64.65, "fp_em": 51.64, "fp_anls": 68.12, "oracle_f1": 82.29, "oracle_sub": 75.29},
]

LOCKED_HYPERPARAMS: list[tuple[str, str, str]] = [
    ("τ_sal = 0.25", "Ngưỡng saliency", "Giữ vùng ≥ 25% đỉnh bản đồ Focus Map để cắt hộp ROI R₁."),
    ("p_ctx = 0.60", "Hệ số đệm ngữ cảnh", "Mở rộng hộp R₁ thêm 60% mỗi chiều thành R̃₁ tránh cắt cụt nét chữ."),
    ("λ_cf = 0.35", "Trọng số phản thực", "Điều chỉnh điểm chứng cứ theo Δ_CF khi làm mờ R̃₁ bằng Mean Image."),
    ("τ_len = 0.15", "Phạt độ dài", "Chuẩn hóa độ dài chuỗi token để tránh thiên vị đáp án quá dài/quá ngắn."),
]


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _is_h0_improved(rec: dict[str, Any]) -> bool:
    """Return True when FoveaProof changes V0 draft h_0 into a verified EM=1 answer."""
    diag = rec.get("diagnostics") or {}
    h0 = _norm_text(diag.get("h_0", ""))
    pred = _norm_text(rec.get("pred_answer", ""))
    em = float((rec.get("stage2_metrics") or {}).get("em_verified", 0.0))
    return em >= 0.999 and h0 != pred


@st.cache_data(show_spinner="Đang tải 1,222 kết quả FoveaProof...")
def load_predictions(path_str: str = str(DEFAULT_PREDICTIONS_PATH)) -> tuple[dict[str, dict[str, Any]], pd.DataFrame]:
    """Load predictions.jsonl into a lookup dict by sample_key and a summary DataFrame."""
    path = Path(path_str)
    if not path.exists():
        return {}, pd.DataFrame()

    by_key: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            key = rec["sample_key"]
            by_key[key] = rec
            diag = rec.get("diagnostics") or {}
            s1 = rec.get("stage1_metrics") or {}
            s2 = rec.get("stage2_metrics") or {}
            timing = rec.get("timing") or {}
            rows.append(
                {
                    "sample_key": key,
                    "image_name": rec.get("image_name", ""),
                    "question": rec.get("question", ""),
                    "h0_answer": diag.get("h_0", ""),
                    "pred_answer": rec.get("pred_answer", ""),
                    "gt_primary": (rec.get("verified_all_answers") or rec.get("gt_answers") or [""])[0],
                    "improved_over_h0": _is_h0_improved(rec),
                    "has_secondary": rec.get("secondary_bbox") is not None,
                    "gate_active": bool(rec.get("gate_active", False)),
                    "best_view_name": rec.get("best_view_name", ""),
                    "delta_cf_h0": float(rec.get("delta_cf_h0", 0.0)),
                    "em_verified": float(s2.get("em_verified", 0.0)),
                    "f1_verified": float(s2.get("f1_verified", 0.0)),
                    "anls_verified": float(s2.get("anls_verified", 0.0)),
                    "sub_verified": float(s2.get("substring_verified", 0.0)),
                    "recall": float(s1.get("recall", 0.0)),
                    "hit_iou_05": float(s1.get("hit_iou_05", 0.0)),
                    "total_s": float(timing.get("total_s", rec.get("latency_s", 0.0))),
                }
            )
    df = pd.DataFrame(rows)
    return by_key, df


def load_sample_image(image_name: str, images_dir: str = str(DEFAULT_IMAGES_DIR)) -> tuple[Image.Image, bool]:
    """Load a ViTextVQA sample image in RGB, returning a placeholder if missing."""
    img_path = Path(images_dir) / image_name
    if img_path.exists():
        with Image.open(img_path) as im:
            return im.convert("RGB"), True

    placeholder = Image.new("RGB", (640, 400), color=(241, 245, 249))
    draw = ImageDraw.Draw(placeholder)
    draw.rectangle([20, 20, 620, 380], outline=(148, 163, 184), width=2)
    draw.text((40, 180), f"Image not found: {image_name}", fill=(100, 116, 139))
    return placeholder, False


def build_candidate_table(rec: dict[str, Any]) -> pd.DataFrame:
    """Safely assemble candidate-level counterfactual verification diagnostics."""
    diag = rec.get("diagnostics") or {}
    cands = rec.get("candidates") or []
    n = len(cands)
    if n == 0:
        return pd.DataFrame()

    cf_lifts = list(diag.get("cf_lifts_grounded") or [0.0] * n)
    pmi = list(diag.get("pmi_tok_grounded") or [0.0] * n)
    post = list(diag.get("posterior_weights") or [0.0] * n)
    mbr = list(diag.get("mbr_utilities") or [0.0] * n)
    log_ev = list(diag.get("log_ev_grounded") or [0.0] * n)
    best_views = list(diag.get("best_view_per_cand") or [rec.get("best_view_name", "V_0")] * n)

    # vis_margins_all may contain pre-pruned negative entries when grounding filter dropped candidates
    vis_all = list(diag.get("vis_margins_all") or [])
    if len(vis_all) == n:
        vis_col = [f"{v:+.2f}" for v in vis_all]
    else:
        pos_vis = [v for v in vis_all if v > 0]
        if len(pos_vis) == n:
            vis_col = [f"{v:+.2f}" for v in pos_vis]
        else:
            vis_col = ["—" for _ in range(n)]

    pred_norm = _norm_text(rec.get("pred_answer", ""))
    rows = []
    for i, cand in enumerate(cands):
        is_winner = _norm_text(cand) == pred_norm
        rows.append(
            {
                "Trạng thái": "✓ Chọn" if is_winner else "",
                "Ứng viên": cand,
                "Best View": best_views[i] if i < len(best_views) else "—",
                "CF Lift (Δ_CF)": round(float(cf_lifts[i]), 3) if i < len(cf_lifts) else 0.0,
                "Visual Margin": vis_col[i],
                "PMI Token": round(float(pmi[i]), 2) if i < len(pmi) else 0.0,
                "Log Evidence": round(float(log_ev[i]), 3) if i < len(log_ev) else 0.0,
                "Posterior P(c)": round(float(post[i]) * 100.0, 1) if i < len(post) else 0.0,
                "MBR Utility": round(float(mbr[i]), 3) if i < len(mbr) else 0.0,
            }
        )
    df_cand = pd.DataFrame(rows).sort_values(by=["MBR Utility", "Posterior P(c)"], ascending=[False, False])
    return df_cand.reset_index(drop=True)


def build_view_hypotheses_table(rec: dict[str, Any]) -> pd.DataFrame:
    """Return a clean table of concise & verbose hypotheses across views."""
    diag = rec.get("diagnostics") or {}
    per_view = diag.get("per_view_hyps") or {}
    best_view = rec.get("best_view_name", "")
    rows = []
    for view_name, vals in per_view.items():
        if not isinstance(vals, dict):
            continue
        rows.append(
            {
                "Góc nhìn (View)": f"★ {view_name}" if view_name == best_view else view_name,
                "Nhánh Ngắn gọn (Concise)": vals.get("concise", "—"),
                "Nhánh Đầy đủ (Verbatim)": vals.get("verb", "—"),
            }
        )
    return pd.DataFrame(rows)
