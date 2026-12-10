"""Visual overlays, counterfactual masks, and Plotly charts for the FoveaProof Streamlit demo."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from PIL import Image, ImageDraw, ImageFont, ImageOps
from plotly.subplots import make_subplots

COLOR_R1 = (184, 74, 57)      # Coral red #B84A39
COLOR_R1_TILDE = (38, 115, 88)  # Emerald green #267358
COLOR_R2 = (217, 119, 6)      # Amber #D97706
COLOR_GT = (46, 98, 149)      # Academic blue #2E6295


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for font_name in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(font_name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _clamp_box(box: Sequence[float | int], width: int, height: int) -> tuple[int, int, int, int] | None:
    if not box or len(box) != 4:
        return None
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(x1 + 1, min(width, x2))
    y2 = max(y1 + 1, min(height, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def _draw_dashed_rect(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    color: tuple[int, int, int, int],
    width: int = 3,
    dash: int = 12,
    gap: int = 7,
) -> None:
    x1, y1, x2, y2 = box
    # Top and bottom edges
    for x in range(x1, x2, dash + gap):
        xe = min(x + dash, x2)
        draw.line([(x, y1), (xe, y1)], fill=color, width=width)
        draw.line([(x, y2), (xe, y2)], fill=color, width=width)
    # Left and right edges
    for y in range(y1, y2, dash + gap):
        ye = min(y + dash, y2)
        draw.line([(x1, y), (x1, ye)], fill=color, width=width)
        draw.line([(x2, y), (x2, ye)], fill=color, width=width)


def _draw_tag(
    draw: ImageDraw.ImageDraw,
    anchor_xy: tuple[int, int],
    text: str,
    bg_rgb: tuple[int, int, int],
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    img_w: int,
    img_h: int,
    prefer_below: bool = False,
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    pad_x, pad_y = 7, 4
    pw = tw + pad_x * 2
    ph = th + pad_y * 2

    tx = max(4, min(img_w - pw - 4, anchor_xy[0]))
    if prefer_below:
        ty = anchor_xy[1] + 4
        if ty + ph > img_h - 4:
            ty = max(4, anchor_xy[1] - ph - 4)
    else:
        ty = anchor_xy[1] - ph - 3
        if ty < 4:
            ty = min(img_h - ph - 4, anchor_xy[1] + 4)

    draw.rounded_rectangle([tx, ty, tx + pw, ty + ph], radius=5, fill=(*bg_rgb, 232))
    draw.text((tx + pad_x, ty + pad_y - 1), text, fill=(255, 255, 255, 255), font=font)


def draw_stage1_overlay(
    img: Image.Image,
    r1: Sequence[int] | None,
    r1_tilde: Sequence[int] | None,
    r2_tilde: Sequence[int] | None = None,
    gt_bbox: Sequence[int] | None = None,
    show_r1: bool = True,
    show_r1_tilde: bool = True,
    show_r2: bool = True,
    show_gt: bool = False,
) -> Image.Image:
    """Overlay Stage 1 Focus Map boxes (R1, R~1 +60% ctx, R~2, optional GT) onto V0."""
    base = img.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = base.size
    stroke_w = max(3, int(round(min(w, h) * 0.005)))
    font = _load_font(max(14, int(round(min(w, h) * 0.026))))

    # 1. R~1 (+60% context)
    if show_r1_tilde and r1_tilde:
        box = _clamp_box(r1_tilde, w, h)
        if box:
            draw.rectangle(box, fill=(*COLOR_R1_TILDE, 26), outline=(*COLOR_R1_TILDE, 245), width=stroke_w)
            _draw_tag(draw, (box[0], box[1]), "R~1 (+60% ctx)", COLOR_R1_TILDE, font, w, h)

    # 2. R1 (tight Focus Map ROI)
    if show_r1 and r1:
        box = _clamp_box(r1, w, h)
        if box:
            draw.rectangle(box, fill=(*COLOR_R1, 22), outline=(*COLOR_R1, 245), width=stroke_w)
            _draw_tag(draw, (box[0], box[3]), "R1 (Tight)", COLOR_R1, font, w, h, prefer_below=True)

    # 3. Secondary R~2
    if show_r2 and r2_tilde:
        box = _clamp_box(r2_tilde, w, h)
        if box:
            draw.rectangle(box, fill=(*COLOR_R2, 26), outline=(*COLOR_R2, 245), width=stroke_w)
            _draw_tag(draw, (box[0], box[1]), "R~2 (Secondary)", COLOR_R2, font, w, h)

    # 4. Optional GT bbox (dashed blue)
    if show_gt and gt_bbox:
        box = _clamp_box(gt_bbox, w, h)
        if box:
            _draw_dashed_rect(draw, box, (*COLOR_GT, 245), width=max(2, stroke_w - 1))
            _draw_tag(draw, (box[2] - 80, box[1]), "GT Box", COLOR_GT, font, w, h)

    combined = Image.alpha_composite(base, overlay)
    return combined.convert("RGB")


def make_foveated_crop(img: Image.Image, bbox: Sequence[int] | None, border_color: tuple[int, int, int] = COLOR_R1_TILDE) -> Image.Image:
    """Crop the padded ROI region from V0 and add a subtle semantic frame."""
    w, h = img.size
    box = _clamp_box(bbox, w, h) if bbox else None
    crop = img.crop(box) if box else img.copy()
    return ImageOps.expand(crop, border=4, fill=border_color)


def make_counterfactual_mask(img: Image.Image, bbox: Sequence[int] | None, label: str = "Masked R~1 (Mean RGB)") -> Image.Image:
    """Occlude bbox with the image's global mean RGB color to build V0 \\ R~1."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    mean_rgb = tuple(int(round(v)) for v in arr.mean(axis=(0, 1)))
    out = img.convert("RGBA")
    overlay = Image.new("RGBA", out.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = out.size
    box = _clamp_box(bbox, w, h) if bbox else None
    if box:
        stroke_w = max(3, int(round(min(w, h) * 0.005)))
        font = _load_font(max(14, int(round(min(w, h) * 0.025))))
        draw.rectangle(box, fill=(*mean_rgb, 255), outline=(*COLOR_R1, 245), width=stroke_w)
        _draw_tag(draw, (box[0], box[1]), label, COLOR_R1, font, w, h)
    return Image.alpha_composite(out, overlay).convert("RGB")


def compute_padded_box_from_pct(
    width: int,
    height: int,
    x1_pct: float,
    y1_pct: float,
    x2_pct: float,
    y2_pct: float,
    p_ctx: float,
) -> tuple[list[int], list[int]]:
    """Convert normalized percentage sliders into tight R1 and context-padded R~1 boxes."""
    rx1 = int(round(min(x1_pct, x2_pct) / 100.0 * width))
    ry1 = int(round(min(y1_pct, y2_pct) / 100.0 * height))
    rx2 = int(round(max(x1_pct, x2_pct) / 100.0 * width))
    ry2 = int(round(max(y1_pct, y2_pct) / 100.0 * height))
    rx2 = max(rx1 + 8, min(width, rx2))
    ry2 = max(ry1 + 8, min(height, ry2))

    bw = rx2 - rx1
    bh = ry2 - ry1
    pad_w = int(round(bw * p_ctx / 2.0))
    pad_h = int(round(bh * p_ctx / 2.0))
    tx1 = max(0, rx1 - pad_w)
    ty1 = max(0, ry1 - pad_h)
    tx2 = min(width, rx2 + pad_w)
    ty2 = min(height, ry2 + pad_h)
    return [rx1, ry1, rx2, ry2], [tx1, ty1, tx2, ty2]


def make_mean_image_swatch(img: Image.Image) -> tuple[Image.Image, tuple[int, int, int]]:
    """Create a solid Mean Image (I_empty) swatch matching the global RGB mean of img."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    mean_rgb = tuple(int(round(v)) for v in arr.mean(axis=(0, 1)))
    swatch = Image.new("RGB", (340, 150), color=mean_rgb)
    draw = ImageDraw.Draw(swatch)
    lum = 0.299 * mean_rgb[0] + 0.587 * mean_rgb[1] + 0.114 * mean_rgb[2]
    fg = (15, 23, 42) if lum > 140 else (248, 250, 252)
    f_title = _load_font(17)
    f_sub = _load_font(13)
    draw.rectangle([0, 0, 339, 149], outline=(100, 116, 139), width=3)
    draw.text((18, 44), "Mean Image (I_0)", fill=fg, font=f_title)
    draw.text((18, 76), f"Avg RGB = ({mean_rgb[0]}, {mean_rgb[1]}, {mean_rgb[2]})", fill=fg, font=f_sub)
    draw.text((18, 100), "Anh mu dung de khu thien kien ngon ngu", fill=fg, font=f_sub)
    return swatch, mean_rgb


def _softmax_pct(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    m = max(values)
    exps = [math.exp(max(-40.0, float(v) - m)) for v in values]
    total = sum(exps) or 1.0
    return [100.0 * e / total for e in exps]


def compute_stage2_debias_data(rec: dict) -> pd.DataFrame:
    """Compute Raw Visual Prob, Mean Image Prior, and Debiased Surviving Prob for Stage 2."""
    diag = rec.get("diagnostics") or {}
    cands = list(rec.get("candidates") or [])
    if not cands:
        return pd.DataFrame()

    n = len(cands)
    tok_lens = [max(1, int(x)) for x in (diag.get("token_lengths") or [4] * n)]
    log_ev = [float(x) for x in (diag.get("log_ev_grounded") or [0.0] * n)]
    i_empty = [float(x) for x in (diag.get("i_empty_scores_grounded") or [0.0] * n)]
    i_empty_tok = [i_empty[i] / tok_lens[i] if i < len(i_empty) else 0.0 for i in range(n)]

    ev_scores = diag.get("evidence_scores")
    if ev_scores and len(ev_scores) == n:
        debiased_raw = [float(x) for x in ev_scores]
    else:
        pmi = list(diag.get("pmi_tok_grounded") or [0.0] * n)
        debiased_raw = [
            log_ev[i] - math.log1p(math.exp(-max(-20.0, min(20.0, float(pmi[i])))))
            for i in range(n)
        ]

    raw_pct = _softmax_pct(log_ev)
    mean_pct = _softmax_pct(i_empty_tok)
    deb_pct = _softmax_pct(debiased_raw)
    pred_norm = str(rec.get("pred_answer", "")).strip().lower()

    rows = []
    for i, cand in enumerate(cands):
        rows.append(
            {
                "cand": cand,
                "raw_pct": raw_pct[i],
                "mean_pct": mean_pct[i],
                "deb_pct": deb_pct[i],
                "is_winner": cand.strip().lower() == pred_norm,
            }
        )
    return pd.DataFrame(rows).sort_values(by=["deb_pct", "raw_pct"], ascending=[True, True]).reset_index(drop=True)


def make_visual_cd_chart(df_cd: pd.DataFrame) -> go.Figure:
    """3-panel Stage 2 chart: Raw Hypotheses Prob vs Mean Image Prior vs Surviving After Debiasing."""
    if df_cd.empty:
        return go.Figure()

    fig = make_subplots(
        rows=1,
        cols=3,
        shared_yaxes=True,
        horizontal_spacing=0.07,
        subplot_titles=(
            "1. Raw Hypotheses (V₀+V_crop)",
            "2. Mean Image Prior (I_∅)",
            "3. Sau khử → Đáp án còn lại",
        ),
    )

    deb_colors = [
        "#267358" if (row["is_winner"] or row["deb_pct"] >= 25.0) else "#CBD5E1"
        for _, row in df_cd.iterrows()
    ]
    deb_labels = [
        f"{row['deb_pct']:.1f}% ✓" if row["is_winner"] else f"{row['deb_pct']:.1f}%"
        for _, row in df_cd.iterrows()
    ]

    fig.add_trace(
        go.Bar(
            y=df_cd["cand"],
            x=df_cd["raw_pct"],
            orientation="h",
            marker_color="#2E6295",
            text=[f"{v:.1f}%" for v in df_cd["raw_pct"]],
            textposition="outside",
            cliponaxis=False,
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            y=df_cd["cand"],
            x=df_cd["mean_pct"],
            orientation="h",
            marker_color="#B84A39",
            text=[f"{v:.1f}%" for v in df_cd["mean_pct"]],
            textposition="outside",
            cliponaxis=False,
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Bar(
            y=df_cd["cand"],
            x=df_cd["deb_pct"],
            orientation="h",
            marker_color=deb_colors,
            text=deb_labels,
            textposition="outside",
            cliponaxis=False,
            showlegend=False,
        ),
        row=1,
        col=3,
    )

    height = max(235, 58 * len(df_cd) + 85)
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=55, t=42, b=24),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(size=13, color="#1E293B"),
    )
    for col_idx in (1, 2, 3):
        fig.update_xaxes(range=[0, 126], ticksuffix="%", gridcolor="#E2E8F0", zerolinecolor="#CBD5E1", row=1, col=col_idx)
    fig.update_yaxes(automargin=True, row=1, col=1)
    return fig


def make_zoom_confidence_chart(delta_cf_h0: float, gate_active: bool, h0_tok_len: int = 5) -> go.Figure:
    """2-bar vertical chart visualizing Zoom Confidence Check (Keep Zoom vs Remove Zoom)."""
    denom = max(1, int(h0_tok_len))
    drop_per_tok = float(delta_cf_h0) / denom
    masked_pct = min(115.0, max(4.0, 100.0 * math.exp(-drop_per_tok)))
    decision = "KEEP ZOOM" if gate_active else "REMOVE ZOOM"
    mask_color = "#B84A39" if gate_active else "#2E6295"

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=["Ảnh gốc V₀", "Che ROI (V₀ \\ R̃₁)"],
            y=[100.0, masked_pct],
            marker_color=["#267358" if gate_active else "#2E6295", mask_color],
            text=["100%", f"{masked_pct:.1f}%"],
            textposition="outside",
            cliponaxis=False,
            width=[0.46, 0.46],
            showlegend=False,
        )
    )
    fig.add_hline(y=100.0, line_dash="dot", line_color="#94A3B8")
    fig.update_layout(
        height=245,
        margin=dict(l=14, r=14, t=42, b=24),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        title=dict(
            text=f"Zoom Check: Δ_CF = {delta_cf_h0:+.2f} → {decision}",
            font=dict(size=14, color="#1B5E47" if gate_active else "#92400E"),
        ),
        yaxis=dict(title="Độ tự tin h₀ (%)", range=[0, 132], gridcolor="#E2E8F0"),
        xaxis=dict(title=""),
        font=dict(size=12, color="#1E293B"),
    )
    return fig


def make_consensus_chart(candidates: Sequence[str], consensus_scores: Sequence[float], pred_answer: str) -> go.Figure:
    """Clean Output Consensus horizontal bar chart without internal statistical jargon."""
    if not candidates:
        return go.Figure()

    pred_norm = str(pred_answer).strip().lower()
    df = pd.DataFrame(
        {
            "cand": list(candidates),
            "score": [float(consensus_scores[i]) if i < len(consensus_scores) else 0.0 for i in range(len(candidates))],
            "is_winner": [c.strip().lower() == pred_norm for c in candidates],
        }
    ).sort_values(by=["score", "is_winner"], ascending=[True, True])

    colors = ["#267358" if w else "#CBD5E1" for w in df["is_winner"]]
    labels = [f"{s:.2f} ✓" if w else f"{s:.2f}" for s, w in zip(df["score"], df["is_winner"])]

    fig = go.Figure(
        go.Bar(
            y=df["cand"],
            x=df["score"],
            orientation="h",
            marker_color=colors,
            text=labels,
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(
        height=max(220, 56 * len(df) + 70),
        margin=dict(l=12, r=55, t=38, b=22),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        title=dict(text="Điểm đồng thuận cuối cùng (Output Consensus)", font=dict(size=14, color="#1E293B")),
        xaxis=dict(title="Mức đồng thuận (0 → 1)", range=[0, 1.24], gridcolor="#E2E8F0", zerolinecolor="#CBD5E1"),
        yaxis=dict(title="", automargin=True),
        font=dict(size=13, color="#1E293B"),
    )
    return fig


def make_benchmark_plotly(bench_rows: Iterable[dict], mode: str = "F1 & Composite") -> go.Figure:
    """Build an interactive horizontal grouped bar chart across all 14 benchmark rows."""
    df = pd.DataFrame(list(bench_rows))
    if mode == "F1 & Composite":
        m1, m1_label = "f1", "Token F1 (%)"
        m2, m2_label = "comp", "Composite (%)"
        c1_norm, c2_norm = "#4E79A7", "#A0CBE8"
        c1_hi, c2_hi = "#267358", "#68B59B"
    else:
        m1, m1_label = "em", "Exact Match (%)"
        m2, m2_label = "anls", "ANLS (%)"
        c1_norm, c2_norm = "#D97706", "#FCD34D"
        c1_hi, c2_hi = "#267358", "#68B59B"

    df = df.sort_values(by=[m1, m2], ascending=[True, True]).reset_index(drop=True)
    is_fp = df["method"].str.contains("FoveaProof")
    colors_1 = [c1_hi if flag else c1_norm for flag in is_fp]
    colors_2 = [c2_hi if flag else c2_norm for flag in is_fp]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=df["method"],
            x=df[m1],
            name=m1_label,
            orientation="h",
            marker_color=colors_1,
            text=[f"{v:.2f}%" for v in df[m1]],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.add_trace(
        go.Bar(
            y=df["method"],
            x=df[m2],
            name=m2_label,
            orientation="h",
            marker_color=colors_2,
            text=[f"{v:.2f}%" for v in df[m2]],
            textposition="outside",
            cliponaxis=False,
        )
    )
    max_x = float(max(df[m1].max(), df[m2].max()))
    fig.update_layout(
        barmode="group",
        height=490,
        margin=dict(l=16, r=70, t=42, b=30),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
        xaxis=dict(title="Điểm số (%) trên FULL_1222 (verified_all_answers)", range=[0, min(100.0, max_x * 1.18)], gridcolor="#E2E8F0"),
        yaxis=dict(title="", automargin=True),
        font=dict(size=13, color="#1E293B"),
    )
    return fig
