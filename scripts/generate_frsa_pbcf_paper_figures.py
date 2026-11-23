# -*- coding: utf-8 -*-
"""
Generate 8 publication-grade, large-font (>=11 pt) Vietnamese figures (300 DPI)
for the FRSA-PBCF paper:
  1. fig1_architecture_pipeline.png    (Visual-first CVPR flow + flat-vector icons + mini histograms)
  2. fig2_lexical_alignment_sim.png    (Sec 3.1-3.2 simulation: query centering, Bregman vector shift, P_opt vs P_lex)
  3. fig3_foveation_mechanics.png      (Sec 3.3-3.4 simulation: Poisson-Bregman contour + 1-tile vs 3-tile banner)
  4. fig4_contrastive_decoding_sim.png (Sec 3.5 simulation: t=1 preamble suppression & t>=2 plausibility floor)
  5. fig5_dataset_samples.png          (Sec 4.1 showcase: 6 diverse real samples from 400 verified images)
  6. fig6_benchmark_and_ablation.png   (Sec 4.2-4.3: overall bar comparison + ablation LINE chart)
  7. fig7_qtypes_and_errors.png        (Sec 4.4: 5 question types & outcome shifts)
  8. fig8_qualitative_examples.png     (Sec 4.5: spacious 2x3 large-font qualitative gallery)
"""

import json
import os
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import ConnectionPatch, FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image, ImageOps

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "Tahoma", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300

NAVY = "#1E3A5F"
TEAL = "#0F766E"
TEAL_FILL = "#CCFBF1"
TEAL_BG = "#F0FDFA"
CORAL = "#DC2626"
CORAL_BG = "#FEF2F2"
BLUE = "#2563EB"
BLUE_FILL = "#DBEAFE"
BLUE_BG = "#EFF6FF"
AMBER = "#D97706"
AMBER_FILL = "#FEF3C7"
SLATE = "#475569"
SLATE_BG = "#F8FAFC"
GRAY_TOK = "#94A3B8"
DARK = "#0F172A"
BORDER = "#CBD5E1"

ICON_DIR = r"C:\Users\Admin\.gemini\antigravity\brain\dafc6cc9-2365-441b-af4a-a99dfe867834\scratch\icons"


def _load_rgb(img_dir: str, filename: str) -> Image.Image:
    im = Image.open(os.path.join(img_dir, filename))
    return ImageOps.exif_transpose(im).convert("RGB")


def _load_icon(name: str) -> Image.Image:
    return Image.open(os.path.join(ICON_DIR, name)).convert("RGBA")


def _crop_with_pad(
    im: Image.Image, bbox: Tuple[int, int, int, int], pad_frac: float = 0.25, min_pad: int = 12
) -> Image.Image:
    w, h = im.size
    x1, y1, x2, y2 = bbox
    bw, bh = max(2, x2 - x1), max(2, y2 - y1)
    if bw / max(1, bh) > 4.0:
        px = min(30, max(10, int(round(bw * 0.05))))
        py = max(min_pad, int(round(bh * 0.45)))
    else:
        px = max(min_pad, int(round(bw * pad_frac)))
        py = max(min_pad, int(round(bh * pad_frac)))
    cx1 = max(0, x1 - px)
    cy1 = max(0, y1 - py)
    cx2 = min(w, x2 + px)
    cy2 = min(h, y2 + py)
    return im.crop((cx1, cy1, cx2, cy2))


def _place_img(
    fig,
    ax_parent,
    rect_data: Tuple[float, float, float, float],
    pil_img: Image.Image,
    border_color: str = BORDER,
    lw: float = 1.4,
    grid_n: int = 0,
    heatmap_spots: List[Tuple[float, float, float, float, float]] = None,
    draw_bbox: Tuple[int, int, int, int] = None,
    transparent: bool = False,
):
    """Place a PIL image inside data coordinates (x, y, w, h) of ax_parent."""
    x, y, w, h = rect_data
    p0 = fig.transFigure.inverted().transform(ax_parent.transData.transform((x, y)))
    p1 = fig.transFigure.inverted().transform(ax_parent.transData.transform((x + w, y + h)))
    sub_ax = fig.add_axes([p0[0], p0[1], p1[0] - p0[0], p1[1] - p0[1]], zorder=4)
    arr = np.asarray(pil_img)
    sub_ax.imshow(arr)
    ih, iw = arr.shape[:2]

    if grid_n > 0:
        for gx in np.linspace(0, iw, grid_n + 1)[1:-1]:
            sub_ax.axvline(gx, color="white", alpha=0.50, linewidth=0.7)
        for gy in np.linspace(0, ih, grid_n + 1)[1:-1]:
            sub_ax.axhline(gy, color="white", alpha=0.50, linewidth=0.7)

    if heatmap_spots is not None:
        yy, xx = np.mgrid[0:ih, 0:iw]
        hmap = np.zeros((ih, iw), dtype=np.float32)
        for cx, cy, sx, sy, weight in heatmap_spots:
            hmap += weight * np.exp(-(((xx - cx) ** 2) / (2.0 * sx ** 2) + ((yy - cy) ** 2) / (2.0 * sy ** 2)))
        hmap = np.clip(hmap, 0.0, 1.0)
        sub_ax.imshow(hmap, cmap="turbo", alpha=0.58 * hmap)

    if draw_bbox is not None:
        bx1, by1, bx2, by2 = draw_bbox
        pad = max(4, int(round(min(iw, ih) * 0.008)))
        rect = mpatches.Rectangle(
            (bx1 - pad, by1 - pad),
            (bx2 - bx1) + 2 * pad,
            (by2 - by1) + 2 * pad,
            linewidth=2.4,
            edgecolor=CORAL,
            facecolor="none",
        )
        sub_ax.add_patch(rect)

    sub_ax.set_xticks([])
    sub_ax.set_yticks([])
    if transparent:
        sub_ax.patch.set_alpha(0.0)
        for sp in sub_ax.spines.values():
            sp.set_visible(False)
    else:
        for sp in sub_ax.spines.values():
            sp.set_edgecolor(border_color)
            sp.set_linewidth(lw)
    return sub_ax


def _token_strip(ax, x: float, y: float, segments: List[Tuple[int, str]], sq: float = 0.0115, gap: float = 0.0025):
    """Draw colored horizontal token squares [blue | teal | gold] cleanly (ViCrop/FOCUS style)."""
    cur_x = x
    total_w = 0.0
    for n_sq, color in segments:
        for _ in range(n_sq):
            r = FancyBboxPatch(
                (cur_x, y), sq, sq * 1.45,
                boxstyle="round,pad=0.0005,rounding_size=0.002",
                facecolor=color, edgecolor="white", linewidth=0.7, zorder=4,
            )
            ax.add_patch(r)
            cur_x += sq + gap
            total_w += sq + gap
        cur_x += gap * 1.6
        total_w += gap * 1.6
    return cur_x - gap * 1.6


def _mini_hist(ax, x: float, y: float, w: float, h: float, vals: List[float], colors: List[str], labels: List[str], title: str):
    """Draw clean mini probability bar chart (ASCD Fig. 2 style)."""
    bg = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.004,rounding_size=0.01",
        facecolor="white", edgecolor=BORDER, linewidth=1.1, zorder=3,
    )
    ax.add_patch(bg)
    ax.text(x + w / 2.0, y + h - 0.022, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color=DARK, zorder=5)
    # Baseline
    by = y + 0.042
    max_bh = h - 0.082
    ax.plot([x + 0.008, x + w - 0.008], [by, by], color=SLATE, linewidth=0.9, zorder=4)
    n = len(vals)
    bw = (w - 0.024) / (n * 1.45)
    step = (w - 0.020) / n
    for i, (v, col, lbl) in enumerate(zip(vals, colors, labels)):
        bx = x + 0.014 + i * step
        bh = max(0.006, v * max_bh)
        bar = mpatches.Rectangle((bx, by), bw, bh, facecolor=col, edgecolor="none", zorder=5)
        ax.add_patch(bar)
        ax.text(bx + bw / 2.0, by - 0.020, lbl, ha="center", va="center", fontsize=9.5, fontweight="bold" if col in (TEAL, BLUE) else "normal", color=DARK, zorder=5)


def _arrow(ax, x1, y1, x2, y2, color=SLATE, lw=1.8, ls="-"):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=6.5,head_width=3.6",
        color=color, linewidth=lw, linestyle=ls, zorder=6,
    )
    ax.add_patch(arr)


# ==============================================================================
# FIGURE 1: Visual-First Paper Pipeline Diagram (with Icons + Token Strips + Histograms)
# ==============================================================================
def generate_fig1_architecture(img_dir: str, out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(18.5, 6.8))
    fig.patch.set_facecolor("white")
    ax.set_position([0.01, 0.02, 0.98, 0.96])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    im_1671 = _load_rgb(img_dir, "1671.jpg")
    bbox_312 = (833, 604, 871, 624)
    crop_312 = _crop_with_pad(im_1671, bbox_312, pad_frac=0.95, min_pad=24)

    ic_vis = _load_icon("icon_vision_encoder.png")
    ic_llm = _load_icon("icon_llm_decoder.png")
    ic_zoom = _load_icon("icon_zoom_lens.png")
    ic_user = _load_icon("icon_user_query.png")

    ax.text(0.5, 0.958, "Kiến trúc Tổng quan Phương pháp FRSA-PBCF", ha="center", va="center", fontsize=15.5, fontweight="bold", color=DARK)

    # Three spacious stage headers (clean top bars, NO clutter walls)
    stage_zones = [
        (0.012, 0.05, 0.270, 0.85, SLATE_BG, BORDER, "(I) Mã hóa Toàn cục & Truy vấn Lớp-0"),
        (0.295, 0.05, 0.340, 0.85, TEAL_BG, "#99F6E4", "(II) Định vị Từ vựng & Phóng đại Cục bộ"),
        (0.648, 0.05, 0.340, 0.85, BLUE_BG, "#BFDBFE", "(III) Giải mã Tương phản Hai luồng"),
    ]
    for sx, sy, sw, sh, bg, ec, title in stage_zones:
        panel = FancyBboxPatch((sx, sy), sw, sh, boxstyle="round,pad=0.006,rounding_size=0.014", facecolor=bg, edgecolor=ec, linewidth=1.3, zorder=1)
        ax.add_patch(panel)
        ax.text(sx + sw / 2.0, sy + sh - 0.038, title, ha="center", va="center", fontsize=12.0, fontweight="bold", color=NAVY, zorder=2)

    # --- STAGE I: Two straight horizontal tracks ---
    # Top track: Image -> Vision Encoder Icon -> Blue Token Strip
    _place_img(fig, ax, (0.022, 0.56, 0.095, 0.24), im_1671, border_color=SLATE, lw=1.2)
    ax.text(0.0695, 0.525, "Ảnh cảnh gốc", ha="center", va="center", fontsize=11.0, fontweight="bold", color=DARK)
    _arrow(ax, 0.119, 0.68, 0.140, 0.68, color=NAVY)
    _place_img(fig, ax, (0.142, 0.60, 0.052, 0.16), ic_vis, transparent=True)
    ax.text(0.168, 0.555, "Mã hóa\nthị giác", ha="center", va="center", fontsize=10.5, fontweight="bold", color=NAVY)
    _arrow(ax, 0.196, 0.68, 0.212, 0.68, color=BLUE)
    _token_strip(ax, 0.214, 0.665, [(4, BLUE)], sq=0.011, gap=0.0025)
    ax.text(0.242, 0.615, "Đặc trưng\ntoàn ảnh", ha="center", va="center", fontsize=10.5, fontweight="bold", color=BLUE)

    # Bottom track: User Query Icon + Question -> Gold Token Strip
    _place_img(fig, ax, (0.024, 0.21, 0.056, 0.17), ic_user, transparent=True)
    q_box = FancyBboxPatch((0.084, 0.205), 0.105, 0.16, boxstyle="round,pad=0.005,rounding_size=0.012", facecolor="white", edgecolor=AMBER, linewidth=1.3, zorder=3)
    ax.add_patch(q_box)
    ax.text(0.1365, 0.285, "\"Petmart có\nsố nhà mấy?\"", ha="center", va="center", fontsize=11.0, fontweight="bold", color=DARK, zorder=5)
    _arrow(ax, 0.191, 0.285, 0.212, 0.285, color=AMBER)
    _token_strip(ax, 0.214, 0.270, [(3, AMBER)], sq=0.011, gap=0.0025)
    ax.text(0.240, 0.220, "Truy vấn\nLớp-0", ha="center", va="center", fontsize=10.5, fontweight="bold", color=AMBER)

    # --- STAGE II: Attention Map + Dashed Zoom Frustum -> Magnified Crop + Token Concat ---
    # Similarity node merging Blue + Gold strips
    sim_circ = mpatches.Circle((0.322, 0.615), 0.021, facecolor="white", edgecolor=TEAL, linewidth=1.8, zorder=4)
    ax.add_patch(sim_circ)
    ax.text(0.322, 0.615, r"$\langle\cdot,\cdot\rangle$", ha="center", va="center", fontsize=11.5, fontweight="bold", color=TEAL, zorder=5)
    _arrow(ax, 0.270, 0.678, 0.300, 0.625, color=BLUE)
    _arrow(ax, 0.258, 0.285, 0.312, 0.594, color=AMBER)

    # Real heatmap image + red target box
    hm_spots = [(852, 614, 48, 42, 1.0), (580, 340, 140, 55, 0.25)]
    hm_ax = _place_img(fig, ax, (0.354, 0.49, 0.118, 0.30), im_1671, border_color=TEAL, lw=1.6, heatmap_spots=hm_spots, draw_bbox=bbox_312)
    _arrow(ax, 0.344, 0.615, 0.352, 0.615, color=TEAL)
    ax.text(0.413, 0.445, "Chú ý từ vựng &\nChọn vùng tối ưu", ha="center", va="center", fontsize=10.8, fontweight="bold", color=TEAL)

    # Real zoomed crop "312" + Zoom Lens icon + Dashed zoom frustum lines (ViCrop style!)
    zoom_ax = _place_img(fig, ax, (0.506, 0.515, 0.088, 0.25), crop_312, border_color=CORAL, lw=2.2)
    _place_img(fig, ax, (0.568, 0.71, 0.036, 0.105), ic_zoom, transparent=True)
    ax.text(0.550, 0.470, "Vùng phóng đại\n(\"312\")", ha="center", va="center", fontsize=10.8, fontweight="bold", color=CORAL)

    # Dashed frustum lines expanding from red bbox in hm_ax to corners of zoom_ax
    for (src_pt, dst_pt) in [((871, 604), (0, 0)), ((871, 624), (0, crop_312.size[1] - 1))]:
        con = ConnectionPatch(
            xyA=src_pt, coordsA=hm_ax.transData,
            xyB=dst_pt, coordsB=zoom_ax.transData,
            color=CORAL, linewidth=1.6, linestyle="--", zorder=7,
        )
        fig.add_artist(con)

    # Small vision encoder for crop -> Teal tokens -> Concatenated strip at bottom of Stage II
    _arrow(ax, 0.550, 0.435, 0.550, 0.365, color=TEAL)
    _place_img(fig, ax, (0.525, 0.255, 0.050, 0.115), ic_vis, transparent=True)
    _arrow(ax, 0.523, 0.310, 0.488, 0.240, color=TEAL)

    # Concatenated token strip box
    cat_box = FancyBboxPatch((0.320, 0.125), 0.265, 0.110, boxstyle="round,pad=0.004,rounding_size=0.01", facecolor="white", edgecolor=NAVY, linewidth=1.3, zorder=3)
    ax.add_patch(cat_box)
    _token_strip(ax, 0.332, 0.190, [(4, BLUE), (3, TEAL), (3, AMBER)], sq=0.0115, gap=0.0028)
    ax.text(0.4525, 0.150, "Ghép nối: Toàn ảnh + Phóng đại + Câu hỏi", ha="center", va="center", fontsize=10.5, fontweight="bold", color=NAVY, zorder=5)

    # --- STAGE III: Two parallel contrastive streams -> Mini Histograms -> "-" -> Final Peak ---
    # Top track: Positive stream
    _token_strip(ax, 0.660, 0.720, [(4, BLUE), (2, TEAL), (2, AMBER)], sq=0.0095, gap=0.002)
    ax.text(0.715, 0.675, "Luồng có ảnh", ha="center", va="center", fontsize=10.8, fontweight="bold", color=BLUE)
    _arrow(ax, 0.758, 0.728, 0.773, 0.728, color=BLUE)
    _place_img(fig, ax, (0.774, 0.640, 0.045, 0.175), ic_llm, transparent=True)
    _arrow(ax, 0.821, 0.728, 0.836, 0.728, color=BLUE)
    _mini_hist(ax, 0.838, 0.625, 0.075, 0.195, [0.80, 0.58, 0.22], [BLUE, GRAY_TOK, GRAY_TOK], ["312", "Cửa", "Là"], "Phân bố có ảnh")

    # Bottom track: Flat reference stream
    _token_strip(ax, 0.660, 0.240, [(6, GRAY_TOK), (2, AMBER)], sq=0.0095, gap=0.002)
    ax.text(0.715, 0.195, "Tham chiếu phẳng", ha="center", va="center", fontsize=10.8, fontweight="bold", color=SLATE)
    _arrow(ax, 0.758, 0.248, 0.773, 0.248, color=SLATE)
    _place_img(fig, ax, (0.774, 0.160, 0.045, 0.175), ic_llm, transparent=True)
    _arrow(ax, 0.821, 0.248, 0.836, 0.248, color=SLATE)
    _mini_hist(ax, 0.838, 0.145, 0.075, 0.195, [0.12, 0.85, 0.45], [GRAY_TOK, GRAY_TOK, GRAY_TOK], ["312", "Cửa", "Là"], "Phân bố mù ảnh")

    # Arrow from Concat box in Stage II into Stage III
    _arrow(ax, 0.587, 0.180, 0.656, 0.710, color=BLUE)
    _arrow(ax, 0.587, 0.180, 0.656, 0.250, color=SLATE)

    # Contrastive subtraction "-" -> Final sharpened peak -> Answer badge "312"
    sub_circ = mpatches.Circle((0.8755, 0.485), 0.022, facecolor=AMBER_FILL, edgecolor=AMBER, linewidth=1.8, zorder=5)
    ax.add_patch(sub_circ)
    ax.text(0.8755, 0.485, "−", ha="center", va="center", fontsize=18, fontweight="bold", color=AMBER, zorder=6)
    _arrow(ax, 0.8755, 0.623, 0.8755, 0.510, color=BLUE)
    _arrow(ax, 0.8755, 0.342, 0.8755, 0.460, color=SLATE)

    _arrow(ax, 0.899, 0.485, 0.918, 0.485, color=TEAL, lw=2.0)
    _mini_hist(ax, 0.920, 0.375, 0.062, 0.220, [0.95, 0.08, 0.05], [TEAL, GRAY_TOK, GRAY_TOK], ["312", "Cửa", "Là"], "Khử thiên kiến")
    _arrow(ax, 0.951, 0.372, 0.951, 0.295, color=TEAL, lw=2.0)

    ans_box = FancyBboxPatch((0.920, 0.175), 0.062, 0.115, boxstyle="round,pad=0.005,rounding_size=0.012", facecolor=TEAL_FILL, edgecolor=TEAL, linewidth=2.2, zorder=4)
    ax.add_patch(ans_box)
    ax.text(0.951, 0.232, "Đáp án:\n\"312\"", ha="center", va="center", fontsize=12.0, fontweight="bold", color=DARK, zorder=6)

    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18, facecolor="white")
    plt.close(fig)


# ==============================================================================
# FIGURE 2: Simulation of Sec 3.1-3.2 (Grid + Prompt Centering + Bregman + P_opt vs P_lex)
# ==============================================================================
def generate_fig2_lexical_sim(img_dir: str, out_path: str) -> None:
    fig = plt.figure(figsize=(17.0, 6.2))
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.0, 1.15], wspace=0.22)

    im_77 = _load_rgb(img_dir, "77.jpg")  # 1280x960; address bbox [431, 474, 662, 506]
    bbox_addr = (431, 474, 662, 506)

    # Panel (a): Spatial Grid & Prompt-Centered Query Embedding
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_xlim(0, 10)
    ax_a.set_ylim(0, 10)
    ax_a.axis("off")
    ax_a.set_title("(a) Tách lưới đặc trưng & Lọc nền câu lệnh", fontsize=12.5, fontweight="bold", color=DARK, pad=10)

    _place_img(fig, ax_a, (0.4, 3.6, 9.2, 5.8), im_77, border_color=NAVY, lw=1.4, grid_n=10, draw_bbox=bbox_addr)
    ax_a.text(5.0, 3.05, "Lưới đặc trưng không gian $V \\in \\mathbb{R}^{H_g \\times W_g \\times D}$", ha="center", va="center", fontsize=11.0, fontweight="bold", color=NAVY)

    # Visual formula strip for E_Q
    b1 = FancyBboxPatch((0.2, 0.7), 3.1, 1.6, boxstyle="round,pad=0.1,rounding_size=0.2", facecolor=AMBER_FILL, edgecolor=AMBER, lw=1.3)
    b2 = FancyBboxPatch((4.1, 0.7), 2.7, 1.6, boxstyle="round,pad=0.1,rounding_size=0.2", facecolor=SLATE_BG, edgecolor=SLATE, lw=1.3)
    b3 = FancyBboxPatch((7.6, 0.7), 2.2, 1.6, boxstyle="round,pad=0.1,rounding_size=0.2", facecolor=TEAL_FILL, edgecolor=TEAL, lw=1.5)
    for b in (b1, b2, b3):
        ax_a.add_patch(b)
    ax_a.text(1.75, 1.5, "Câu hỏi:\n\"Địa chỉ ở đâu?\"", ha="center", va="center", fontsize=10.5, fontweight="bold", color=DARK)
    ax_a.text(3.7, 1.5, "−", ha="center", va="center", fontsize=16, fontweight="bold", color=SLATE)
    ax_a.text(5.45, 1.5, "Trung bình\ncâu lệnh nền", ha="center", va="center", fontsize=10.5, color=SLATE)
    ax_a.text(7.2, 1.5, "=", ha="center", va="center", fontsize=16, fontweight="bold", color=TEAL)
    ax_a.text(8.7, 1.5, "Truy vấn\nsạch $E_Q$", ha="center", va="center", fontsize=10.8, fontweight="bold", color=TEAL)

    # Panel (b): Geometric Bregman Mean-Centering & Cosine Alignment
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_xlim(-1.15, 1.35)
    ax_b.set_ylim(-0.65, 1.25)
    ax_b.axhline(0, color=BORDER, lw=1.0, zorder=1)
    ax_b.axvline(0, color=BORDER, lw=1.0, zorder=1)

    # Raw cluster far from origin (shared DC background bias)
    raw_pts = np.array([[0.85, 0.75], [0.95, 0.62], [0.68, 0.55], [0.76, 0.88]])
    ax_b.scatter(raw_pts[:, 0], raw_pts[:, 1], c=GRAY_TOK, s=55, alpha=0.7, label="Vector gốc (dính nền chung $\\bar{v}$)", zorder=3)
    v_bar = raw_pts.mean(axis=0)
    ax_b.scatter([v_bar[0]], [v_bar[1]], c=SLATE, marker="X", s=110, zorder=4)
    ax_b.annotate("Trọng tâm $\\bar{v}$", xy=(v_bar[0], v_bar[1]), xytext=(0.72, 0.98), fontsize=10.5, fontweight="bold", color=SLATE, arrowprops=dict(arrowstyle="->", color=SLATE, lw=1.1))

    # Centered unit vectors at origin
    ax_b.annotate("", xy=(0.72, 0.42), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.5", color=AMBER, lw=2.6))
    ax_b.text(0.75, 0.36, "Truy vấn $\\hat{e}_k$", fontsize=11.0, fontweight="bold", color=AMBER)

    ax_b.annotate("", xy=(0.82, 0.24), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.5", color=TEAL, lw=2.6))
    ax_b.text(0.45, 0.03, "Ô chữ mục tiêu $\\hat{v}_u$\n(góc hẹp → điểm cao)", fontsize=10.5, fontweight="bold", color=TEAL, va="top", ha="left")

    ax_b.annotate("", xy=(-0.38, 0.68), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>,head_width=0.32,head_length=0.45", color=CORAL, lw=2.2, ls="--"))
    ax_b.text(-1.08, 0.74, "Ô nền gạch $\\hat{v}_{\\text{nền}}$\n(trực giao → bị loại)", fontsize=10.2, fontweight="bold", color=CORAL)

    # Angle arc between e_k and v_u
    arc = mpatches.Arc((0, 0), 0.55, 0.55, theta1=16, theta2=31, color=TEAL, lw=2.0)
    ax_b.add_patch(arc)
    ax_b.set_title("(b) Tâm hóa Bregman & So khớp hướng", fontsize=12.5, fontweight="bold", color=DARK, pad=10)
    ax_b.set_xlabel("Trục đặc trưng chuẩn hóa 1", fontsize=11.0, color=SLATE)
    ax_b.set_ylabel("Trục đặc trưng chuẩn hóa 2", fontsize=11.0, color=SLATE)
    ax_b.tick_params(labelsize=9.5)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.legend(loc="lower left", fontsize=9.8, framealpha=0.92)

    # Panel (c): Real photo 77.jpg P_opt (brick wall distractor) vs P_lex (exact address line)
    ax_c = fig.add_subplot(gs[0, 2])
    ax_c.set_xlim(0, 10)
    ax_c.set_ylim(0, 10)
    ax_c.axis("off")
    ax_c.set_title("(c) Độ nổi Quang học vs. Từ vựng Lớp-0", fontsize=12.5, fontweight="bold", color=DARK, pad=10)

    # Top: P_opt lights up brick wall + woven lamps
    p_opt_spots = [(185, 760, 160, 125, 1.0), (280, 420, 60, 60, 0.78), (1055, 445, 55, 55, 0.75)]
    _place_img(fig, ax_c, (0.6, 5.45, 8.8, 3.85), im_77, border_color=CORAL, lw=1.8, heatmap_spots=p_opt_spots)
    ax_c.text(5.0, 9.55, "[Loại bỏ] Độ nổi quang học $P_{\\mathrm{opt}}$: Nhiễu tường gạch & đèn", ha="center", va="center", fontsize=10.8, fontweight="bold", color=CORAL)

    # Bottom: P_lex focuses sharply on "24 ĐƯỜNG 52, P. AN PHÚ, Q2"
    p_lex_spots = [(545, 490, 130, 32, 1.0)]
    _place_img(fig, ax_c, (0.6, 0.55, 8.8, 3.85), im_77, border_color=TEAL, lw=2.0, heatmap_spots=p_lex_spots, draw_bbox=bbox_addr)
    ax_c.text(5.0, 4.68, "[FRSA-PBCF] Từ vựng Lớp-0 $P_{\\mathrm{lex}}$: Khóa đúng dòng địa chỉ", ha="center", va="center", fontsize=10.8, fontweight="bold", color=TEAL)

    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18, facecolor="white")
    plt.close(fig)


# ==============================================================================
# FIGURE 3: Sec 3.3-3.4 Simulation (Poisson-Bregman Contour + Real 1-tile vs 3-tile)
# ==============================================================================
def generate_fig3_mechanics(img_dir: str, out_path: str) -> None:
    fig = plt.figure(figsize=(16.2, 6.0))
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.25], wspace=0.22)

    ax = fig.add_subplot(gs[0, 0])
    a_vals = np.linspace(0.01, 0.95, 220)
    p_vals = np.linspace(0.01, 0.99, 220)
    AA, PP = np.meshgrid(a_vals, p_vals)
    JJ = np.where((PP > AA) & (AA <= 0.5), PP * np.log(PP / AA) - (PP - AA), np.nan)
    cs = ax.contourf(AA, PP, JJ, levels=np.linspace(0.0, 1.5, 16), cmap="viridis", alpha=0.88)
    ax.contour(AA, PP, JJ, levels=[0.1, 0.3, 0.6, 1.0], colors="white", linewidths=0.9, linestyles="--")
    ax.axvspan(0.5, 0.95, color="#CBD5E1", alpha=0.55)
    ax.fill_between(a_vals, 0, np.minimum(a_vals, 0.99), color="#E2E8F0", alpha=0.65)
    ax.plot([0.01, 0.5], [0.01, 0.5], color=CORAL, lw=2.2, label="Biên $P(R) = A(R)$")
    ax.axvline(0.5, color=CORAL, lw=2.2, ls="--", label="Giới hạn diện tích $A(R) = 0.5$")
    ax.scatter([0.16], [0.78], color=CORAL, s=110, zorder=6, edgecolor="white", linewidth=1.4)
    ax.annotate(
        "Vùng tối ưu $R^*$", xy=(0.16, 0.78), xytext=(0.22, 0.66),
        fontsize=11.0, fontweight="bold", color=DARK,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=CORAL, lw=1.2),
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.4),
    )
    ax.text(0.72, 0.55, "Loại bỏ:\n$A(R) > 0.5$\n(chống cắt quá rộng)", ha="center", va="center", fontsize=10.5, color=SLATE, fontweight="bold")
    ax.text(0.28, 0.14, "Loại bỏ: $P \\leq A$\n(mật độ thấp hơn nền)", ha="center", va="center", fontsize=10.5, color=SLATE)
    cbar = fig.colorbar(cs, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=9.5)
    cbar.set_label("$J_{\\mathrm{Pois}}(R)$", fontsize=11.0, color=SLATE)
    ax.set_title("(a) Không gian Tìm kiếm Phân kỳ Poisson–Bregman", fontsize=12.5, fontweight="bold", color=DARK, pad=10)
    ax.set_xlabel("Tỷ lệ diện tích vùng con $A(R)$", fontsize=11.5, fontweight="bold", color=DARK)
    ax.set_ylabel("Tổng xác suất chú ý $P(R)$", fontsize=11.5, fontweight="bold", color=DARK)
    ax.tick_params(labelsize=10.0)
    ax.set_xlim(0.0, 0.95)
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="upper left", fontsize=10.0, framealpha=0.94)

    # Panel (b)
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_xlim(0.0, 10.0)
    ax2.set_ylim(0.0, 10.0)
    ax2.axis("off")
    ax2.set_title("(b) Cắt Vuông 1 Ô vs. Cắt Đa Ô Khớp Tỷ lệ (Mục 3.4)", fontsize=12.5, fontweight="bold", color=DARK, pad=10)

    im_3591 = _load_rgb(img_dir, "3591.jpg")
    naive_sq = im_3591.crop((377, 133, 1054, 810))
    bx1, by1, bx2, by2 = 365, 730, 1065, 795
    tile_w = (bx2 - bx1) / 3.0
    yc = 0.5 * (by1 + by2)
    half_s = tile_w / 2.0
    sy1 = max(0, int(round(yc - half_s)))
    sy2 = min(810, sy1 + int(round(tile_w)))
    if sy2 == 810:
        sy1 = 810 - int(round(tile_w))
    t1 = im_3591.crop((bx1, sy1, int(bx1 + tile_w), sy2))
    t2 = im_3591.crop((int(bx1 + tile_w), sy1, int(bx1 + 2 * tile_w), sy2))
    t3 = im_3591.crop((int(bx1 + 2 * tile_w), sy1, bx2, sy2))

    ax2.text(0.2, 9.3, "Cắt vuông 1 ô đơn (ép thành 1 khung vuông):", fontsize=11.2, fontweight="bold", color=CORAL)
    _place_img(fig, ax2, (0.3, 5.4, 3.6, 3.5), naive_sq, border_color=CORAL, lw=1.8)
    ax2.text(
        4.2, 7.15,
        "• Dải chữ ngang bị nén nhỏ ở đáy\n• Hơn 80% diện tích ô bị lãng phí\n  vào nền gian hàng không liên quan",
        ha="left", va="center", fontsize=10.8, color=SLATE,
        bbox=dict(boxstyle="round,pad=0.4", facecolor=CORAL_BG, edgecolor=CORAL, lw=1.0),
    )

    ax2.plot([0.2, 9.8], [4.95, 4.95], color=BORDER, lw=1.4, ls=":")

    ax2.text(0.2, 4.35, "Cắt đa ô khớp tỷ lệ (chia 3 ô vuông liên tiếp):", fontsize=11.2, fontweight="bold", color=TEAL)
    _place_img(fig, ax2, (0.3, 1.3, 2.35, 2.35), t1, border_color=TEAL, lw=1.8)
    _place_img(fig, ax2, (2.8, 1.3, 2.35, 2.35), t2, border_color=TEAL, lw=1.8)
    _place_img(fig, ax2, (5.3, 1.3, 2.35, 2.35), t3, border_color=TEAL, lw=1.8)
    ax2.text(1.47, 0.72, "Ô 1", ha="center", va="center", fontsize=10.8, fontweight="bold", color=TEAL)
    ax2.text(3.97, 0.72, "Ô 2", ha="center", va="center", fontsize=10.8, fontweight="bold", color=TEAL)
    ax2.text(6.47, 0.72, "Ô 3", ha="center", va="center", fontsize=10.8, fontweight="bold", color=TEAL)
    ax2.text(
        7.95, 2.48,
        "Giữ nguyên\ntỷ lệ chữ &\ndấu tiếng Việt\nsắc nét",
        ha="left", va="center", fontsize=10.8, fontweight="bold", color=TEAL,
        bbox=dict(boxstyle="round,pad=0.38", facecolor=TEAL_BG, edgecolor=TEAL, lw=1.0),
    )

    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.2, facecolor="white")
    plt.close(fig)


# ==============================================================================
# FIGURE 4: Simulation of Sec 3.5 (Fisher-Rao Contrastive Decoding Mechanics)
# ==============================================================================
def generate_fig4_contrastive_sim(out_path: str) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 5.8))
    fig.patch.set_facecolor("white")

    # Panel (a): Step t = 1 (High BC_1 -> Preamble suppression)
    toks1 = ["\"Dựa\"", "\"Cửa\"", "\"312\"", "\"Nhà\""]
    p_plus1 = [0.34, 0.28, 0.27, 0.11]
    p_zero1 = [0.42, 0.36, 0.03, 0.19]
    p_final1 = [0.09, 0.07, 0.78, 0.06]

    x1 = np.arange(len(toks1))
    w = 0.25
    ax1.bar(x1 - w, p_plus1, width=w, color=BLUE, alpha=0.88, label="Luồng có ảnh $p_1^+$")
    ax1.bar(x1, p_zero1, width=w, color=GRAY_TOK, alpha=0.85, label="Tham chiếu phẳng $p_1^0$")
    ax1.bar(x1 + w, p_final1, width=w, color=TEAL, alpha=0.95, label="Sau tương phản (FRSA-PBCF)")

    for i in range(len(toks1)):
        ax1.text(x1[i] - w, p_plus1[i] + 0.015, f"{p_plus1[i]:.2f}", ha="center", va="bottom", fontsize=10.0, color=NAVY)
        ax1.text(x1[i], p_zero1[i] + 0.015, f"{p_zero1[i]:.2f}", ha="center", va="bottom", fontsize=10.0, color=SLATE)
        ax1.text(x1[i] + w, p_final1[i] + 0.015, f"{p_final1[i]:.2f}", ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=TEAL if i == 2 else DARK)

    ax1.annotate(
        "Bước $t=1$: $BC_1$ cao do $p_1^+ \\approx p_1^0$\n→ Chặn rào đón \"Dựa / Cửa\", nâng \"312\" lên đỉnh",
        xy=(2 + w, 0.74), xytext=(0.05, 0.56),
        fontsize=10.2, fontweight="bold", color=DARK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=AMBER_FILL, edgecolor=AMBER, lw=1.2),
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.4),
    )
    ax1.set_xticks(x1)
    ax1.set_xticklabels(toks1, fontsize=11.5, fontweight="bold", color=DARK)
    ax1.set_ylabel("Xác suất phân bố mô phỏng", fontsize=11.5, fontweight="bold", color=DARK)
    ax1.set_ylim(0, 1.04)
    ax1.tick_params(labelsize=10.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("(a) Bước $t=1$: Hệ số $BC_1$ cao triệt tiêu rào đón", fontsize=12.5, fontweight="bold", color=DARK, pad=10)
    ax1.legend(loc="upper left", fontsize=10.0, framealpha=0.95)

    # Panel (b): Step t >= 2 (Low BC_t -> Plausibility floor beta_t + prior suppression)
    toks2 = ["\"Việt\"", "\"Nam\"", "\"Taro\"", "\"Anh\"", "\"Khác\""]
    p_plus2 = [0.68, 0.14, 0.10, 0.02, 0.008]
    p_zero2 = [0.04, 0.06, 0.55, 0.18, 0.09]
    p_final2 = [0.89, 0.09, 0.02, 0.0, 0.0]

    x2 = np.arange(len(toks2))
    ax2.bar(x2 - w, p_plus2, width=w, color=BLUE, alpha=0.88, label="Luồng có ảnh $p_t^+$")
    ax2.bar(x2, p_zero2, width=w, color=GRAY_TOK, alpha=0.85, label="Tham chiếu phẳng $p_t^0$")
    ax2.bar(x2 + w, p_final2, width=w, color=TEAL, alpha=0.95, label="Sau tương phản & lọc sàn")

    floor_y = 0.032
    ax2.axhline(floor_y, color=CORAL, linestyle="--", linewidth=1.8, label=r"Ngưỡng sàn $\beta_t\,\max\,p_t^+$")
    for i in range(len(toks2)):
        ax2.text(x2[i] - w, max(p_plus2[i] + 0.015, floor_y + 0.010), f"{p_plus2[i]:.2f}", ha="center", va="bottom", fontsize=10.0, color=NAVY)
        if p_final2[i] > 0:
            ax2.text(x2[i] + w, p_final2[i] + 0.015, f"{p_final2[i]:.2f}", ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=TEAL if i == 0 else DARK)

    ax2.annotate(
        "Dưới sàn $\\beta_t$: bị loại bỏ\n(chống nhiễu đuôi xác suất)",
        xy=(3.5, floor_y), xytext=(2.45, 0.34),
        fontsize=10.5, fontweight="bold", color=CORAL,
        bbox=dict(boxstyle="round,pad=0.32", facecolor=CORAL_BG, edgecolor=CORAL, lw=1.1),
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.4),
    )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(toks2, fontsize=11.5, fontweight="bold", color=DARK)
    ax2.set_ylabel("Xác suất phân bố mô phỏng", fontsize=11.5, fontweight="bold", color=DARK)
    ax2.set_ylim(0, 0.98)
    ax2.tick_params(labelsize=10.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("(b) Bước $t \\geq 2$: Khóa chữ thực thể & Cắt sàn tin cậy $\\beta_t$", fontsize=12.5, fontweight="bold", color=DARK, pad=10)
    ax2.legend(loc="upper right", fontsize=10.0, framealpha=0.94)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.2, facecolor="white")
    plt.close(fig)


# ==============================================================================
# FIGURE 5: Diverse Sample Showcase from the 400 Verified Images (Sec 4.1)
# ==============================================================================
def generate_fig5_dataset_samples(img_dir: str, out_path: str) -> None:
    samples = [
        {
            "file": "77.jpg",
            "bbox": (431, 474, 662, 506),
            "tag": "Chữ nhỏ ban đêm & nền tường gạch",
            "q": "Địa chỉ của quán ở đâu?",
            "gt": "24 đường 52, p. an phú, q2",
            "size_info": "Diện tích: 0.60% ảnh | Cao 11.2 px khi thu về 448",
        },
        {
            "file": "811.jpg",
            "bbox": (1252, 189, 1501, 219),
            "tag": "Nhiều bảng giá cạnh tranh dày đặc",
            "q": "Quầy kế bên quầy cá bán gì?",
            "gt": "đùi ếch tươi",
            "size_info": "Diện tích: 0.39% ảnh | Cao 8.4 px khi thu về 448",
        },
        {
            "file": "296.jpg",
            "bbox": (330, 345, 414, 372),
            "tag": "Ảnh ghép đa khung & băng rôn có dấu",
            "q": "Khách hàng nhận ưu đãi gì?",
            "gt": "giảm giá 20 %",
            "size_info": "Diện tích: 0.42% ảnh | Cao 13.4 px khi thu về 448",
        },
        {
            "file": "38.jpg",
            "bbox": (508, 534, 862, 589),
            "tag": "Dòng số điện thoại mảnh dài dưới bảng",
            "q": "Số điện thoại nơi này là gì?",
            "gt": "( 08 ) 39 142 168",
            "size_info": "Diện tích: 0.83% ảnh | Cao 12.0 px khi thu về 448",
        },
        {
            "file": "126.jpg",
            "bbox": (383, 271, 450, 288),
            "tag": "Phố đông nhiều biển hiệu san sát",
            "q": "Ở đây có những cửa hàng gì?",
            "gt": "in thêu may cờ",
            "size_info": "Diện tích: 0.27% ảnh | Cao 9.5 px khi thu về 448",
        },
        {
            "file": "1117.jpg",
            "bbox": (364, 666, 405, 698),
            "tag": "Biển số xe siêu nhỏ ngoài đường phố",
            "q": "Người đàn ông đi xe biển số nào?",
            "gt": "29 - h1 603 . 65",
            "size_info": "Diện tích: 0.21% ảnh | Cao 17.9 px khi thu về 448",
        },
    ]

    fig = plt.figure(figsize=(15.5, 13.8))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Một số Ảnh Mẫu từ Tập 400 Ảnh Tiếng Việt Đã kiểm chứng (kèm Hộp Đáp án Chuẩn)",
        fontsize=15.0, fontweight="bold", color=DARK, y=0.985,
    )

    cols, rows = 2, 3
    card_w, card_h = 0.465, 0.295
    xs = [0.025, 0.510]
    ys = [0.665, 0.345, 0.025]

    for idx, s in enumerate(samples):
        r, c = idx // cols, idx % cols
        cx, cy = xs[c], ys[r]
        card_ax = fig.add_axes([cx, cy, card_w, card_h])
        card_ax.set_xlim(0, 1)
        card_ax.set_ylim(0, 1)
        card_ax.axis("off")
        card_ax.add_patch(FancyBboxPatch((0.01, 0.01), 0.98, 0.98, boxstyle="round,pad=0.004,rounding_size=0.018", facecolor="white", edgecolor=NAVY, lw=1.4, zorder=1))
        card_ax.add_patch(FancyBboxPatch((0.03, 0.875), 0.94, 0.095, boxstyle="round,pad=0.002,rounding_size=0.012", facecolor=SLATE_BG, edgecolor="none", zorder=2))
        card_ax.text(0.50, 0.922, f"Mẫu {idx + 1}: {s['tag']}", ha="center", va="center", fontsize=11.5, fontweight="bold", color=NAVY, zorder=3)

        im = _load_rgb(img_dir, s["file"])
        crop = _crop_with_pad(im, s["bbox"], pad_frac=0.35, min_pad=14)
        _place_img(fig, card_ax, (0.035, 0.31, 0.52, 0.53), im, border_color=SLATE, lw=1.1, draw_bbox=s["bbox"])
        _place_img(fig, card_ax, (0.585, 0.42, 0.38, 0.36), crop, border_color=CORAL, lw=2.0)
        card_ax.text(0.775, 0.355, "Vùng đáp án chuẩn", ha="center", va="center", fontsize=10.5, fontweight="bold", color=CORAL)

        txt = (
            f"Hỏi: {s['q']}\n"
            f"Đáp án chuẩn: {s['gt']}\n"
            f"{s['size_info']}"
        )
        card_ax.text(0.035, 0.275, txt, ha="left", va="top", fontsize=11.0, color=DARK, linespacing=1.35)

    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18, facecolor="white")
    plt.close(fig)


# ==============================================================================
# FIGURE 6: Benchmark Bar Comparison + Ablation LINE CHART (Sec 4.2-4.3)
# ==============================================================================
def generate_fig6_benchmark_and_ablation(out_path: str) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.2), gridspec_kw={"width_ratios": [1.0, 1.15]})
    fig.patch.set_facecolor("white")

    # Panel (a): Overall benchmark bar chart
    methods = [
        "Mô hình gốc\n(Baseline)",
        "Chỉ Giải mã\nTương phản",
        "FRSA-PBCF\n(Đề xuất)",
    ]
    f1_v = [48.28, 60.19, 64.12]
    sub_v = [36.80, 61.46, 62.19]
    comp_v = [42.54, 60.83, 63.16]
    em_v = [25.37, 31.59, 36.99]

    x = np.arange(len(methods))
    w = 0.19
    for idx, (lbl, vals, col) in enumerate([
        ("Token F1", f1_v, NAVY),
        ("Substring Match", sub_v, TEAL),
        ("Composite (F1+Sub)/2", comp_v, BLUE),
        ("Exact Match", em_v, CORAL),
    ]):
        bars = ax1.bar(x + (idx - 1.5) * w, vals, width=w, label=lbl, color=col, alpha=0.92, edgecolor="white")
        for b_i, (b, v) in enumerate(zip(bars, vals)):
            ax1.text(b.get_x() + b.get_width() / 2.0, v + 0.9, f"{v:.2f}", ha="center", va="bottom", fontsize=10.5, fontweight="bold" if b_i == 2 else "normal", color=DARK, rotation=90)

    ax1.axvspan(1.55, 2.45, color=TEAL_BG, alpha=0.8, zorder=0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, fontsize=11.5, fontweight="bold", color=DARK)
    ax1.set_ylabel("Điểm số (% trên 1,222 câu hỏi)", fontsize=11.5, fontweight="bold", color=DARK)
    ax1.set_ylim(0, 78)
    ax1.tick_params(labelsize=10.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("(a) Hiệu năng Tổng thể trên 400 Ảnh Đã kiểm chứng", fontsize=13.0, fontweight="bold", color=DARK, pad=12)
    ax1.legend(loc="upper left", ncol=2, fontsize=10.0, framealpha=0.95)

    # Panel (b): LINE CHART for Ablation Degradation Trajectory (Full -> Removed components)
    stages = [
        "FRSA-PBCF\n(Đề xuất đầy đủ)",
        "+ Thêm độ nổi\nquang học",
        "− Bỏ chọn vùng\ntối ưu",
        "− Bỏ hoàn toàn\nphóng đại",
        "− Bỏ Từ vựng\nLớp-0",
    ]
    comp_70 = [40.92, 38.06, 37.19, 37.19, 34.50]
    f1_100 = [46.56, 45.58, 44.17, 44.17, 43.73]

    xs = np.arange(len(stages))
    ax2.plot(xs, f1_100, marker="s", markersize=9, linewidth=2.8, color=NAVY, label="Token F1 (100 câu phân tầng)", zorder=5)
    ax2.plot(xs, comp_70, marker="o", markersize=10, linewidth=3.2, color=TEAL, label="Composite (70 câu giữ kín)", zorder=6)

    ax2.axhline(37.19, color=SLATE, linestyle=":", linewidth=1.4, label="Mức tham chiếu không phóng đại (37.19%)")
    ax2.fill_between(xs, 32.0, comp_70, color=TEAL, alpha=0.07)

    # Annotate exact values & drops
    for i, (xv, c70, f100) in enumerate(zip(xs, comp_70, f1_100)):
        ax2.text(xv, f100 + 0.48, f"{f100:.2f}%", ha="center", va="bottom", fontsize=10.8, fontweight="bold" if i == 0 else "normal", color=NAVY)
        drop_txt = f"{c70:.2f}%" if i == 0 else f"{c70:.2f}%\n({c70 - comp_70[0]:+.2f})"
        if i == 1:
            ax2.text(xv, c70 + 0.45, drop_txt, ha="center", va="bottom", fontsize=10.8, fontweight="semibold", color=DARK)
        else:
            dy = -0.75 if i == 4 else -0.70
            ax2.text(xv, c70 + dy, drop_txt, ha="center", va="top", fontsize=10.8, fontweight="bold" if i in (0, 4) else "semibold", color=CORAL if i == 4 else (TEAL if i == 0 else DARK))

    # Emphasize steepest drop (most important component)
    ax2.scatter([4], [34.50], color=CORAL, s=160, zorder=8, edgecolor="white", linewidth=1.5)
    ax2.annotate(
        "Quan trọng nhất: Bỏ Từ vựng Lớp-0\nlàm Composite sụt mạnh nhất (-6.42 pp)",
        xy=(4, 34.50), xytext=(1.75, 33.0),
        fontsize=10.5, fontweight="bold", color=CORAL,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=CORAL_BG, edgecolor=CORAL, lw=1.2),
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.6),
        zorder=9,
    )

    ax2.set_xticks(xs)
    ax2.set_xticklabels(stages, fontsize=10.5, fontweight="semibold", color=DARK)
    ax2.set_ylabel("Điểm số đánh giá cắt bỏ (%)", fontsize=11.5, fontweight="bold", color=DARK)
    ax2.set_ylim(31.5, 49.5)
    ax2.tick_params(labelsize=10.5)
    ax2.grid(True, linestyle="--", alpha=0.38)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("(b) Biểu đồ Đường Nghiên cứu Cắt bỏ Thành phần", fontsize=13.0, fontweight="bold", color=DARK, pad=12)
    ax2.legend(loc="upper right", fontsize=10.0, framealpha=0.95)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.2, facecolor="white")
    plt.close(fig)


# ==============================================================================
# FIGURE 7: Per-Question-Type & Error Taxonomy Shift (Large Fonts >= 11 pt)
# ==============================================================================
def generate_fig7_qtypes_and_errors(stats: dict, out_path: str) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.0))
    fig.patch.set_facecolor("white")

    qt_order = ["where", "what_name", "number_count", "other", "which_who"]
    qt_labels = {
        "where": "Địa điểm / Ở đâu\n(78 câu)",
        "what_name": "Tên gọi / Cái gì\n(341 câu)",
        "number_count": "Số đếm / Số lượng\n(114 câu)",
        "other": "Câu hỏi khác\n(369 câu)",
        "which_who": "Lựa chọn / Ai\n(320 câu)",
    }
    ig_qt = stats["per_question_type_ig_vfed"]
    fr_qt = stats["per_question_type_frsa_pbcf"]

    y = np.arange(len(qt_order))[::-1]
    h = 0.35
    ig_vals = [ig_qt[k]["f1"] for k in qt_order]
    fr_vals = [fr_qt[k]["f1"] for k in qt_order]

    ax1.barh(y + h / 2, ig_vals, height=h, color=SLATE, alpha=0.75, label="Chỉ giải mã tương phản")
    ax1.barh(y - h / 2, fr_vals, height=h, color=TEAL, alpha=0.95, label="FRSA-PBCF (Đề xuất)")
    for yi, igv, frv in zip(y, ig_vals, fr_vals):
        ax1.text(igv + 0.5, yi + h / 2, f"{igv:.2f}%", va="center", ha="left", fontsize=10.5, color=SLATE)
        ax1.text(frv + 0.5, yi - h / 2, f"{frv:.2f}% (+{frv - igv:.2f} pp)", va="center", ha="left", fontsize=10.8, fontweight="bold", color=TEAL)

    ax1.set_yticks(y)
    ax1.set_yticklabels([qt_labels[k] for k in qt_order], fontsize=11.0, fontweight="semibold", color=DARK)
    ax1.set_xlabel("Token F1 (%)", fontsize=11.5, fontweight="bold", color=DARK)
    ax1.set_xlim(45, 86)
    ax1.tick_params(labelsize=10.5)
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("(a) Token F1 theo 5 Nhóm Câu hỏi", fontsize=13.0, fontweight="bold", color=DARK, pad=12)
    ax1.legend(loc="lower right", fontsize=10.5, framealpha=0.95)

    tax = stats["taxonomy_cmp"]
    cats = ["MATCHED", "PRIOR_HALLUCINATION", "GLYPH_CONFUSION", "TRUNCATION"]
    cat_labels = ["Khớp\nchính xác", "Ảo giác\ntiền nghiệm", "Nhầm dấu /\nký tự", "Cắt cụt\nđáp án"]
    ig_counts = [tax["IG-VFED (148f870)"].get(k, 0) for k in cats]
    fr_counts = [tax["FRSA-PBCF (011)"].get(k, 0) for k in cats]

    x = np.arange(len(cats))
    w = 0.34
    ax2.bar(x - w / 2, ig_counts, width=w, color=SLATE, alpha=0.78, label="Chỉ giải mã tương phản")
    ax2.bar(x + w / 2, fr_counts, width=w, color=TEAL, alpha=0.94, label="FRSA-PBCF (Đề xuất)")
    for i in range(len(cats)):
        ax2.text(x[i] - w / 2, ig_counts[i] + 10, str(ig_counts[i]), ha="center", va="bottom", fontsize=10.8, color=SLATE)
        diff = fr_counts[i] - ig_counts[i]
        sign = f"\n({diff:+d})" if i in (0, 1) else ""
        ax2.text(x[i] + w / 2, fr_counts[i] + 10, f"{fr_counts[i]}{sign}", ha="center", va="bottom", fontsize=10.8, fontweight="bold", color=TEAL if i == 0 or diff < 0 else DARK)

    ax2.set_xticks(x)
    ax2.set_xticklabels(cat_labels, fontsize=11.0, fontweight="semibold", color=DARK)
    ax2.set_ylabel("Số lượng câu hỏi (Tổng 1,222)", fontsize=11.5, fontweight="bold", color=DARK)
    ax2.set_ylim(0, 640)
    ax2.tick_params(labelsize=10.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("(b) Chuyển dịch Phân loại Kết quả (Lỗi rào đón = 0)", fontsize=13.0, fontweight="bold", color=DARK, pad=12)
    ax2.legend(loc="upper right", fontsize=10.5, framealpha=0.95)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.2, facecolor="white")
    plt.close(fig)


# ==============================================================================
# FIGURE 8: Spacious 2x3 Qualitative Gallery (Large Fonts >= 11.5 pt, NO filenames/QIDs)
# ==============================================================================
def generate_fig8_qualitative(img_dir: str, out_path: str) -> None:
    cases = [
        {
            "file": "1671.jpg",
            "bbox": (833, 604, 871, 624),
            "ok": True,
            "q": "Cửa hàng petmart có số nhà bao nhiêu?",
            "gt": "312",
            "before": "Cửa hàng thú cưng petmart có số nhà 312.",
            "after": "312 (Khớp 100%)",
        },
        {
            "file": "3812.jpg",
            "bbox": (2459, 3562, 2990, 3641),
            "ok": True,
            "q": "Cuốn sách này do ai viết chữ Việt Nam?",
            "gt": "Phan Việt Chi",
            "before": "Gomi Taro",
            "after": "Phan Việt Chi (Khớp 100%)",
        },
        {
            "file": "3591.jpg",
            "bbox": (377, 740, 1054, 783),
            "ok": True,
            "q": "Đơn vị Gialong chuyên làm cái gì?",
            "gt": "Thi công gian hàng hội chợ Vietbuild",
            "before": "Advertising & Construction Co., Ltd",
            "after": "Thi công gian hàng hội chợ Vietbuild (100%)",
        },
        {
            "file": "3378.jpg",
            "bbox": (185, 31, 248, 63),
            "ok": True,
            "q": "Trên bảng chữ Samsung có chữ gì?",
            "gt": "HC",
            "before": "LG",
            "after": "HC (Khớp 100%)",
        },
        {
            "file": "206.jpg",
            "bbox": (260, 96, 356, 111),
            "ok": False,
            "q": "Số điện thoại của nhà hàng này là gì?",
            "gt": "05103919229",
            "before": "05/10391922",
            "after": "05103910229 (Nhầm 9 → 0 do ảnh gốc mờ)",
        },
        {
            "file": "68.jpg",
            "bbox": (1024, 479, 1083, 512),
            "ok": False,
            "q": "Ở đây có bán điện thoại nào?",
            "gt": "Galaxy Note9",
            "before": "Ở đây có bán điện thoại Oppo.",
            "after": "Ở đây có bán điện thoại Oppo. (Biển lớn lấn át)",
        },
    ]

    fig = plt.figure(figsize=(15.5, 15.0))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Minh họa Định tính trên Ảnh Thực tế (4 Ca Cải thiện Tiêu biểu & 2 Hạn chế Tồn đọng)",
        fontsize=15.0, fontweight="bold", color=DARK, y=0.988,
    )

    cols, rows = 2, 3
    card_w, card_h = 0.465, 0.298
    xs = [0.025, 0.510]
    ys = [0.665, 0.345, 0.025]

    for idx, c in enumerate(cases):
        r, col = idx // cols, idx % cols
        cx, cy = xs[col], ys[r]
        ec = TEAL if c["ok"] else CORAL
        bg = TEAL_BG if c["ok"] else CORAL_BG

        card_ax = fig.add_axes([cx, cy, card_w, card_h])
        card_ax.set_xlim(0, 1)
        card_ax.set_ylim(0, 1)
        card_ax.axis("off")
        card_ax.add_patch(FancyBboxPatch((0.01, 0.01), 0.98, 0.98, boxstyle="round,pad=0.004,rounding_size=0.018", facecolor="white", edgecolor=ec, lw=1.8, zorder=1))

        hdr_txt = f"Ca {idx + 1}: Đọc đúng sau phóng đại" if c["ok"] else f"Ca {idx + 1}: Hạn chế còn tồn đọng"
        card_ax.add_patch(FancyBboxPatch((0.03, 0.875), 0.94, 0.095, boxstyle="round,pad=0.002,rounding_size=0.012", facecolor=bg, edgecolor="none", zorder=2))
        card_ax.text(0.50, 0.922, hdr_txt, ha="center", va="center", fontsize=12.0, fontweight="bold", color=ec, zorder=3)

        im = _load_rgb(img_dir, c["file"])
        crop = _crop_with_pad(im, c["bbox"], pad_frac=0.35, min_pad=14)
        _place_img(fig, card_ax, (0.035, 0.33, 0.50, 0.51), im, border_color=SLATE, lw=1.1, draw_bbox=c["bbox"])
        _place_img(fig, card_ax, (0.565, 0.44, 0.40, 0.35), crop, border_color=CORAL if c["ok"] else AMBER, lw=2.0)
        card_ax.text(0.765, 0.375, "Vùng phóng đại", ha="center", va="center", fontsize=11.0, fontweight="bold", color=SLATE)

        txt = (
            f"Hỏi: {c['q']}\n"
            f"Chuẩn: {c['gt']}\n"
            f"Chưa phóng đại: {c['before']}\n"
            f"FRSA-PBCF: {c['after']}"
        )
        card_ax.text(0.035, 0.300, txt, ha="left", va="top", fontsize=11.0, color=DARK, linespacing=1.34)

    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18, facecolor="white")
    plt.close(fig)


def main() -> None:
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    img_dir = os.path.join(repo_root, "data", "vitextvqa", "st_images")
    out_dir = os.path.join(repo_root, "docs", "figures", "frsa_pbcf")
    os.makedirs(out_dir, exist_ok=True)

    stats_path = os.path.join(
        r"C:\Users\Admin\.gemini\antigravity\brain\dafc6cc9-2365-441b-af4a-a99dfe867834\scratch",
        "paper_verified_stats.json",
    )
    with open(stats_path, "r", encoding="utf-8") as f:
        stats = json.load(f)

    generate_fig1_architecture(img_dir, os.path.join(out_dir, "fig1_architecture_pipeline.png"))
    generate_fig2_lexical_sim(img_dir, os.path.join(out_dir, "fig2_lexical_alignment_sim.png"))
    generate_fig3_mechanics(img_dir, os.path.join(out_dir, "fig3_foveation_mechanics.png"))
    generate_fig4_contrastive_sim(os.path.join(out_dir, "fig4_contrastive_decoding_sim.png"))
    generate_fig5_dataset_samples(img_dir, os.path.join(out_dir, "fig5_dataset_samples.png"))
    generate_fig6_benchmark_and_ablation(os.path.join(out_dir, "fig6_benchmark_and_ablation.png"))
    generate_fig7_qtypes_and_errors(stats, os.path.join(out_dir, "fig7_qtypes_and_errors.png"))
    generate_fig8_qualitative(img_dir, os.path.join(out_dir, "fig8_qualitative_examples.png"))
    print("Generated all 8 large-font figures in:", out_dir)


if __name__ == "__main__":
    main()
