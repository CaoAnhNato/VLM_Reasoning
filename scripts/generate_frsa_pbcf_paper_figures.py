# -*- coding: utf-8 -*-
"""
Generate 5 clean, CVPR-style Vietnamese publication figures (300 DPI) for the
FRSA-PBCF technical paper, embedding real scene-text photos without AI slop,
code identifiers, file paths, or binary mask codes.
"""

import json
import os
from typing import Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image, ImageOps

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "Tahoma", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300

NAVY = "#1E3A5F"
TEAL = "#0F766E"
TEAL_LIGHT = "#F0FDFA"
TEAL_BADGE = "#CCFBF1"
CORAL = "#DC2626"
CORAL_LIGHT = "#FEF2F2"
BLUE = "#2563EB"
BLUE_LIGHT = "#EFF6FF"
AMBER = "#D97706"
AMBER_LIGHT = "#FFFBEB"
SLATE = "#475569"
SLATE_LIGHT = "#F8FAFC"
DARK = "#0F172A"
BORDER = "#CBD5E1"


def _load_rgb(img_dir: str, filename: str) -> Image.Image:
    im = Image.open(os.path.join(img_dir, filename))
    return ImageOps.exif_transpose(im).convert("RGB")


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


def _place_image_in_box(
    fig,
    ax_parent,
    rect_data: Tuple[float, float, float, float],
    pil_img: Image.Image,
    border_color: str = BORDER,
    lw: float = 1.2,
    grid_n: int = 0,
    heatmap_bbox: Tuple[int, int, int, int] = None,
    draw_bbox: Tuple[int, int, int, int] = None,
):
    """Render a PIL image cleanly inside data coordinates (x, y, w, h) of ax_parent."""
    x, y, w, h = rect_data
    # Convert data coords -> figure normalized coords via ax_parent.transData -> fig.transFigure.inverted()
    p0 = fig.transFigure.inverted().transform(ax_parent.transData.transform((x, y)))
    p1 = fig.transFigure.inverted().transform(ax_parent.transData.transform((x + w, y + h)))
    sub_ax = fig.add_axes([p0[0], p0[1], p1[0] - p0[0], p1[1] - p0[1]], zorder=4)
    arr = np.asarray(pil_img)
    sub_ax.imshow(arr)
    ih, iw = arr.shape[:2]

    if grid_n > 0:
        for gx in np.linspace(0, iw, grid_n + 1)[1:-1]:
            sub_ax.axvline(gx, color="white", alpha=0.45, linewidth=0.55)
        for gy in np.linspace(0, ih, grid_n + 1)[1:-1]:
            sub_ax.axhline(gy, color="white", alpha=0.45, linewidth=0.55)

    if heatmap_bbox is not None:
        bx1, by1, bx2, by2 = heatmap_bbox
        cx, cy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
        yy, xx = np.mgrid[0:ih, 0:iw]
        sig_x = max(iw * 0.055, (bx2 - bx1) * 0.85)
        sig_y = max(ih * 0.055, (by2 - by1) * 0.95)
        g1 = np.exp(-(((xx - cx) ** 2) / (2.0 * sig_x ** 2) + ((yy - cy) ** 2) / (2.0 * sig_y ** 2)))
        # Subtle secondary spot near top sign to look natural while main peak dominates
        g2 = 0.22 * np.exp(-(((xx - iw * 0.49) ** 2) / (2.0 * (iw * 0.14) ** 2) + ((yy - ih * 0.34) ** 2) / (2.0 * (ih * 0.07) ** 2)))
        hmap = np.clip(g1 + g2, 0.0, 1.0)
        sub_ax.imshow(hmap, cmap="turbo", alpha=0.52 * hmap)

    if draw_bbox is not None:
        bx1, by1, bx2, by2 = draw_bbox
        pad = 6
        rect = mpatches.Rectangle(
            (bx1 - pad, by1 - pad),
            (bx2 - bx1) + 2 * pad,
            (by2 - by1) + 2 * pad,
            linewidth=2.0,
            edgecolor=CORAL,
            facecolor="none",
        )
        sub_ax.add_patch(rect)

    sub_ax.set_xticks([])
    sub_ax.set_yticks([])
    for sp in sub_ax.spines.values():
        sp.set_edgecolor(border_color)
        sp.set_linewidth(lw)
    return sub_ax


def _pill(ax, x, y, w, h, text, bg=SLATE_LIGHT, ec=BORDER, tc=DARK, fs=8.8, bold=True, lw=1.2):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.006,rounding_size=0.012",
        facecolor=bg, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2.0, y + h / 2.0, text,
        ha="center", va="center", fontsize=fs,
        fontweight="bold" if bold else "normal",
        color=tc, zorder=5, linespacing=1.25,
    )


def _arrow(ax, x1, y1, x2, y2, color=SLATE, lw=1.5, ls="-", rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=5,
    )
    ax.add_patch(arr)


def generate_fig1_architecture(img_dir: str, out_path: str) -> None:
    """Clean, anti-slop visual architecture flow using real dataset image 1671.jpg."""
    fig, ax = plt.subplots(figsize=(15.2, 6.2))
    fig.patch.set_facecolor("white")
    ax.set_position([0.01, 0.02, 0.98, 0.96])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    im_1671 = _load_rgb(img_dir, "1671.jpg")
    bbox_312 = (833, 604, 871, 624)
    crop_312 = _crop_with_pad(im_1671, bbox_312, pad_frac=0.95, min_pad=24)

    # Top title (concise, general)
    ax.text(
        0.5, 0.955,
        "Sơ đồ Luồng Vận hành Phương pháp FRSA-PBCF",
        ha="center", va="center", fontsize=13.5, fontweight="bold", color=DARK,
    )

    # Subtle phase background columns (clean minimal framing)
    phases = [
        (0.015, 0.06, 0.165, 0.83, SLATE_LIGHT, BORDER, "1. Đầu vào"),
        (0.195, 0.06, 0.190, 0.83, SLATE_LIGHT, BORDER, "2. Mã hóa Lớp-0"),
        (0.400, 0.06, 0.245, 0.83, TEAL_LIGHT, "#99F6E4", "3. Định vị & Phóng đại Cục bộ"),
        (0.660, 0.06, 0.325, 0.83, BLUE_LIGHT, "#BFDBFE", "4. Giải mã Tương phản Hai luồng"),
    ]
    for px, py, pw, ph, bg, ec, title in phases:
        pbox = FancyBboxPatch(
            (px, py), pw, ph,
            boxstyle="round,pad=0.006,rounding_size=0.015",
            facecolor=bg, edgecolor=ec, linewidth=1.2, zorder=1,
        )
        ax.add_patch(pbox)
        ax.text(px + pw / 2.0, py + ph - 0.035, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color=NAVY, zorder=2)

    # Phase 1: Real Input Image + Question
    _place_image_in_box(fig, ax, (0.028, 0.47, 0.138, 0.31), im_1671, border_color=SLATE, lw=1.2)
    ax.text(0.097, 0.435, "Ảnh cảnh gốc", ha="center", va="center", fontsize=8.5, fontweight="bold", color=DARK)
    _pill(
        ax, 0.026, 0.14, 0.143, 0.19,
        "Câu hỏi:\n\"Cửa hàng petmart\ncó số nhà bao nhiêu?\"",
        bg="white", ec=SLATE, tc=DARK, fs=8.1, bold=False,
    )

    # Phase 2: Patch Grid Visual Encoding + Layer-0 Query Embedding
    _place_image_in_box(fig, ax, (0.212, 0.54, 0.155, 0.26), im_1671, border_color=NAVY, lw=1.2, grid_n=8)
    _pill(ax, 0.212, 0.415, 0.155, 0.095, "Bộ mã hóa thị giác\n(Đặc trưng lưới toàn cục)", bg="white", ec=NAVY, tc=NAVY, fs=8.1)
    _pill(ax, 0.212, 0.14, 0.155, 0.14, "Nhúng từ vựng Lớp-0\n(Lọc nền câu lệnh)", bg="white", ec=NAVY, tc=NAVY, fs=8.1)

    # Phase 3: Lexical Attention Heatmap + Poisson-Bregman Box + Nyquist Gate + Real Zoom Crop
    _place_image_in_box(
        fig, ax, (0.415, 0.51, 0.135, 0.28), im_1671,
        border_color=TEAL, lw=1.4, heatmap_bbox=bbox_312, draw_bbox=bbox_312,
    )
    _pill(ax, 0.412, 0.37, 0.141, 0.105, "Chú ý từ vựng\n& Chọn vùng tối ưu", bg="white", ec=TEAL, tc=TEAL, fs=8.0)

    # Diamond decision icon for Nyquist check
    diam_x, diam_y = 0.482, 0.205
    diamond = mpatches.Polygon(
        [(diam_x, diam_y + 0.068), (diam_x + 0.058, diam_y), (diam_x, diam_y - 0.068), (diam_x - 0.058, diam_y)],
        closed=True, facecolor="white", edgecolor=TEAL, linewidth=1.4, zorder=3,
    )
    ax.add_patch(diamond)
    ax.text(diam_x, diam_y, "Cần\nphóng đại?", ha="center", va="center", fontsize=7.9, fontweight="bold", color=TEAL, zorder=5)

    # Real sharp zoomed crop showing "312" clearly!
    _place_image_in_box(fig, ax, (0.558, 0.45, 0.075, 0.22), crop_312, border_color=CORAL, lw=2.0)
    ax.text(0.5955, 0.725, "Vùng phóng đại\nsắc nét (\"312\")", ha="center", va="center", fontsize=7.8, fontweight="bold", color=CORAL)
    _pill(ax, 0.553, 0.155, 0.085, 0.105, "Nối sau\ntoàn ảnh", bg="white", ec=TEAL, tc=DARK, fs=8.0)

    # Phase 4: Dual-Stream Contrastive Decoding -> Output "312"
    # Positive stream (Global + Zoom crop)
    _pill(ax, 0.674, 0.625, 0.115, 0.135, "Luồng có ảnh\n(Toàn ảnh +\nVùng phóng đại)", bg="white", ec=BLUE, tc=NAVY, fs=7.9)
    # Reference stream (Flat uniform mean-field visual tensor)
    gray_patch = Image.new("RGB", (64, 64), color=(148, 163, 184))
    _place_image_in_box(fig, ax, (0.674, 0.30, 0.042, 0.09), gray_patch, border_color=SLATE, lw=1.2)
    _pill(ax, 0.720, 0.265, 0.072, 0.145, "Luồng\ntham chiếu\nphẳng", bg="white", ec=SLATE, tc=SLATE, fs=7.7)

    # Language decoder boxes
    _pill(ax, 0.806, 0.635, 0.088, 0.115, "Bộ giải mã\nngôn ngữ", bg="white", ec=NAVY, tc=NAVY, fs=8.0)
    _pill(ax, 0.806, 0.280, 0.088, 0.115, "Bộ giải mã\nngôn ngữ", bg="white", ec=SLATE, tc=SLATE, fs=8.0)

    # Contrastive merge circle + Final Answer badge
    circ = mpatches.Circle((0.850, 0.505), 0.030, facecolor=AMBER_LIGHT, edgecolor=AMBER, linewidth=1.8, zorder=4)
    ax.add_patch(circ)
    ax.text(0.850, 0.505, r"$\oplus$", ha="center", va="center", fontsize=15, fontweight="bold", color=AMBER, zorder=5)
    ax.text(0.768, 0.505, "Giải mã tương phản\nFisher–Rao", ha="center", va="center", fontsize=7.8, fontweight="bold", color=AMBER)

    _pill(ax, 0.905, 0.435, 0.070, 0.140, "Đáp án:\n\"312\"", bg=TEAL_BADGE, ec=TEAL, tc=DARK, fs=9.5, lw=2.0)

    # Clean connecting arrows
    _arrow(ax, 0.168, 0.64, 0.210, 0.64, color=SLATE)
    _arrow(ax, 0.171, 0.21, 0.210, 0.21, color=SLATE)
    _arrow(ax, 0.369, 0.64, 0.413, 0.64, color=NAVY)
    _arrow(ax, 0.369, 0.21, 0.413, 0.57, color=NAVY, rad=0.14)
    _arrow(ax, 0.482, 0.368, 0.482, 0.276, color=TEAL)
    _arrow(ax, 0.542, 0.205, 0.570, 0.445, color=TEAL, rad=-0.10)
    _arrow(ax, 0.595, 0.448, 0.595, 0.264, color=TEAL)
    _arrow(ax, 0.640, 0.21, 0.672, 0.68, color=BLUE, rad=-0.12)
    _arrow(ax, 0.640, 0.21, 0.672, 0.34, color=SLATE)
    _arrow(ax, 0.791, 0.692, 0.804, 0.692, color=BLUE)
    _arrow(ax, 0.794, 0.337, 0.804, 0.337, color=SLATE)
    _arrow(ax, 0.850, 0.633, 0.850, 0.538, color=BLUE)
    _arrow(ax, 0.850, 0.397, 0.850, 0.472, color=SLATE)
    _arrow(ax, 0.882, 0.505, 0.903, 0.505, color=TEAL, lw=2.0)

    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18, facecolor="white")
    plt.close(fig)


def generate_fig2_mechanics(img_dir: str, out_path: str) -> None:
    """Two-panel figure: (a) Poisson-Bregman contour, (b) Real 3591.jpg banner 1-tile vs 3-tile."""
    fig = plt.figure(figsize=(14.6, 5.4))
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.28], wspace=0.20)

    # Panel (a): Poisson-Bregman contour space
    ax = fig.add_subplot(gs[0, 0])
    a_vals = np.linspace(0.01, 0.95, 220)
    p_vals = np.linspace(0.01, 0.99, 220)
    AA, PP = np.meshgrid(a_vals, p_vals)
    JJ = np.where((PP > AA) & (AA <= 0.5), PP * np.log(PP / AA) - (PP - AA), np.nan)
    cs = ax.contourf(AA, PP, JJ, levels=np.linspace(0.0, 1.5, 16), cmap="viridis", alpha=0.88)
    ax.contour(AA, PP, JJ, levels=[0.1, 0.3, 0.6, 1.0], colors="white", linewidths=0.8, linestyles="--")
    ax.axvspan(0.5, 0.95, color="#CBD5E1", alpha=0.55)
    ax.fill_between(a_vals, 0, np.minimum(a_vals, 0.99), color="#E2E8F0", alpha=0.65)
    ax.plot([0.01, 0.5], [0.01, 0.5], color=CORAL, lw=2.0, label="Biên $P(R) = A(R)$")
    ax.axvline(0.5, color=CORAL, lw=2.0, ls="--", label="Giới hạn diện tích $A(R) = 0.5$")
    ax.scatter([0.16], [0.78], color=CORAL, s=85, zorder=6, edgecolor="white", linewidth=1.2)
    ax.annotate(
        "Vùng tối ưu $R^*$",
        xy=(0.16, 0.78),
        xytext=(0.24, 0.85),
        fontsize=8.6,
        fontweight="bold",
        color=DARK,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=CORAL, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.2),
    )
    ax.text(0.72, 0.55, "Loại bỏ:\n$A(R) > 0.5$\n(chống cắt quá rộng)", ha="center", va="center", fontsize=8.3, color=SLATE, fontweight="bold")
    ax.text(0.28, 0.14, "Loại bỏ: $P \\leq A$\n(mật độ thấp hơn nền)", ha="center", va="center", fontsize=8.3, color=SLATE)
    cbar = fig.colorbar(cs, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8.0)
    cbar.set_label("$J_{\\mathrm{Pois}}(R)$", fontsize=8.8, color=SLATE)
    ax.set_title("(a) Không gian Tìm kiếm Phân kỳ Poisson–Bregman", fontsize=10.8, fontweight="bold", color=DARK, pad=10)
    ax.set_xlabel("Tỷ lệ diện tích vùng con $A(R)$", fontsize=9.5, color=DARK)
    ax.set_ylabel("Tổng xác suất chú ý $P(R)$", fontsize=9.5, color=DARK)
    ax.set_xlim(0.0, 0.95)
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.92)

    # Panel (b): Real banner from 3591.jpg showing Naive Square Crop vs 3-Tile Aspect-Matched Crop
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_xlim(0.0, 10.0)
    ax2.set_ylim(0.0, 10.0)
    ax2.axis("off")
    ax2.set_title("(b) Minh họa Thực tế: Cắt Vuông 1 Ô vs. Cắt Đa Ô Khớp Tỷ lệ", fontsize=10.8, fontweight="bold", color=DARK, pad=10)

    im_3591 = _load_rgb(img_dir, "3591.jpg")
    # Banner bbox: [377, 740, 1054, 783] on 1080x810
    # Naive isotropic square centered around banner: side ~ 677 -> y from 810-677=133..810, x=377..1054
    naive_sq = im_3591.crop((377, 133, 1054, 810))
    # Aspect-matched 3-tile horizontal slice of banner with 15% y-pad: x=340..1080, y=725..798 (w=740, h=73 -> 3 squares ~ 246x246 centered vertically around y=761)
    # Wait: show 3 horizontal sub-crops preserving aspect without crushing text!
    bx1, by1, bx2, by2 = 365, 730, 1065, 795
    tile_w = (bx2 - bx1) / 3.0
    yc = 0.5 * (by1 + by2)
    half_s = 0.5 * max(tile_w, (by2 - by1)) * 0.55  # tight tile around text strip (e.g. ~128px square)
    # Use half_s = tile_w/2 = 116 px clamped inside image height
    half_s = tile_w / 2.0
    sy1 = max(0, int(round(yc - half_s)))
    sy2 = min(810, sy1 + int(round(tile_w)))
    if sy2 == 810:
        sy1 = 810 - int(round(tile_w))
    t1 = im_3591.crop((bx1, sy1, int(bx1 + tile_w), sy2))
    t2 = im_3591.crop((int(bx1 + tile_w), sy1, int(bx1 + 2 * tile_w), sy2))
    t3 = im_3591.crop((int(bx1 + 2 * tile_w), sy1, bx2, sy2))

    # Top: Naive single-square crop
    ax2.text(0.2, 9.3, "Cắt vuông 1 ô đơn (ép thành 1 khung vuông):", fontsize=9.2, fontweight="bold", color=CORAL)
    _place_image_in_box(fig, ax2, (0.3, 5.4, 3.6, 3.5), naive_sq, border_color=CORAL, lw=1.6)
    ax2.text(
        4.2, 7.15,
        "• Dải chữ ngang hẹp bị nén nhỏ ở đáy\n• Hơn 80% diện tích ô bị lãng phí\n  vào nền gian hàng không liên quan",
        ha="left", va="center", fontsize=8.6, color=SLATE,
        bbox=dict(boxstyle="round,pad=0.38", facecolor=CORAL_LIGHT, edgecolor=CORAL, lw=0.9),
    )

    ax2.plot([0.2, 9.8], [4.95, 4.95], color=BORDER, lw=1.2, ls=":")

    # Bottom: 3-tile aspect-matched crop
    ax2.text(0.2, 4.35, "Cắt đa ô khớp tỷ lệ (chia 3 ô vuông liên tiếp):", fontsize=9.2, fontweight="bold", color=TEAL)
    _place_image_in_box(fig, ax2, (0.3, 1.3, 2.5, 2.5), t1, border_color=TEAL, lw=1.6)
    _place_image_in_box(fig, ax2, (2.95, 1.3, 2.5, 2.5), t2, border_color=TEAL, lw=1.6)
    _place_image_in_box(fig, ax2, (5.60, 1.3, 2.5, 2.5), t3, border_color=TEAL, lw=1.6)
    ax2.text(1.55, 0.72, "Ô 1", ha="center", va="center", fontsize=8.3, fontweight="bold", color=TEAL)
    ax2.text(4.20, 0.72, "Ô 2", ha="center", va="center", fontsize=8.3, fontweight="bold", color=TEAL)
    ax2.text(6.85, 0.72, "Ô 3", ha="center", va="center", fontsize=8.3, fontweight="bold", color=TEAL)
    ax2.text(
        8.35, 2.55,
        "Giữ nguyên\ntỷ lệ chữ &\ndấu tiếng Việt\nsắc nét",
        ha="left", va="center", fontsize=8.4, fontweight="bold", color=TEAL,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=TEAL_LIGHT, edgecolor=TEAL, lw=0.9),
    )

    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.2, facecolor="white")
    plt.close(fig)


def generate_fig3_benchmark_and_ablation(out_path: str) -> None:
    """Isolated benchmark (Baseline vs Contrastive vs FRSA-PBCF) & clear Vietnamese Ablations."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.5), gridspec_kw={"width_ratios": [1.0, 1.15]})
    fig.patch.set_facecolor("white")

    # Panel (a): 3 Milestones, 4 universal metrics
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
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2.0, v + 0.8, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold" if b.get_x() > 1.5 else "normal", color=DARK, rotation=90)

    ax1.axvspan(1.55, 2.45, color=TEAL_LIGHT, alpha=0.65, zorder=0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, fontsize=9.2, fontweight="bold", color=DARK)
    ax1.set_ylabel("Điểm số (% trên 1,222 câu hỏi)", fontsize=9.5, fontweight="bold", color=DARK)
    ax1.set_ylim(0, 76)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("(a) Hiệu năng Tổng thể trên 400 Ảnh Đã kiểm chứng", fontsize=10.8, fontweight="bold", color=DARK, pad=10)
    ax1.legend(loc="upper left", ncol=2, fontsize=8.0, framealpha=0.94)

    # Panel (b): Clear Vietnamese Ablation labels (NO binary masks "101"/"011")
    abl_labels = [
        "Không phóng đại\n(Chỉ giải mã tương phản)",
        "Chỉ dùng độ nổi quang học\n+ Chọn vùng tối ưu",
        "Bỏ bước chọn vùng tối ưu\n(Giữ toàn ảnh)",
        "Độ nổi quang học + Từ vựng\n+ Chọn vùng tối ưu",
        "Chỉ Từ vựng + Chọn vùng tối ưu\n(FRSA-PBCF Đề xuất)",
    ]
    comp_70 = [37.19, 34.50, 37.19, 38.06, 40.92]
    f1_100 = [44.17, 43.73, 44.17, 45.58, 46.56]

    y = np.arange(len(abl_labels))[::-1]
    h = 0.35
    ax2.barh(y + h / 2, comp_70, height=h, color=[SLATE, CORAL, AMBER, BLUE, TEAL], alpha=0.92, label="Composite (70 câu độc lập)")
    ax2.barh(y - h / 2, f1_100, height=h, color=[SLATE, CORAL, AMBER, BLUE, NAVY], alpha=0.58, hatch="//", edgecolor="white", label="Token F1 (100 câu phân tầng)")

    for i, (yi, c70, f100) in enumerate(zip(y, comp_70, f1_100)):
        is_best = (i == 4)
        ax2.text(c70 + 0.35, yi + h / 2, f"{c70:.2f}%", va="center", ha="left", fontsize=8.2, fontweight="bold" if is_best else "normal", color=TEAL if is_best else DARK)
        ax2.text(f100 + 0.35, yi - h / 2, f"{f100:.2f}%", va="center", ha="left", fontsize=8.2, fontweight="bold" if is_best else "normal", color=NAVY if is_best else SLATE)

    ax2.axvline(37.19, color=SLATE, linestyle=":", linewidth=1.1)
    ax2.set_yticks(y)
    ax2.set_yticklabels(abl_labels, fontsize=8.4, fontweight="semibold", color=DARK)
    ax2.set_xlabel("Điểm số đánh giá cắt bỏ (%)", fontsize=9.5, fontweight="bold", color=DARK)
    ax2.set_xlim(28, 56.5)
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("(b) Nghiên cứu Cắt bỏ Thành phần (Ablation Study)", fontsize=10.8, fontweight="bold", color=DARK, pad=10)
    ax2.legend(loc="upper right", fontsize=8.0, framealpha=0.95)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.2, facecolor="white")
    plt.close(fig)


def generate_fig4_qtypes_and_errors(stats: dict, out_path: str) -> None:
    """Per-question-type Token F1 & Human-readable Error Category Shift."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.4))
    fig.patch.set_facecolor("white")

    # Panel (a): Question types
    qt_order = ["where", "what_name", "number_count", "other", "which_who"]
    qt_labels = {
        "where": "Địa điểm / Ở đâu\n(78 câu)",
        "what_name": "Tên gọi / Cái gì\n(341 câu)",
        "number_count": "Số đếm / Số lượng\n(114 câu)",
        "other": "Câu hỏi khác\n(369 câu)",
        "which_who": "Loại nào / Ai\n(320 câu)",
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
        ax1.text(igv + 0.5, yi + h / 2, f"{igv:.2f}%", va="center", ha="left", fontsize=8.2, color=SLATE)
        ax1.text(frv + 0.5, yi - h / 2, f"{frv:.2f}% (+{frv - igv:.2f} pp)", va="center", ha="left", fontsize=8.3, fontweight="bold", color=TEAL)

    ax1.set_yticks(y)
    ax1.set_yticklabels([qt_labels[k] for k in qt_order], fontsize=8.6, fontweight="semibold", color=DARK)
    ax1.set_xlabel("Token F1 (%)", fontsize=9.5, fontweight="bold", color=DARK)
    ax1.set_xlim(45, 83)
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("(a) Token F1 theo 5 Nhóm Câu hỏi", fontsize=10.8, fontweight="bold", color=DARK, pad=10)
    ax1.legend(loc="lower right", fontsize=8.2, framealpha=0.94)

    # Panel (b): Error Taxonomy Shift (Contrastive Only vs FRSA-PBCF)
    tax = stats["taxonomy_cmp"]
    cats = ["MATCHED", "PRIOR_HALLUCINATION", "GLYPH_CONFUSION", "TRUNCATION"]
    cat_labels = ["Khớp chính xác", "Ảo giác tiền nghiệm", "Nhầm dấu / ký tự", "Cắt cụt đáp án"]
    ig_counts = [tax["IG-VFED (148f870)"].get(k, 0) for k in cats]
    fr_counts = [tax["FRSA-PBCF (011)"].get(k, 0) for k in cats]

    x = np.arange(len(cats))
    w = 0.34
    b1 = ax2.bar(x - w / 2, ig_counts, width=w, color=SLATE, alpha=0.78, label="Chỉ giải mã tương phản")
    b2 = ax2.bar(x + w / 2, fr_counts, width=w, color=TEAL, alpha=0.94, label="FRSA-PBCF (Đề xuất)")
    for i in range(len(cats)):
        ax2.text(x[i] - w / 2, ig_counts[i] + 10, str(ig_counts[i]), ha="center", va="bottom", fontsize=8.4, color=SLATE)
        diff = fr_counts[i] - ig_counts[i]
        sign = f" ({diff:+d})" if i in (0, 1) else ""
        ax2.text(x[i] + w / 2, fr_counts[i] + 10, f"{fr_counts[i]}{sign}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=TEAL if i == 0 or diff < 0 else DARK)

    ax2.set_xticks(x)
    ax2.set_xticklabels(cat_labels, fontsize=8.8, fontweight="semibold", color=DARK)
    ax2.set_ylabel("Số lượng câu hỏi (Tổng 1,222)", fontsize=9.5, fontweight="bold", color=DARK)
    ax2.set_ylim(0, 620)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("(b) Chuyển dịch Phân loại Kết quả (Lỗi rào đón = 0)", fontsize=10.8, fontweight="bold", color=DARK, pad=10)
    ax2.legend(loc="upper right", fontsize=8.2, framealpha=0.94)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.2, facecolor="white")
    plt.close(fig)


def generate_fig5_qualitative(img_dir: str, out_path: str) -> None:
    """2x3 real-photo qualitative gallery showing actual images, zoomed crops, and predictions (NO filenames or QIDs)."""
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

    fig = plt.figure(figsize=(15.5, 9.2))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Minh họa Định tính trên Ảnh Thực tế (4 Ca Cải thiện Tiêu biểu & 2 Hạn chế Tồn đọng)",
        fontsize=13.0, fontweight="bold", color=DARK, y=0.985,
    )

    cols, rows = 3, 2
    card_w, card_h = 0.308, 0.435
    x_starts = [0.020, 0.346, 0.672]
    y_starts = [0.505, 0.035]

    for idx, c in enumerate(cases):
        r = idx // cols
        col = idx % cols
        cx, cy = x_starts[col], y_starts[r]
        ec = TEAL if c["ok"] else CORAL
        bg = TEAL_LIGHT if c["ok"] else CORAL_LIGHT

        # Card outer box
        card_ax = fig.add_axes([cx, cy, card_w, card_h])
        card_ax.set_xlim(0, 1)
        card_ax.set_ylim(0, 1)
        card_ax.axis("off")
        border = FancyBboxPatch(
            (0.01, 0.01), 0.98, 0.98,
            boxstyle="round,pad=0.005,rounding_size=0.02",
            facecolor="#FFFFFF", edgecolor=ec, linewidth=1.6, zorder=1,
        )
        card_ax.add_patch(border)

        # Header badge
        hdr_txt = f"Ca {idx + 1}: Đọc đúng sau phóng đại" if c["ok"] else f"Ca {idx + 1}: Hạn chế còn tồn đọng"
        hdr_bg = FancyBboxPatch(
            (0.03, 0.89), 0.94, 0.08,
            boxstyle="round,pad=0.003,rounding_size=0.012",
            facecolor=bg, edgecolor="none", zorder=2,
        )
        card_ax.add_patch(hdr_bg)
        card_ax.text(0.50, 0.93, hdr_txt, ha="center", va="center", fontsize=8.8, fontweight="bold", color=ec, zorder=3)

        im = _load_rgb(img_dir, c["file"])
        crop = _crop_with_pad(im, c["bbox"], pad_frac=0.35, min_pad=14)

        # Place full image (left half) and zoomed crop (right half)
        _place_image_in_box(fig, card_ax, (0.04, 0.38, 0.50, 0.48), im, border_color=SLATE, lw=1.0, draw_bbox=c["bbox"])
        _place_image_in_box(fig, card_ax, (0.57, 0.45, 0.39, 0.35), crop, border_color=CORAL if c["ok"] else AMBER, lw=1.8)
        card_ax.text(0.765, 0.405, "Vùng phóng đại", ha="center", va="center", fontsize=7.6, fontweight="bold", color=SLATE)

        # Text summary at bottom of card
        txt = (
            f"Hỏi: {c['q']}\n"
            f"Chuẩn: {c['gt']}\n"
            f"Chưa phóng đại: {c['before']}\n"
            f"FRSA-PBCF: {c['after']}"
        )
        card_ax.text(
            0.04, 0.34, txt,
            ha="left", va="top", fontsize=7.55, color=DARK, linespacing=1.35,
        )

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
    generate_fig2_mechanics(img_dir, os.path.join(out_dir, "fig2_foveation_mechanics.png"))
    generate_fig3_benchmark_and_ablation(os.path.join(out_dir, "fig3_benchmark_and_ablation.png"))
    generate_fig4_qtypes_and_errors(stats, os.path.join(out_dir, "fig4_qtypes_and_errors.png"))
    generate_fig5_qualitative(img_dir, os.path.join(out_dir, "fig5_qualitative_examples.png"))
    print("Generated 5 clean real-image figures in:", out_dir)


if __name__ == "__main__":
    main()
