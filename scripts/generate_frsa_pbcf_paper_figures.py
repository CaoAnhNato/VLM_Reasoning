# -*- coding: utf-8 -*-
"""
Generate 5 publication-grade Vietnamese figures (300 DPI) for the
FRSA-PBCF ("011") + IG-VFED (1,1,1) technical paper on ViTextVQA (400 verified images).
"""

import json
import math
import os
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

# Configure clean Unicode font supporting Vietnamese diacritics on Windows
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "Tahoma", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300

# Academic colorblind-safe palette
NAVY = "#1B365D"
TEAL = "#0D9488"
TEAL_LIGHT = "#CCFBF1"
CORAL = "#E05A47"
CORAL_LIGHT = "#FEE2E2"
AMBER = "#D97706"
AMBER_LIGHT = "#FEF3C7"
BLUE = "#2563EB"
BLUE_LIGHT = "#DBEAFE"
SLATE = "#475569"
SLATE_LIGHT = "#F1F5F9"
DARK = "#0F172A"
BORDER = "#CBD5E1"


def _add_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    facecolor: str = "#FFFFFF",
    edgecolor: str = NAVY,
    title_color: str = NAVY,
    lw: float = 1.6,
    fontsize_title: float = 9.5,
    fontsize_body: float = 8.0,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.015",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2.0,
        y + h * 0.72,
        title,
        ha="center",
        va="center",
        fontsize=fontsize_title,
        fontweight="bold",
        color=title_color,
        zorder=4,
    )
    if body:
        ax.text(
            x + w / 2.0,
            y + h * 0.32,
            body,
            ha="center",
            va="center",
            fontsize=fontsize_body,
            color=DARK,
            linespacing=1.28,
            zorder=4,
        )


def _add_arrow(
    ax,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    label: str = "",
    color: str = SLATE,
    lw: float = 1.6,
    rad: float = 0.0,
    ls: str = "-",
    label_offset: Tuple[float, float] = (0.0, 0.02),
) -> None:
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=6,head_width=3.5",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=5,
    )
    ax.add_patch(arr)
    if label:
        mx = 0.5 * (x1 + x2) + label_offset[0]
        my = 0.5 * (y1 + y2) + label_offset[1]
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=7.6,
            fontweight="semibold",
            color=color,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.88),
            zorder=6,
        )


def generate_fig1_architecture(out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(15.0, 7.6))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Title banner
    ax.text(
        0.5,
        0.965,
        'Kiến trúc Tổng thể FRSA-PBCF ("011") + IG-VFED (1, 1, 1) (100% Training-Free)',
        ha="center",
        va="center",
        fontsize=13.5,
        fontweight="bold",
        color=DARK,
    )
    ax.text(
        0.5,
        0.930,
        "Không chỉnh sửa trọng số, không can thiệp lớp ẩn 1..24 của Qwen2.5-0.5B — Đạt 64.12% Token F1 / 62.19% Substring Match trên 400 ảnh Verified",
        ha="center",
        va="center",
        fontsize=9.2,
        color=SLATE,
    )

    # Four stage containers
    stages = [
        (0.015, 0.10, 0.220, 0.79, "#F8FAFC", SLATE, "GIAI ĐOẠN 1: MÃ HÓA TOÀN CỤC\n& TRUY VẤN LỚP-0"),
        (0.255, 0.10, 0.235, 0.79, "#F0FDFA", TEAL, 'GIAI ĐOẠN 2: PHÓNG ĐẠI "011"\n(frozen_foveation.py)'),
        (0.510, 0.10, 0.225, 0.79, "#EFF6FF", BLUE, "GIAI ĐOẠN 3: CẮT ĐA-TILE\n& CỔNG NYQUIST"),
        (0.755, 0.10, 0.230, 0.79, "#FFF7ED", AMBER, "GIAI ĐOẠN 4: GIẢI MÃ HAI LUỒNG\nIG-VFED (engine.py)"),
    ]
    for sx, sy, sw, sh, bg, ec, stitle in stages:
        panel = FancyBboxPatch(
            (sx, sy),
            sw,
            sh,
            boxstyle="round,pad=0.008,rounding_size=0.015",
            facecolor=bg,
            edgecolor=ec,
            linewidth=1.5,
            linestyle="-",
            zorder=1,
        )
        ax.add_patch(panel)
        ax.text(
            sx + sw / 2.0,
            sy + sh - 0.042,
            stitle,
            ha="center",
            va="center",
            fontsize=8.7,
            fontweight="bold",
            color=ec,
            zorder=2,
        )

    # Stage 1 boxes
    _add_box(
        ax, 0.032, 0.65, 0.186, 0.145,
        "Đầu vào (Ảnh RGB + Q)",
        "Ảnh gốc $I \\in [0,1]^{3\\times H\\times W}$\nCâu hỏi tiếng Việt $Q$\n(vd: 'nhà thuốc tên gì?')",
        facecolor="#FFFFFF", edgecolor=SLATE, title_color=DARK,
    )
    _add_box(
        ax, 0.032, 0.41, 0.186, 0.175,
        "InternViT-300M (Dynamic Tile)",
        "Chia lưới 448×448 + thumbnail\n$V_{\\mathrm{glob}} \\in \\mathbb{R}^{N_{\\mathrm{tiles}}\\times 256\\times 896}$\n(Cache cố định theo ảnh)",
        facecolor="#FFFFFF", edgecolor=NAVY, title_color=NAVY,
    )
    _add_box(
        ax, 0.032, 0.145, 0.186, 0.195,
        "Nhúng Câu hỏi Lớp-0 ($E_Q$)",
        "embed_layer(Q) trừ trung bình\ncâu lệnh PROMPT_INSTRUCTION\n$E_Q \\in \\mathbb{R}^{M\\times 896}$ (float32)",
        facecolor="#FFFFFF", edgecolor=NAVY, title_color=NAVY,
    )

    # Stage 2 boxes
    _add_box(
        ax, 0.270, 0.64, 0.205, 0.150,
        "Nhánh Quang học $P_{\\mathrm{opt}}$ (comp_a=0)",
        "TẮT HOÀN TOÀN trong mask '011'\nTránh nhiễu cạnh gạch/cây cối\n(+2.86 pp Stage A vs '111')",
        facecolor=CORAL_LIGHT, edgecolor=CORAL, title_color=CORAL, lw=1.4,
    )
    _add_box(
        ax, 0.270, 0.39, 0.205, 0.195,
        "Phân phối Từ vựng $P_{\\mathrm{lex}}$ (comp_b=1)",
        "Tâm hóa Bregman: $\\Delta v = v - \\bar{v}$\n$c_q = \\max_m \\langle \\hat{v}, \\hat{e}_m \\rangle$\n$z_q = (c_q - \\bar{c}_q) / \\sigma_q$\n$P_{\\mathrm{lex}} = \\mathrm{Softmax}(z_q) \\in \\mathbb{R}^{H_g\\times W_g}$",
        facecolor="#FFFFFF", edgecolor=TEAL, title_color=TEAL,
    )
    _add_box(
        ax, 0.270, 0.145, 0.205, 0.190,
        "Vùng con Poisson–Bregman (comp_c=1)",
        "Bảng tổng tích (SAT) 2D quét O(1)\ncực đại $J_{\\mathrm{Pois}} = P\\ln(P/A) - (P-A)$\nvới $A(R) \\leq 0.5, P(R) > A(R)+\\epsilon_k$\n→ Hộp tối ưu $R^*$ và điểm $J^*$",
        facecolor="#FFFFFF", edgecolor=TEAL, title_color=TEAL,
    )

    # Stage 3 boxes
    _add_box(
        ax, 0.525, 0.625, 0.195, 0.165,
        "Cổng Siêu phân giải Nyquist",
        "Đạt $M_{\\mathrm{crop}} > M_{\\mathrm{glob}}$ & $J^* > 10^{-6}$?\n• Nếu Không: bỏ qua crop\n• Nếu Có: cắt ROI sắc nét\n(0 làm mờ, 0 phản chiếu biên)",
        facecolor="#FFFFFF", edgecolor=BLUE, title_color=BLUE,
    )
    _add_box(
        ax, 0.525, 0.375, 0.195, 0.190,
        "DynamicMultiTileROICropper",
        "Đệm biên 15%, min_tile_dim = 112\nMở khóa lưới (2,1), (3,1) đến 4.0×\nResize BICUBIC 448×448\n→ $V_{\\mathrm{crop}} \\in \\mathbb{R}^{N_{\\mathrm{crop}}\\times 256\\times 896}$",
        facecolor="#FFFFFF", edgecolor=BLUE, title_color=BLUE,
    )
    _add_box(
        ax, 0.525, 0.145, 0.195, 0.175,
        "Nối Chuỗi Sau Thumbnail",
        "$V_{\\mathrm{eff}} = \\mathrm{cat}([V_{\\mathrm{glob}}, V_{\\mathrm{crop}}])$\nGiữ $V_{\\mathrm{crop}}$ sát thẻ </img> trong\ncửa sổ 1D RoPE recency (0.5B)",
        facecolor=BLUE_LIGHT, edgecolor=BLUE, title_color=NAVY,
    )

    # Stage 4 boxes
    _add_box(
        ax, 0.770, 0.635, 0.200, 0.155,
        "Luồng Chuẩn $V_{\\mathrm{eff}}$ & MFVR $V^0$",
        "$p_t^+$ từ $V_{\\mathrm{eff}}$ (giàu chi tiết)\n$p_t^0$ từ $V^0 = \\mathbf{1}_{P'}\\bar{v}^\\top$\n(Tham chiếu mù không gian đồng dài)",
        facecolor="#FFFFFF", edgecolor=AMBER, title_color=AMBER,
    )
    _add_box(
        ax, 0.770, 0.375, 0.200, 0.200,
        "Ghép Trắc địa Fisher–Rao (IG-VFED)",
        "$BC_t = \\sum_w \\sqrt{p_t^+(w) p_t^0(w)}$\n$\\alpha_t = \\lambda\\sqrt{1-BC_t^2} + \\lambda\\mathbb{I}_{t=1}BC_t$\n($\\lambda=0.50$: triệt mào đầu $t=1$)\n$z_t^* = z_t^+ + \\alpha_t(z_t^+ - z_t^0)$",
        facecolor="#FFFFFF", edgecolor=AMBER, title_color=AMBER,
    )
    _add_box(
        ax, 0.770, 0.145, 0.200, 0.175,
        "Sàn Tin cậy & Đáp án Cuối",
        "$\\beta_t = 0.05\\cdot BC_t$ (lọc từ phi lý)\nDừng tại <|im_end|> / EOS\n64.12% F1 | 62.19% Sub | 1.932 s/Q",
        facecolor=TEAL_LIGHT, edgecolor=TEAL, title_color=DARK, lw=1.8,
    )

    # Arrows cleanly routed along gaps (zero crossing inside boxes)
    _add_arrow(ax, 0.125, 0.65, 0.125, 0.585, "", color=SLATE)
    _add_arrow(ax, 0.032, 0.72, 0.032, 0.24, "$Q$", color=SLATE, rad=0.22, ls="--", label_offset=(-0.015, 0.0))
    _add_arrow(ax, 0.218, 0.495, 0.270, 0.495, "$V_{\\mathrm{glob}}$", color=NAVY, label_offset=(0.0, 0.025))
    _add_arrow(ax, 0.218, 0.240, 0.270, 0.440, "$E_Q$", color=NAVY, rad=-0.08, label_offset=(0.0, -0.028))
    _add_arrow(ax, 0.372, 0.390, 0.372, 0.335, "$P_{\\mathrm{lex}}$", color=TEAL, label_offset=(0.028, 0.0))
    _add_arrow(ax, 0.475, 0.240, 0.525, 0.700, "$R^*, J^*$", color=TEAL, rad=-0.06, label_offset=(0.0, 0.03))
    _add_arrow(ax, 0.622, 0.625, 0.622, 0.565, "Đạt", color=BLUE, label_offset=(0.022, 0.0))
    _add_arrow(ax, 0.622, 0.375, 0.622, 0.320, "$V_{\\mathrm{crop}}$", color=BLUE, label_offset=(0.028, 0.0))
    _add_arrow(ax, 0.720, 0.235, 0.770, 0.710, "$V_{\\mathrm{eff}}$", color=BLUE, rad=-0.06, label_offset=(0.0, 0.03))
    _add_arrow(ax, 0.870, 0.635, 0.870, 0.575, "$p^+, p^0$", color=AMBER, label_offset=(0.030, 0.0))
    _add_arrow(ax, 0.870, 0.375, 0.870, 0.320, "$z_t^*$", color=AMBER, label_offset=(0.024, 0.0))

    # Footer note
    ax.text(
        0.5,
        0.045,
        "Lưu ý kiến trúc: InternViT-300M giữ nguyên V_glob bất biến qua mọi câu hỏi trên cùng ảnh; Qwen2.5-0.5B-Instruct (24 lớp, 7:1 GQA) không bị sửa trạng thái ẩn.",
        ha="center",
        va="center",
        fontsize=8.5,
        style="italic",
        color=SLATE,
    )

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.2, facecolor="white")
    plt.close(fig)


def generate_fig2_mechanics(out_path: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2))
    fig.patch.set_facecolor("white")

    # Panel (a): Conceptual 16x16 lattice comparison (P_opt vs P_lex -> Poisson-Bregman box)
    ax = axes[0]
    rng = np.random.default_rng(7)
    grid = np.zeros((16, 16))
    # Target signboard cluster around rows 4..7, cols 5..12
    for r in range(4, 7):
        for c in range(5, 12):
            grid[r, c] = 0.75 + 0.25 * math.exp(-((r - 5.0) ** 2 / 1.5 + (c - 8.5) ** 2 / 6.0))
    # Minor distractor sign suppressed by lexical centering
    grid[11:13, 1:4] = 0.22
    grid += rng.uniform(0.0, 0.06, size=(16, 16))
    grid = np.exp((grid - grid.mean()) / (grid.std() + 1e-8))
    p_lex = grid / grid.sum()

    im = ax.imshow(p_lex, cmap="YlGnBu", interpolation="nearest", origin="upper")
    # Optimal SAT subwindow R* = (i1=3, j1=4, i2=8, j2=13) -> area = 45/256 = 0.176 <= 0.5
    rect = mpatches.Rectangle(
        (4.5 - 0.5, 3.5 - 0.5),
        8.0,
        4.0,
        linewidth=2.4,
        edgecolor=CORAL,
        facecolor="none",
        linestyle="-",
        label="Hộp tối ưu $R^*$ ($A \\leq 0.5$)",
    )
    ax.add_patch(rect)
    # Distractor optical texture marker
    rect_noise = mpatches.Rectangle(
        (0.5, 10.5),
        3.0,
        2.0,
        linewidth=1.5,
        edgecolor=AMBER,
        facecolor="none",
        linestyle="--",
        label="Nhiễu nền ($P_{\\mathrm{opt}}$ bị tắt)",
    )
    ax.add_patch(rect_noise)
    ax.set_title("(a) Phân phối $P_{\\mathrm{lex}}$ & Hộp SAT $R^*$\n(Minh họa lưới $H_g \\times W_g = 16 \\times 16$)", fontsize=10.2, fontweight="bold", color=DARK, pad=10)
    ax.set_xlabel("Chỉ số cột patch ($j$)", fontsize=9.0, color=SLATE)
    ax.set_ylabel("Chỉ số hàng patch ($i$)", fontsize=9.0, color=SLATE)
    ax.set_xticks([0, 4, 8, 12, 15])
    ax.set_yticks([0, 4, 8, 12, 15])
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7.5)
    cbar.set_label("Xác suất $P_{\\mathrm{lex}}(u)$", fontsize=8.0, color=SLATE)
    ax.legend(loc="lower right", fontsize=7.6, framealpha=0.92)

    # Panel (b): Poisson-Bregman KL Objective landscape over (Area A, Mass P)
    ax = axes[1]
    a_vals = np.linspace(0.01, 0.95, 220)
    p_vals = np.linspace(0.01, 0.99, 220)
    AA, PP = np.meshgrid(a_vals, p_vals)
    JJ = np.where((PP > AA) & (AA <= 0.5), PP * np.log(PP / AA) - (PP - AA), np.nan)
    cs = ax.contourf(AA, PP, JJ, levels=np.linspace(0.0, 1.5, 16), cmap="viridis", alpha=0.88)
    ax.contour(AA, PP, JJ, levels=[0.1, 0.3, 0.6, 1.0], colors="white", linewidths=0.8, linestyles="--")

    # Shade inadmissible regions
    ax.axvspan(0.5, 0.95, color="#CBD5E1", alpha=0.55)
    ax.fill_between(a_vals, 0, np.minimum(a_vals, 0.99), color="#E2E8F0", alpha=0.65)
    ax.plot([0.01, 0.5], [0.01, 0.5], color=CORAL, lw=2.0, ls="-", label="Biên $P(R) = A(R)$")
    ax.axvline(0.5, color=CORAL, lw=2.0, ls="--", label="Giới hạn diện tích $A(R) = 0.5$")

    ax.scatter([0.16], [0.78], color=CORAL, s=85, zorder=6, edgecolor="white", linewidth=1.2)
    ax.annotate(
        "Điểm cực đại $R^*$\n($A=0.16, P=0.78$)\n$J_{\\mathrm{Pois}}=0.614$ nats",
        xy=(0.16, 0.78),
        xytext=(0.24, 0.84),
        fontsize=8.0,
        fontweight="bold",
        color=DARK,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=CORAL, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.2),
    )
    ax.text(0.72, 0.55, "Loại bỏ:\n$A(R) > 0.5$\n(chống zoom quá rộng)", ha="center", va="center", fontsize=8.0, color=SLATE, fontweight="bold")
    ax.text(0.28, 0.14, "Loại bỏ: $P \\leq A$\n(mật độ thấp hơn nền)", ha="center", va="center", fontsize=8.0, color=SLATE)
    cbar2 = fig.colorbar(cs, ax=ax, fraction=0.046, pad=0.04)
    cbar2.ax.tick_params(labelsize=7.5)
    cbar2.set_label("$J_{\\mathrm{Pois}}(R)$ (nats)", fontsize=8.0, color=SLATE)
    ax.set_title("(b) Không gian Mục tiêu Poisson–Bregman\n$J_{\\mathrm{Pois}}(R) = P\\ln(P/A) - (P - A)$", fontsize=10.2, fontweight="bold", color=DARK, pad=10)
    ax.set_xlabel("Tỷ lệ diện tích vùng con $A(R)$", fontsize=9.0, color=SLATE)
    ax.set_ylabel("Tổng xác suất chú ý $P(R)$", fontsize=9.0, color=SLATE)
    ax.set_xlim(0.0, 0.95)
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.92)

    # Panel (c): Nyquist Magnification & Multi-Tile (min_tile_dim=112 vs 224)
    ax = axes[2]
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 10.0)
    ax.axis("off")
    ax.set_title("(c) Cổng Nyquist & Chia lưới Đa-Tile\n(min_tile_dim: 224 → 112 px, max_tiles = 3)", fontsize=10.2, fontweight="bold", color=DARK, pad=10)

    # Top scenario: Legacy min_tile_dim=224 forced (1,1)
    ax.text(0.3, 9.2, "Trước (min_tile_dim = 224 px): Khóa lưới (1, 1)", fontsize=8.8, fontweight="bold", color=CORAL)
    bg1 = mpatches.Rectangle((0.5, 5.7), 3.4, 3.0, facecolor=CORAL_LIGHT, edgecolor=CORAL, lw=1.6, linestyle="--")
    ax.add_patch(bg1)
    roi1 = mpatches.Rectangle((0.6, 6.8), 3.2, 0.8, facecolor="white", edgecolor=NAVY, lw=1.5)
    ax.add_patch(roi1)
    ax.text(2.2, 7.2, "Biển hiệu ngang\n380 × 85 px", ha="center", va="center", fontsize=7.8, fontweight="bold", color=NAVY)
    ax.text(2.2, 6.1, "Đệm vuông thừa nền\nM_crop = 1.07×", ha="center", va="center", fontsize=7.6, color=CORAL)
    ax.text(4.3, 7.2, "• Bị ép về lưới (1,1) vì Δx < 2×224\n• Chiếm 1 tile 448×448, lãng phí\n  >75% token vào nền xung quanh", ha="left", va="center", fontsize=7.9, color=SLATE, bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor=BORDER, lw=0.9))

    # Divider
    ax.plot([0.2, 9.8], [5.1, 5.1], color=BORDER, lw=1.2, ls=":")

    # Bottom scenario: FRSA-PBCF min_tile_dim=112 unlocks (3,1)
    ax.text(0.3, 4.45, "FRSA-PBCF (min_tile_dim = 112 px): Mở khóa (3, 1)", fontsize=8.8, fontweight="bold", color=TEAL)
    for k in range(3):
        tx = 0.5 + k * 1.15
        tile = mpatches.Rectangle((tx, 2.3), 1.12, 1.35, facecolor=TEAL_LIGHT, edgecolor=TEAL, lw=1.6)
        ax.add_patch(tile)
        ax.text(tx + 0.56, 2.97, f"Tile {k+1}\n448²", ha="center", va="center", fontsize=7.5, fontweight="bold", color=DARK)
    ax.text(2.22, 1.65, "M_crop = 3.20× (> M_glob) — Nét chữ tăng ~3×", ha="center", va="center", fontsize=8.0, fontweight="bold", color=TEAL)
    ax.text(4.3, 2.8, "Cổng Nyquist: giữ lại nếu M_crop > M_glob;\nbỏ qua nếu ảnh gốc đã đủ phân giải", ha="left", va="center", fontsize=8.0, color=DARK, bbox=dict(boxstyle="round,pad=0.35", facecolor=BLUE_LIGHT, edgecolor=BLUE, lw=1.0))

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.2, facecolor="white")
    plt.close(fig)


def generate_fig3_benchmark_and_pareto(stats: Dict, out_path: str) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.9), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.patch.set_facecolor("white")

    # Panel (a): Grouped Bar Chart across benchmarks
    methods = [
        "NEVFE Iter 4\n(Clean Base)",
        "MF-CD\n(ab3e9c4)",
        "IG-VFED\n(148f870)",
        "Team 3 Best\n(OG-DMFR)",
        "Team 2 Best\n(BEIT-D)",
        "Team 1 (011)\nFRSA-PBCF",
    ]
    f1_vals = [56.25, 58.50, 60.19, 60.24, 61.77, 64.12]
    sub_vals = [50.41, 61.70, 61.46, 61.37, 61.46, 62.19]
    comp_vals = [53.33, 60.10, 60.83, 60.81, 61.62, 63.16]
    em_vals = [25.86, 28.23, 31.59, 31.34, 34.12, 36.99]
    anls_vals = [48.05, 45.46, 48.86, 49.03, 51.76, 55.55]

    x = np.arange(len(methods))
    w = 0.165
    series = [
        ("Token F1", f1_vals, NAVY),
        ("Substring Match", sub_vals, TEAL),
        ("Composite (F1+Sub)/2", comp_vals, BLUE),
        ("ANLS", anls_vals, AMBER),
        ("Exact Match", em_vals, CORAL),
    ]
    for idx, (label, vals, color) in enumerate(series):
        offset = (idx - 2) * w
        bars = ax1.bar(x + offset, vals, width=w, label=label, color=color, alpha=0.92, edgecolor="white", linewidth=0.5)
        # Annotate only the champion column or key peaks to keep crisp & legible
        for b_i, b in enumerate(bars):
            if b_i == len(methods) - 1 or (idx in (0, 2) and b_i == 2):
                lbl_val = f"{vals[b_i]:.2f}" if b_i == len(methods) - 1 else f"{vals[b_i]:.1f}"
                ax1.text(
                    b.get_x() + b.get_width() / 2.0,
                    b.get_height() + 0.8,
                    lbl_val,
                    ha="center",
                    va="bottom",
                    fontsize=7.0,
                    fontweight="bold" if b_i == len(methods) - 1 else "normal",
                    color=DARK,
                    rotation=90 if (b_i == len(methods) - 1 or idx != 2) else 0,
                )

    # Highlight champion column
    ax1.axvspan(len(methods) - 1 - 0.45, len(methods) - 1 + 0.45, color=TEAL_LIGHT, alpha=0.45, zorder=0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, fontsize=8.3, fontweight="semibold", color=DARK)
    ax1.set_ylabel("Điểm số (% trên 1,222 câu hỏi Verified)", fontsize=9.5, fontweight="bold", color=DARK)
    ax1.set_ylim(0, 74)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("(a) Đối chiếu Toàn diện trên 400 Ảnh Verified (1,222 QIDs)", fontsize=10.8, fontweight="bold", color=DARK, pad=10)
    ax1.legend(loc="upper left", ncol=2, fontsize=7.8, framealpha=0.94)

    # Panel (b): Pareto Latency vs Composite across all 29 completed team runs + Anchor
    runs = stats["runs_30"]
    team_cfg = {
        1: ("Team 1 (Miền Quang học & RGB)", TEAL, "o"),
        2: ("Team 2 (Miền Giải mã Đầu ra)", BLUE, "s"),
        3: ("Team 3 (Miền Tầng ẩn Decoder)", AMBER, "^"),
    }
    for t in [1, 2, 3]:
        sub_r = [r for r in runs if r["team"] == t]
        lats = [r["latency_s"] for r in sub_r]
        comps = [r["comp"] for r in sub_r]
        lbl, col, mk = team_cfg[t]
        ax2.scatter(lats, comps, c=col, marker=mk, s=55, alpha=0.82, edgecolor="white", linewidth=0.8, label=lbl, zorder=4)

    # Plot IG-VFED anchor & highlight champions
    ax2.scatter([1.380], [60.83], c=SLATE, marker="D", s=85, edgecolor="white", linewidth=1.0, zorder=6, label="IG-VFED Anchor (148f870)")
    ax2.scatter([1.932], [63.16], c=CORAL, marker="*", s=260, edgecolor=DARK, linewidth=0.9, zorder=8, label="Vô địch: FRSA-PBCF (011)")

    # Compute Pareto frontier across Anchor + all runs (minimize latency, maximize composite)
    pts = [(1.380, 60.83)] + [(r["latency_s"], r["comp"]) for r in runs]
    pts_sorted = sorted(pts, key=lambda p: (p[0], -p[1]))
    pareto = []
    best_y = -1e9
    for px, py in pts_sorted:
        if py > best_y:
            pareto.append((px, py))
            best_y = py
    if len(pareto) >= 2:
        ax2.plot([p[0] for p in pareto], [p[1] for p in pareto], color=CORAL, linestyle="--", linewidth=1.7, alpha=0.85, zorder=5, label="Đường biên Pareto")

    ax2.axhline(60.83, color=SLATE, linestyle=":", linewidth=1.2, alpha=0.8)
    ax2.annotate(
        "Team 1 Iter 3: FRSA-PBCF (011)\n(1.932 s/Q, 63.16% Comp | 64.12% F1)",
        xy=(1.932, 63.16),
        xytext=(1.70, 63.70),
        fontsize=8.0,
        fontweight="bold",
        color=DARK,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFFBEB", edgecolor=CORAL, lw=1.1),
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.3),
        zorder=9,
    )
    ax2.annotate(
        "Team 2 Iter 7: BEIT-D\n(1.555 s/Q, 61.62%)",
        xy=(1.555, 61.62),
        xytext=(1.46, 62.32),
        fontsize=7.6,
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=BLUE, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.0),
        zorder=9,
    )
    ax2.annotate(
        "Team 2 Iter 2 (1.367s, 61.43%)",
        xy=(1.367, 61.43),
        xytext=(1.30, 62.95),
        fontsize=7.3,
        color=BLUE,
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.9),
        zorder=9,
    )
    ax2.annotate(
        "IG-VFED (1.380s, 60.83%)",
        xy=(1.380, 60.83),
        xytext=(1.45, 59.10),
        fontsize=7.5,
        color=SLATE,
        arrowprops=dict(arrowstyle="->", color=SLATE, lw=0.9),
        zorder=9,
    )
    ax2.annotate(
        "Team 3 Iter 3\n(1.328s, 59.74%)",
        xy=(1.328, 59.74),
        xytext=(1.33, 58.35),
        fontsize=7.4,
        color=AMBER,
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=0.9),
        zorder=9,
    )

    ax2.set_title("(b) Đánh đổi Độ trễ – Hiệu năng (29 Lần chạy của 3 Team)", fontsize=10.8, fontweight="bold", color=DARK, pad=10)
    ax2.set_xlabel("Độ trễ trung bình mỗi câu hỏi (giây / QID)", fontsize=9.5, fontweight="bold", color=DARK)
    ax2.set_ylabel("Điểm Composite (%) = (F1 + Substring) / 2", fontsize=9.5, fontweight="bold", color=DARK)
    ax2.set_xlim(1.26, 2.38)
    ax2.set_ylim(56.5, 64.5)
    ax2.grid(True, linestyle="--", alpha=0.38)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", fontsize=7.5, framealpha=0.94)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.2, facecolor="white")
    plt.close(fig)


def generate_fig4_ablation_and_qtypes(stats: Dict, out_path: str) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.5))
    fig.patch.set_facecolor("white")

    # Panel (a): Stage A LOO Ablation
    configs = [
        "Baseline\nIG-VFED\n(Không Zoom)",
        "Mask '101'\n(Tắt P_lex,\nBật P_opt+SAT)",
        "Mask '110'\n(Tắt SAT,\nBật P_opt+P_lex)",
        "Mask '111'\n(Bật cả 3:\nP_opt+P_lex+SAT)",
        "Mask '011'\n(Tắt P_opt:\nFRSA-PBCF Đề xuất)",
    ]
    comp_70 = [37.19, 34.50, 37.19, 38.06, 40.92]
    f1_100 = [44.17, 43.73, 44.17, 45.58, 46.56]

    x = np.arange(len(configs))
    w = 0.34
    b1 = ax1.bar(x - w / 2, comp_70, width=w, color=[SLATE, CORAL, AMBER, BLUE, TEAL], alpha=0.92, edgecolor="white", label="Composite (70-Q Held-out)")
    b2 = ax1.bar(x + w / 2, f1_100, width=w, color=[SLATE, CORAL, AMBER, BLUE, NAVY], alpha=0.65, edgecolor="white", hatch="//", label="Token F1 (100-Q Full Probe)")

    for i in range(len(configs)):
        ax1.text(x[i] - w / 2, comp_70[i] + 0.35, f"{comp_70[i]:.2f}%", ha="center", va="bottom", fontsize=7.9, fontweight="bold" if i == 4 else "normal", color=DARK)
        ax1.text(x[i] + w / 2, f1_100[i] + 0.35, f"{f1_100[i]:.2f}%", ha="center", va="bottom", fontsize=7.9, fontweight="bold" if i == 4 else "normal", color=DARK)

    ax1.axhline(37.19, color=SLATE, linestyle=":", linewidth=1.2)
    ax1.annotate(
        "+2.86 pp vs '111'\n(+3.73 pp vs Anchor)",
        xy=(4 - w / 2, 40.92),
        xytext=(2.65, 42.6),
        fontsize=8.2,
        fontweight="bold",
        color=TEAL,
        bbox=dict(boxstyle="round,pad=0.25", facecolor=TEAL_LIGHT, edgecolor=TEAL, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(configs, fontsize=8.0, color=DARK)
    ax1.set_ylabel("Điểm số Stage A (%)", fontsize=9.5, fontweight="bold", color=DARK)
    ax1.set_ylim(30, 50.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("(a) Nghiên cứu Cắt bỏ Factorial (Leave-One-Out trên Stage A)", fontsize=10.8, fontweight="bold", color=DARK, pad=10)
    ax1.legend(loc="upper left", fontsize=8.0, framealpha=0.94)

    # Panel (b): Per-Question-Type F1 Comparison (IG-VFED vs FRSA-PBCF)
    qt_order = ["where", "what_name", "number_count", "other", "which_who"]
    qt_labels = {
        "where": "Địa điểm / Ở đâu\n(n = 78)",
        "what_name": "Tên gọi / Cái gì\n(n = 341)",
        "number_count": "Số đếm / Số lượng\n(n = 114)",
        "other": "Câu hỏi khác\n(n = 369)",
        "which_who": "Loại nào / Ai\n(n = 320)",
    }
    ig_qt = stats["per_question_type_ig_vfed"]
    fr_qt = stats["per_question_type_frsa_pbcf"]

    y = np.arange(len(qt_order))[::-1]
    h = 0.34
    ig_vals = [ig_qt[k]["f1"] for k in qt_order]
    fr_vals = [fr_qt[k]["f1"] for k in qt_order]

    ax2.barh(y + h / 2, ig_vals, height=h, color=SLATE, alpha=0.75, label="IG-VFED (148f870)")
    ax2.barh(y - h / 2, fr_vals, height=h, color=TEAL, alpha=0.95, label="FRSA-PBCF ('011')")

    for yi, igv, frv in zip(y, ig_vals, fr_vals):
        delta = frv - igv
        ax2.text(igv + 0.5, yi + h / 2, f"{igv:.2f}%", va="center", ha="left", fontsize=8.0, color=SLATE)
        ax2.text(frv + 0.5, yi - h / 2, f"{frv:.2f}% (+{delta:.2f} pp)", va="center", ha="left", fontsize=8.1, fontweight="bold", color=TEAL)

    ax2.set_yticks(y)
    ax2.set_yticklabels([qt_labels[k] for k in qt_order], fontsize=8.5, fontweight="semibold", color=DARK)
    ax2.set_xlabel("Token F1 Verified (%)", fontsize=9.5, fontweight="bold", color=DARK)
    ax2.set_xlim(45, 83)
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("(b) Token F1 theo Loại Câu hỏi (Cải thiện đồng đều cả 5 nhóm)", fontsize=10.8, fontweight="bold", color=DARK, pad=10)
    ax2.legend(loc="lower right", fontsize=8.2, framealpha=0.94)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.2, facecolor="white")
    plt.close(fig)


def generate_fig5_dataset_and_errors(stats: Dict, out_path: str) -> None:
    fig = plt.figure(figsize=(15.5, 6.2))
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.15], height_ratios=[1.0, 1.0], wspace=0.25, hspace=0.42)

    # Panel (a) Left: 448px-scaled Answer Region Height Histogram
    ax_a = fig.add_subplot(gs[:, 0])
    vals = np.array(stats["dataset_400"]["scaled_448_h_values"])
    clipped = np.clip(vals, 0, 110)
    bins = np.arange(0, 115, 4)
    counts, edges, patches = ax_a.hist(clipped, bins=bins, edgecolor="white", linewidth=0.7, alpha=0.9)
    for left, p in zip(edges[:-1], patches):
        if left < 12:
            p.set_facecolor(CORAL)
        elif left < 16:
            p.set_facecolor(AMBER)
        else:
            p.set_facecolor(NAVY)

    n_lt12 = int(np.sum(vals < 12))
    n_lt16 = int(np.sum(vals < 16))
    med_h = float(np.median(vals))

    ax_a.axvspan(0, 16, color=CORAL_LIGHT, alpha=0.35, zorder=0)
    ax_a.axvline(16.0, color=CORAL, linestyle="--", linewidth=1.6)
    ax_a.axvline(med_h, color=TEAL, linestyle="-.", linewidth=1.8)
    ax_a.annotate(
        f"Vùng nguy hiểm <16 px:\n{n_lt16}/1,222 vùng (27.4%)\n(<12 px: {n_lt12} vùng / 13.7%)",
        xy=(12.0, 168),
        xytext=(34.0, 174),
        ha="left",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color=CORAL,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=CORAL, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.2),
    )
    ax_a.text(
        34.0,
        136,
        f"Trung vị: {med_h:.1f} px\n(Trên lưới 448×448)",
        ha="left",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color=TEAL,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=TEAL, lw=1.0),
    )
    ax_a.text(
        106,
        max(counts) * 0.42,
        f"Gộp ≥110 px\n({int(np.sum(vals >= 110))} vùng)",
        ha="right",
        va="bottom",
        fontsize=7.5,
        color=SLATE,
    )
    ax_a.set_title("(a) Phân bố Chiều cao Đáp án trên Tile 448×448\n(400 Ảnh Verified — 1,222 Vùng Đáp án)", fontsize=10.5, fontweight="bold", color=DARK, pad=10)
    ax_a.set_xlabel("Chiều cao hộp đáp án sau thu phóng về 448×448 (pixel)", fontsize=9.2, fontweight="bold", color=DARK)
    ax_a.set_ylabel("Số lượng vùng câu hỏi (QIDs)", fontsize=9.2, fontweight="bold", color=DARK)
    ax_a.set_xlim(0, 112)
    ax_a.set_ylim(0, 198)
    ax_a.grid(axis="y", linestyle="--", alpha=0.38)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    # Panel (b) Top-Right: Failure Taxonomy Shift across 3 checkpoints
    ax_b = fig.add_subplot(gs[0, 1])
    tax = stats["taxonomy_cmp"]
    cats = ["MATCHED", "PRIOR_HALLUCINATION", "GLYPH_CONFUSION", "TRUNCATION"]
    cat_labels = ["Khớp hoàn toàn\n(MATCHED)", "Ảo giác tiền nghiệm\n(PRIOR_HALLUC.)", "Nhầm dấu/ký tự\n(GLYPH_CONF.)", "Cắt cụt\n(TRUNCATION)"]
    ckpts = [
        ("MF-CD (ab3e9c4)", SLATE),
        ("IG-VFED (148f870)", BLUE),
        ("FRSA-PBCF (011)", TEAL),
    ]
    x = np.arange(len(cats))
    w = 0.25
    for idx, (cname, col) in enumerate(ckpts):
        vals_c = [tax[cname].get(k, 0) for k in cats]
        bars = ax_b.bar(x + (idx - 1) * w, vals_c, width=w, color=col, alpha=0.9, label=cname, edgecolor="white")
        for b, v in zip(bars, vals_c):
            ax_b.text(b.get_x() + b.get_width() / 2.0, v + 8, str(v), ha="center", va="bottom", fontsize=7.6, fontweight="bold" if idx == 2 else "normal", color=DARK)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(cat_labels, fontsize=8.0, color=DARK)
    ax_b.set_ylabel("Số QIDs (Tổng 1,222)", fontsize=8.8, fontweight="bold", color=DARK)
    ax_b.set_ylim(0, 670)
    ax_b.grid(axis="y", linestyle="--", alpha=0.38)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.set_title("(b) Chuyển dịch Phân loại Lỗi Forensic (PREAMBLE_ECHO = 0 ở cả 3 mốc)", fontsize=10.2, fontweight="bold", color=DARK, pad=8)
    ax_b.legend(loc="upper right", fontsize=7.6, framealpha=0.94)

    # Panel (c) Bottom-Right: CLASS_A..CLASS_E comparison on probe_100
    ax_c = fig.add_subplot(gs[1, 1])
    cls_names = ["CLASS_A", "CLASS_B", "CLASS_C", "CLASS_D", "CLASS_E"]
    cls_labels = ["CLASS_A\nChữ siêu nhỏ\n(n=30)", "CLASS_B\nBối cảnh rõ\n(n=35)", "CLASS_C\nĐa biển hiệu\n(n=12)", "CLASS_D\nBiểu mẫu/Dài\n(n=20)", "CLASS_E\nBối cảnh khó\n(n=3)"]
    # Verified from probe_100_manifest & predictions.jsonl
    mfcd_cls = [15.60, 62.88, 42.09, 45.58, 36.23]
    ig_cls = [stats["per_class_cmp"]["IG-VFED"][c]["f1"] for c in cls_names]
    fr_cls = [stats["per_class_cmp"]["FRSA-PBCF"][c]["f1"] for c in cls_names]

    xc = np.arange(len(cls_names))
    for idx, (lbl, vals_k, col) in enumerate([
        ("MF-CD (ab3e9c4)", mfcd_cls, SLATE),
        ("IG-VFED (148f870)", ig_cls, BLUE),
        ("FRSA-PBCF (011)", fr_cls, TEAL),
    ]):
        bars = ax_c.bar(xc + (idx - 1) * w, vals_k, width=w, color=col, alpha=0.9, label=lbl, edgecolor="white")
        for b, v in zip(bars, vals_k):
            ax_c.text(b.get_x() + b.get_width() / 2.0, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold" if idx == 2 else "normal", color=DARK)

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(cls_labels, fontsize=7.8, color=DARK)
    ax_c.set_ylabel("Token F1 (%)", fontsize=8.8, fontweight="bold", color=DARK)
    ax_c.set_ylim(0, 78)
    ax_c.grid(axis="y", linestyle="--", alpha=0.38)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.set_title("(c) Hiệu năng theo Lớp Độ khó (probe_100: CLASS_A tăng 18.99% → 25.40%)", fontsize=10.2, fontweight="bold", color=DARK, pad=8)

    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.2, facecolor="white")
    plt.close(fig)


def main() -> None:
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    out_dir = os.path.join(repo_root, "docs", "figures", "frsa_pbcf_011")
    os.makedirs(out_dir, exist_ok=True)

    stats_path = os.path.join(
        r"C:\Users\Admin\.gemini\antigravity\brain\dafc6cc9-2365-441b-af4a-a99dfe867834\scratch",
        "paper_verified_stats.json",
    )
    with open(stats_path, "r", encoding="utf-8") as f:
        stats = json.load(f)

    generate_fig1_architecture(os.path.join(out_dir, "fig1_architecture_pipeline.png"))
    generate_fig2_mechanics(os.path.join(out_dir, "fig2_foveation_nyquist_mechanics.png"))
    generate_fig3_benchmark_and_pareto(stats, os.path.join(out_dir, "fig3_benchmark_comparison_and_pareto.png"))
    generate_fig4_ablation_and_qtypes(stats, os.path.join(out_dir, "fig4_ablation_and_question_types.png"))
    generate_fig5_dataset_and_errors(stats, os.path.join(out_dir, "fig5_dataset_distribution_and_errors.png"))
    print("Generated 5 figures in:", out_dir)


if __name__ == "__main__":
    main()
