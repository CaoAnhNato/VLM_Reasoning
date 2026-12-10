# -*- coding: utf-8 -*-
"""
Isotropic GazeEarth warping, native cropping, smooth matched-geometry counterfactual,
and blind mean-RGB construction for R-FOVEA (`experiments/rel_fovea/`).

All geometry operations preserve exact (W, H) canvas parity where required,
use inference-only tensor ops, and enforce zero glyph distortion (s_x == s_y)
inside the focused region box_tilde.
"""

from dataclasses import dataclass
import math
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import gaussian_filter
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class IsotropicWarpKnots:
    """Piecewise-linear 1D knot specification for an isotropic GazeEarth warp."""

    x_knots_out: Tuple[float, ...]
    x_knots_in: Tuple[float, ...]
    y_knots_out: Tuple[float, ...]
    y_knots_in: Tuple[float, ...]
    scale: float
    scale_x: float
    scale_y: float
    out_box: Tuple[float, float, float, float]
    in_box: Tuple[float, float, float, float]
    is_identity: bool


def _to_rgb(image: Image.Image) -> Image.Image:
    if not isinstance(image, Image.Image):
        raise TypeError(f"Expected PIL.Image.Image, got {type(image).__name__}")
    w, h = image.size
    if w < 1 or h < 1:
        raise ValueError(f"Image dimensions must be >= 1x1, got {w}x{h}")
    return image.convert("RGB") if image.mode != "RGB" else image


def _parse_float_box(
    box: Sequence[float],
    width: int,
    height: int,
    name: str = "box_tilde",
) -> Tuple[float, float, float, float]:
    if len(box) != 4:
        raise ValueError(f"{name} must have length 4, got {len(box)}")
    vals: List[float] = []
    for v in box:
        if isinstance(v, bool):
            raise ValueError(f"{name} elements must be numeric, got bool")
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"{name} contains non-finite coordinate: {box!r}")
        vals.append(fv)

    raw_x1, raw_y1, raw_x2, raw_y2 = vals
    if raw_x2 <= raw_x1 or raw_y2 <= raw_y1:
        raise ValueError(f"{name} must have x2 > x1 and y2 > y1, got {box!r}")

    x1 = max(0.0, min(float(width), raw_x1))
    y1 = max(0.0, min(float(height), raw_y1))
    x2 = max(0.0, min(float(width), raw_x2))
    y2 = max(0.0, min(float(height), raw_y2))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(
            f"{name} is empty after clamping to [0, {width}]x[0, {height}]: {box!r}"
        )
    return (x1, y1, x2, y2)


def _parse_int_box(
    box: Sequence[float],
    width: int,
    height: int,
    name: str = "box_tilde",
) -> Tuple[int, int, int, int]:
    if len(box) != 4:
        raise ValueError(f"{name} must have length 4, got {len(box)}")
    vals: List[float] = []
    for v in box:
        if isinstance(v, bool):
            raise ValueError(f"{name} elements must be numeric, got bool")
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"{name} contains non-finite coordinate: {box!r}")
        vals.append(fv)

    raw_x1, raw_y1, raw_x2, raw_y2 = vals
    if raw_x2 <= raw_x1 or raw_y2 <= raw_y1:
        raise ValueError(f"{name} must have x2 > x1 and y2 > y1, got {box!r}")

    x1 = max(0, min(width, int(math.floor(raw_x1))))
    y1 = max(0, min(height, int(math.floor(raw_y1))))
    x2 = max(0, min(width, int(math.ceil(raw_x2))))
    y2 = max(0, min(height, int(math.ceil(raw_y2))))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(
            f"{name} is empty after clamping to [0, {width}]x[0, {height}]: {box!r}"
        )
    return (x1, y1, x2, y2)


def _dedup_strict_knots(
    knots_out: Sequence[float],
    knots_in: Sequence[float],
    extent: float,
    eps: float = 1e-9,
) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    """
    Remove zero-length boundary intervals so both output and input knot sequences
    are strictly increasing on [0.0, extent] while preserving C0 interior transitions.
    """
    out_clean: List[float] = [0.0]
    in_clean: List[float] = [0.0]
    for k_out, k_in in zip(knots_out[1:-1], knots_in[1:-1]):
        if (
            k_out > out_clean[-1] + eps
            and k_out < extent - eps
            and k_in > in_clean[-1] + eps
            and k_in < extent - eps
        ):
            out_clean.append(float(k_out))
            in_clean.append(float(k_in))
    out_clean.append(float(extent))
    in_clean.append(float(extent))
    return (tuple(out_clean), tuple(in_clean))


def compute_isotropic_warp_knots(
    W: int,
    H: int,
    box_tilde: Sequence[float],
    beta_max: float = 0.65,
) -> IsotropicWarpKnots:
    """
    Compute exact piecewise-linear isotropic warp knots for canvas (W, H) and focus box.

    Guarantees:
      - Strictly increasing x/y knots covering [0, W] and [0, H]
      - Exact C^0 continuity at knot boundaries
      - Isotropic magnification s_x == s_y inside box_tilde (zero glyph distortion)
    """
    if isinstance(W, bool) or isinstance(H, bool):
        raise ValueError(f"W and H must be integers >= 1, got ({W!r}, {H!r})")
    W_int = int(W)
    H_int = int(H)
    if W_int < 1 or H_int < 1:
        raise ValueError(f"W and H must be >= 1, got ({W_int}, {H_int})")

    if isinstance(beta_max, bool):
        raise ValueError(f"beta_max must be a float in (0.0, 1.0], got {beta_max!r}")
    beta = float(beta_max)
    if not math.isfinite(beta) or not (0.0 < beta <= 1.0):
        raise ValueError(f"beta_max must be finite in (0.0, 1.0], got {beta_max!r}")

    x1, y1, x2, y2 = _parse_float_box(box_tilde, W_int, H_int, name="box_tilde")
    w_r = x2 - x1
    h_r = y2 - y1
    Wf = float(W_int)
    Hf = float(H_int)

    s = max(1.0, min((beta * Wf) / w_r, (beta * Hf) / h_r))
    if s <= 1.0 + 1e-6:
        x_knots = _dedup_strict_knots([0.0, x1, x2, Wf], [0.0, x1, x2, Wf], Wf)
        y_knots = _dedup_strict_knots([0.0, y1, y2, Hf], [0.0, y1, y2, Hf], Hf)
        return IsotropicWarpKnots(
            x_knots_out=x_knots[0],
            x_knots_in=x_knots[1],
            y_knots_out=y_knots[0],
            y_knots_in=y_knots[1],
            scale=1.0,
            scale_x=1.0,
            scale_y=1.0,
            out_box=(x1, y1, x2, y2),
            in_box=(x1, y1, x2, y2),
            is_identity=True,
        )

    w_out = min(Wf, s * w_r)
    h_out = min(Hf, s * h_r)
    scale_x = w_out / w_r
    scale_y = h_out / h_r

    p_left = x1
    p_right = Wf - x2
    p_tot_x = p_left + p_right
    m_x = Wf - w_out
    if p_tot_x > 0.0:
        x1_out = m_x * (p_left / p_tot_x)
        x2_out = x1_out + w_out
    else:
        x1_out = 0.0
        x2_out = Wf

    p_top = y1
    p_bottom = Hf - y2
    p_tot_y = p_top + p_bottom
    m_y = Hf - h_out
    if p_tot_y > 0.0:
        y1_out = m_y * (p_top / p_tot_y)
        y2_out = y1_out + h_out
    else:
        y1_out = 0.0
        y2_out = Hf

    x_knots_out, x_knots_in = _dedup_strict_knots(
        [0.0, x1_out, x2_out, Wf],
        [0.0, x1, x2, Wf],
        Wf,
    )
    y_knots_out, y_knots_in = _dedup_strict_knots(
        [0.0, y1_out, y2_out, Hf],
        [0.0, y1, y2, Hf],
        Hf,
    )

    return IsotropicWarpKnots(
        x_knots_out=x_knots_out,
        x_knots_in=x_knots_in,
        y_knots_out=y_knots_out,
        y_knots_in=y_knots_in,
        scale=float(s),
        scale_x=float(scale_x),
        scale_y=float(scale_y),
        out_box=(float(x1_out), float(y1_out), float(x2_out), float(y2_out)),
        in_box=(float(x1), float(y1), float(x2), float(y2)),
        is_identity=False,
    )


def warp_fovea_isotropic(
    image: Image.Image,
    box_tilde: Sequence[float],
    beta_max: float = 0.65,
) -> Image.Image:
    """
    Apply isotropic piecewise-linear GazeEarth homeomorphism Phi_R on RGB image.

    Preserves exact (W, H) canvas size and exact aspect ratio inside box_tilde
    (s_x == s_y), while smoothly compressing peripheral margins outside box_tilde.
    """
    rgb = _to_rgb(image)
    W, H = rgb.size
    knots = compute_isotropic_warp_knots(W, H, box_tilde, beta_max=beta_max)
    if knots.is_identity:
        return rgb.copy()

    x_centers_out = np.arange(W, dtype=np.float64) + 0.5
    y_centers_out = np.arange(H, dtype=np.float64) + 0.5
    src_x = np.interp(x_centers_out, knots.x_knots_out, knots.x_knots_in) - 0.5
    src_y = np.interp(y_centers_out, knots.y_knots_out, knots.y_knots_in) - 0.5

    norm_x = (2.0 * (src_x + 0.5) / float(W) - 1.0).astype(np.float32)
    norm_y = (2.0 * (src_y + 0.5) / float(H) - 1.0).astype(np.float32)

    gx = torch.from_numpy(norm_x).view(1, 1, W).expand(1, H, W)
    gy = torch.from_numpy(norm_y).view(1, H, 1).expand(1, H, W)
    grid = torch.stack((gx, gy), dim=-1)  # [1, H, W, 2]

    arr = np.asarray(rgb, dtype=np.float32)
    img_t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]

    with torch.no_grad():
        warped = F.grid_sample(
            img_t,
            grid,
            mode="bicubic",
            padding_mode="border",
            align_corners=False,
        )
        warped_u8 = warped.squeeze(0).permute(1, 2, 0).clamp(0.0, 255.0).round().to(torch.uint8).cpu().numpy()

    return Image.fromarray(warped_u8, mode="RGB")


def crop_native_padded(image: Image.Image, box_tilde: Sequence[float]) -> Image.Image:
    """Validate and clamp box_tilde inside [0, W] x [0, H] and return native-resolution RGB crop."""
    rgb = _to_rgb(image)
    W, H = rgb.size
    x1, y1, x2, y2 = _parse_int_box(box_tilde, W, H, name="box_tilde")
    return rgb.crop((x1, y1, x2, y2))


def _cosine_edge_ramp(length: int, pad_start: int, pad_end: int) -> np.ndarray:
    """
    Smooth 1D C^1 ramp on [0, length) that equals 1.0 inside [pad_start, length - pad_end)
    and smoothly tapers to ~0.0 at the outer boundary pixels 0 and length - 1.
    """
    ramp = np.ones(length, dtype=np.float32)
    if pad_start > 0:
        d = np.arange(pad_start, dtype=np.float32) + 0.5
        t = np.clip(d / float(pad_start), 0.0, 1.0)
        ramp[:pad_start] *= 0.5 * (1.0 - np.cos(np.pi * t))
    if pad_end > 0:
        d = np.arange(pad_end, dtype=np.float32) + 0.5
        t = np.clip(d / float(pad_end), 0.0, 1.0)
        ramp[length - pad_end :] *= (0.5 * (1.0 - np.cos(np.pi * t)))[::-1]
    return ramp


def make_smooth_counterfactual(
    image: Image.Image,
    box_tilde: Sequence[float],
    core_box: Optional[Sequence[float]] = None,
) -> Image.Image:
    """
    Construct smooth matched-geometry counterfactual V_{0 \\ R_tilde_1} with exact (W, H) parity.

    Pixels strictly outside box_tilde are 100% bit-identical to the RGB input image.
    Inside box_tilde, high-frequency text contrast is attenuated via Gaussian blur
    (sigma = max(1.0, max(w, h) / 4.0)) and smoothly feathered inside box_tilde
    (feather_sigma = max(1.0, 0.08 * min(w, h))) with zero hard boundary edges.
    """
    rgb = _to_rgb(image)
    W, H = rgb.size
    x1, y1, x2, y2 = _parse_int_box(box_tilde, W, H, name="box_tilde")
    w = x2 - x1
    h = y2 - y1

    sigma = max(1.0, float(max(w, h)) / 4.0)
    feather_sigma = max(1.0, 0.08 * float(min(w, h)))
    v_blur = rgb.filter(ImageFilter.GaussianBlur(radius=sigma))

    use_core = False
    ix1 = x1
    iy1 = y1
    ix2 = x2
    iy2 = y2
    if core_box is not None:
        cx1, cy1, cx2, cy2 = _parse_int_box(core_box, W, H, name="core_box")
        if (
            cx2 > cx1
            and cy2 > cy1
            and (cx1 - x1) >= 2
            and (cy1 - y1) >= 2
            and (x2 - cx2) >= 2
            and (y2 - cy2) >= 2
        ):
            ix1, iy1, ix2, iy2 = cx1, cy1, cx2, cy2
            use_core = True

    if not use_core:
        shrink_x = max(1, int(round(0.15 * float(w)))) if w >= 3 else 0
        shrink_y = max(1, int(round(0.15 * float(h)))) if h >= 3 else 0
        ix1 = x1 + shrink_x
        ix2 = x2 - shrink_x
        if ix2 <= ix1:
            mid_x = (x1 + x2) // 2
            ix1 = mid_x
            ix2 = min(x2, mid_x + 1)
        iy1 = y1 + shrink_y
        iy2 = y2 - shrink_y
        if iy2 <= iy1:
            mid_y = (y1 + y2) // 2
            iy1 = mid_y
            iy2 = min(y2, mid_y + 1)

    m_hard = np.zeros((H, W), dtype=np.float32)
    m_hard[iy1:iy2, ix1:ix2] = 1.0
    m_blur = gaussian_filter(m_hard, sigma=feather_sigma, mode="constant", cval=0.0).astype(np.float32)

    # Strictly zero outside box_tilde
    m_blur[:y1, :] = 0.0
    m_blur[y2:, :] = 0.0
    m_blur[:, :x1] = 0.0
    m_blur[:, x2:] = 0.0

    pad_l = ix1 - x1
    pad_r = x2 - ix2
    pad_t = iy1 - y1
    pad_b = y2 - iy2
    min_pad = min(pad_l, pad_r, pad_t, pad_b)

    m_sub = m_blur[y1:y2, x1:x2]
    if use_core and min_pad > 2.0 * feather_sigma:
        core_min = float(m_blur[iy1:iy2, ix1:ix2].min())
        denom = core_min if core_min > 1e-6 else float(m_sub.max())
    else:
        denom = float(m_sub.max())

    if denom > 1e-6:
        m_sub = np.clip(m_sub / denom, 0.0, 1.0)
    else:
        m_sub = np.ones((h, w), dtype=np.float32)

    # Smooth boundary taper inside box_tilde \ inner_box so M -> 0.0 smoothly at box_tilde boundary
    ramp_x = _cosine_edge_ramp(w, pad_l, pad_r)
    ramp_y = _cosine_edge_ramp(h, pad_t, pad_b)
    m_sub = np.clip(m_sub * (ramp_y[:, None] * ramp_x[None, :]), 0.0, 1.0)

    v0_u8 = np.asarray(rgb, dtype=np.uint8)
    v_blur_f = np.asarray(v_blur, dtype=np.float32)
    out_u8 = v0_u8.copy()

    v0_sub_f = v0_u8[y1:y2, x1:x2].astype(np.float32)
    vb_sub_f = v_blur_f[y1:y2, x1:x2]
    alpha = m_sub[..., None]
    comp_sub = alpha * vb_sub_f + (1.0 - alpha) * v0_sub_f
    out_u8[y1:y2, x1:x2] = np.clip(np.rint(comp_sub), 0.0, 255.0).astype(np.uint8)

    return Image.fromarray(out_u8, mode="RGB")


def build_blind_mean_rgb(image: Image.Image) -> Image.Image:
    """Return a solid RGB image of exact (W, H) filled with channel-wise rounded mean RGB."""
    rgb = _to_rgb(image)
    W, H = rgb.size
    arr = np.asarray(rgb, dtype=np.float64)
    mean_vals = arr.mean(axis=(0, 1))
    mean_rgb = tuple(int(np.clip(round(float(c)), 0, 255)) for c in mean_vals)
    return Image.new("RGB", (W, H), mean_rgb)
