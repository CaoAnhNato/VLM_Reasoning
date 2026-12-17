# -*- coding: utf-8 -*-
"""
Zero-OOM Middle-Band Post-RoPE Relative-Attention Localization (`experiments/rel_fovea/localization.py`).

Implements:
  - Model-agnostic decoder layer & RoPE unwrapping (`InternVLChatModel`, `Qwen2_5_VL`, `Cohere2`, generic VLMs)
  - Visual grid span extraction (Vintern thumbnail exclusion, Qwen2.5-VL `image_grid_thw`, multi-tile SigLIP)
  - Query content token span isolation
  - Zero-OOM read-only post-RoPE `Q_q @ K_all^T` forward hook on upper-middle layers (`0.58L..0.83L`) with full-row causal softmax
  - `Rel-Att` (`A_q / (A_gen + 1e-6)`), parameter-free spatial entropy head weighting, 3x3 Gaussian smoothing, and `tau_sal` / `p_ctx` region extraction

Hard invariants:
  - `sdpa` / `flash_attention_2` remains active on ALL layers (NEVER enables `output_attentions` or `"eager"`).
  - Runs strictly inside `torch.inference_mode()` with zero gradient tracking.
  - Zero regex substitutions, zero hardcoded stopword sets.
"""

from contextlib import contextmanager
from dataclasses import dataclass, field
import inspect
import math
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import scipy.ndimage
import torch
import torch.nn as nn
import torch.nn.functional as F

GENERIC_PROMPT = "Write a general description of the image."


@dataclass
class DecoderComponents:
    arch_family: str  # "internvl" | "qwen2_5_vl" | "cohere2" | "generic_vlm"
    layers: Sequence[nn.Module]
    rotary_emb: Optional[nn.Module]
    mrope_section: Optional[List[int]]
    apply_rope_fn: Optional[Callable]
    use_interleaved_rope: bool


@dataclass
class VisualGridSpec:
    vis_grid_indices: torch.Tensor
    grid_shape: Tuple[int, int]  # (h_g, w_g)
    gx: int = 1
    gy: int = 1
    t_g: int = 1
    tile_side: Optional[int] = None


@dataclass
class AttentionResult:
    saliency_map: torch.Tensor       # [h_g, w_g] float32 min-max normalized S_hat in [0, 1]
    image_size: Tuple[int, int]      # (W, H)
    grid_shape: Tuple[int, int]      # (h_g, w_g)
    middle_layers: List[int]         # e.g. [8, 12, 16]
    alpha_vis_mean: float            # Mean post-softmax visual attention mass across (l, h)
    kept_head_ratio: float           # Fraction of (l, h) heads with w_{l,h} > 0
    diagnostics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RegionProposal:
    r1: List[int]                    # Unpadded primary region [x1, y1, x2, y2]
    r1_tilde: List[int]              # Padded primary region [x1, y1, x2, y2]
    r2: Optional[List[int]]          # Unpadded disjoint secondary region (if any)
    r2_tilde: Optional[List[int]]    # Padded disjoint secondary region (if any)
    r1_mass: float
    r2_mass: float


# ==============================================================================
# KV-CACHE KEY ACCESS & ROPE HELPERS
# ==============================================================================


def get_kv_layer_keys(past_kv: Any, layer_idx: int) -> torch.Tensor:
    """
    Read key tensor `[B, H_kv, T_total, head_dim]` from `past_kv` cleanly across
    `transformers >= 5.0` (`DynamicCache.layers[i].keys`), legacy `DynamicCache.key_cache[i]`,
    and tuple/list caches.
    """
    if past_kv is None:
        raise ValueError("past_kv is None")
    layers = getattr(past_kv, "layers", None)
    if layers is not None:
        layer_obj = layers[layer_idx]
        keys = getattr(layer_obj, "keys", None)
        if keys is None:
            keys = getattr(layer_obj, "key", None)
        if isinstance(keys, torch.Tensor):
            return keys
    key_cache = getattr(past_kv, "key_cache", None)
    if key_cache is not None:
        keys = key_cache[layer_idx]
        if isinstance(keys, torch.Tensor):
            return keys
    if isinstance(past_kv, (tuple, list)):
        layer_pair = past_kv[layer_idx]
        if isinstance(layer_pair, (tuple, list)) and len(layer_pair) >= 1 and isinstance(layer_pair[0], torch.Tensor):
            return layer_pair[0]
    raise TypeError(f"Unsupported past_key_values structure for layer {layer_idx}: {type(past_kv).__name__}")


def _rotate_half_standard(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def _rotate_half_interleaved(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def _extract_mrope_section(model: Any, layer0: nn.Module) -> Optional[List[int]]:
    candidates: List[Any] = []
    attn = getattr(layer0, "self_attn", None)
    attn_cfg = getattr(attn, "config", None)
    model_cfg = getattr(model, "config", None)
    text_cfg = getattr(model_cfg, "text_config", None)

    for cfg_obj in (attn_cfg, text_cfg, model_cfg):
        if cfg_obj is None:
            continue
        for attr in ("rope_parameters", "rope_scaling"):
            val = getattr(cfg_obj, attr, None)
            if isinstance(val, Mapping) and "mrope_section" in val:
                candidates.append(val["mrope_section"])
        direct = getattr(cfg_obj, "mrope_section", None)
        if direct is not None:
            candidates.append(direct)

    for sec in candidates:
        if isinstance(sec, (list, tuple)) and len(sec) == 3:
            return [int(s) for s in sec]
    return None


def _discover_apply_rope_fn(layer0: nn.Module) -> Optional[Callable]:
    attn = getattr(layer0, "self_attn", None)
    if attn is None:
        return None
    try:
        mod = inspect.getmodule(attn)
    except Exception:
        mod = None
    if mod is None:
        return None
    fn = getattr(mod, "apply_rotary_pos_emb", None)
    if not callable(fn):
        return None
    try:
        sig = inspect.signature(fn)
        # Exclude multimodal RoPE helper that requires mrope_section as a positional arg
        if "mrope_section" in sig.parameters:
            param = sig.parameters["mrope_section"]
            if param.default is inspect.Parameter.empty:
                return None
    except Exception:
        pass
    return fn


def _is_nonempty_layer_seq(obj: Any) -> bool:
    if obj is None or isinstance(obj, (str, bytes)):
        return False
    try:
        return len(obj) > 0
    except TypeError:
        return False


def resolve_decoder_components(model: Any) -> DecoderComponents:
    """
    Resolve decoder transformer layers, RoPE module, and architecture metadata across
    `InternVLChatModel`, `Qwen2_5_VL` / `Qwen2VL` / `EraX-VL`, `Cohere2` (`aya-vision`),
    and generic HF causal VLMs. Raises `RuntimeError` if layers cannot be resolved.
    """
    if model is None:
        raise RuntimeError("Cannot resolve decoder components from None model")

    cls_name = type(model).__name__.lower()
    cfg = getattr(model, "config", None)
    model_type = str(getattr(cfg, "model_type", "") or "").lower()
    text_cfg = getattr(cfg, "text_config", None)
    text_model_type = str(getattr(text_cfg, "model_type", "") or "").lower()

    layers: Optional[Sequence[nn.Module]] = None
    rotary_emb: Optional[nn.Module] = None
    matched_path: Optional[str] = None

    # Check candidate paths in SPEC order:
    # 1. model.language_model.model.layers (and fallback model.language_model.layers)
    # 2. model.model.language_model.layers
    # 3. model.model.layers
    # 4. model.layers
    lm = getattr(model, "language_model", None)
    if lm is not None:
        lm_inner = getattr(lm, "model", None)
        if lm_inner is not None and _is_nonempty_layer_seq(getattr(lm_inner, "layers", None)):
            layers = lm_inner.layers
            rotary_emb = getattr(lm_inner, "rotary_emb", None)
            matched_path = "language_model.model.layers"
        elif _is_nonempty_layer_seq(getattr(lm, "layers", None)):
            layers = lm.layers
            rotary_emb = getattr(lm, "rotary_emb", None)
            matched_path = "language_model.layers"

    if layers is None:
        inner = getattr(model, "model", None)
        if inner is not None:
            inner_lm = getattr(inner, "language_model", None)
            if inner_lm is not None and _is_nonempty_layer_seq(getattr(inner_lm, "layers", None)):
                layers = inner_lm.layers
                rotary_emb = getattr(inner_lm, "rotary_emb", None) or getattr(inner, "rotary_emb", None)
                matched_path = "model.language_model.layers"
            elif _is_nonempty_layer_seq(getattr(inner, "layers", None)):
                layers = inner.layers
                rotary_emb = getattr(inner, "rotary_emb", None)
                matched_path = "model.layers"

    if layers is None and _is_nonempty_layer_seq(getattr(model, "layers", None)):
        layers = model.layers
        rotary_emb = getattr(model, "rotary_emb", None)
        matched_path = "layers"

    if layers is None or len(layers) == 0:
        raise RuntimeError(
            f"Failed to resolve non-empty decoder layers on model {type(model).__name__} "
            f"(model_type={model_type!r})"
        )

    layer0 = layers[0]
    attn0 = getattr(layer0, "self_attn", None)
    if rotary_emb is None and attn0 is not None:
        rotary_emb = getattr(attn0, "rotary_emb", None)

    attn0_name = type(attn0).__name__.lower() if attn0 is not None else ""
    mrope_section = _extract_mrope_section(model, layer0)

    is_cohere2 = (
        "cohere" in model_type
        or "cohere" in text_model_type
        or "cohere" in cls_name
        or "cohere" in attn0_name
    )
    is_internvl = (
        "internvl" in cls_name
        or "internvl" in model_type
        or (matched_path is not None and matched_path.startswith("language_model.") and hasattr(model, "extract_feature"))
        or (matched_path is not None and matched_path.startswith("language_model.") and not is_cohere2)
    )
    is_qwen_vl = (
        "qwen2_5_vl" in model_type
        or "qwen2_vl" in model_type
        or "qwen2_5_vl" in cls_name
        or "qwen2vl" in cls_name
        or "erax" in model_type
        or mrope_section is not None
    )

    if is_cohere2:
        arch_family = "cohere2"
    elif is_internvl and not is_qwen_vl:
        arch_family = "internvl"
        mrope_section = None
    elif is_qwen_vl:
        arch_family = "qwen2_5_vl"
    else:
        arch_family = "generic_vlm"

    use_interleaved = arch_family == "cohere2"
    apply_rope_fn = _discover_apply_rope_fn(layer0)

    return DecoderComponents(
        arch_family=arch_family,
        layers=layers,
        rotary_emb=rotary_emb,
        mrope_section=mrope_section,
        apply_rope_fn=apply_rope_fn,
        use_interleaved_rope=use_interleaved,
    )


def get_middle_band_indices(num_layers: int) -> List[int]:
    """Return sorted unique upper-middle layer indices (`round(f * L)` for `f in (0.58, 0.67, 0.75, 0.83)`) clamped to `[0, L-1]`."""
    n = int(num_layers)
    if n <= 0:
        raise ValueError(f"num_layers must be > 0, got {num_layers}")
    return sorted({max(0, min(n - 1, round(f * n))) for f in (0.58, 0.67, 0.75, 0.83)})


# ==============================================================================
# VISUAL GRID & QUERY SPAN EXTRACTION
# ==============================================================================


def _find_closest_aspect_ratio_grid(
    aspect_ratio: float,
    target_ratios: Sequence[Tuple[int, int]],
    width: int,
    height: int,
    image_size: int = 448,
) -> Tuple[int, int]:
    best_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for r in target_ratios:
        target_ar = r[0] / r[1]
        diff = abs(aspect_ratio - target_ar)
        if diff < best_diff:
            best_diff = diff
            best_ratio = r
        elif diff == best_diff and area > 0.5 * image_size * image_size * r[0] * r[1]:
            best_ratio = r
    return best_ratio


def _factor_tiles_for_aspect(k: int, aspect_ratio: float) -> Tuple[Tuple[int, int], float]:
    best_pair = (k, 1)
    best_err = float("inf")
    for gy in range(1, int(math.isqrt(k)) + 1):
        if k % gy == 0:
            gx = k // gy
            for cand_gx, cand_gy in ((gx, gy), (gy, gx)):
                err = abs((cand_gx / cand_gy) - aspect_ratio)
                if err < best_err:
                    best_err = err
                    best_pair = (cand_gx, cand_gy)
    return best_pair, best_err


def _resolve_generic_image_token_id(model: Any, tokenizer: Any = None) -> Optional[int]:
    cfg = getattr(model, "config", None)
    for obj in (cfg, getattr(cfg, "vision_config", None), model):
        if obj is None:
            continue
        for attr in ("image_token_id", "image_token_index", "img_context_token_id"):
            val = getattr(obj, attr, None)
            if isinstance(val, int) and val >= 0:
                return int(val)
    if tokenizer is not None and hasattr(tokenizer, "convert_tokens_to_ids"):
        unk_id = getattr(tokenizer, "unk_token_id", None)
        for tok in ("<image>", "<|image|>", "<IMG_CONTEXT>", "<|image_pad|>"):
            tid = tokenizer.convert_tokens_to_ids(tok)
            if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                return int(tid)
    return None


def extract_visual_grid_spec(
    model: Any,
    input_ids: torch.Tensor,
    image_size: Tuple[int, int],
    *,
    tokenizer: Any = None,
    image_grid_thw: Optional[torch.Tensor] = None,
    gx_gy: Optional[Tuple[int, int]] = None,
    num_image_token: Optional[int] = None,
    arch_family: Optional[str] = None,
    has_thumbnail: Optional[bool] = None,
) -> VisualGridSpec:
    """
    Extract 1D visual grid token indices (excluding any trailing thumbnail tile) and
    2D `(h_g, w_g)` spatial geometry across Vintern, Qwen2.5-VL/EraX-VL, and multi-tile SigLIP VLMs.
    """
    if input_ids.dim() != 2 or input_ids.shape[0] != 1:
        raise ValueError(f"Expected input_ids shape [1, seq_len], got {tuple(input_ids.shape)}")

    img_w = max(1, int(image_size[0]))
    img_h = max(1, int(image_size[1]))
    aspect_ratio = img_w / float(img_h)
    cfg = getattr(model, "config", None)

    eff_arch = arch_family
    if eff_arch is None:
        if image_grid_thw is not None:
            eff_arch = "qwen2_5_vl"
        elif gx_gy is not None or hasattr(model, "num_image_token") or "internvl" in type(model).__name__.lower():
            eff_arch = "internvl"
        else:
            eff_arch = "generic_vlm"

    # 1. Qwen2.5-VL / Qwen2VL / EraX-VL
    if eff_arch == "qwen2_5_vl" or image_grid_thw is not None:
        img_tok_id = getattr(cfg, "image_token_id", None)
        if not isinstance(img_tok_id, int) or img_tok_id < 0:
            raise RuntimeError(f"Missing or invalid model.config.image_token_id: {img_tok_id!r}")
        if image_grid_thw is None or image_grid_thw.numel() < 3:
            raise RuntimeError("Qwen2.5-VL / Qwen2VL requires valid image_grid_thw")

        vis_idx = (input_ids[0] == int(img_tok_id)).nonzero(as_tuple=False).squeeze(-1)
        thw = image_grid_thw[0] if image_grid_thw.dim() >= 2 else image_grid_thw
        t_g, h_raw, w_raw = int(thw[0].item()), int(thw[1].item()), int(thw[2].item())
        vis_cfg = getattr(cfg, "vision_config", None)
        merge = int(getattr(vis_cfg, "spatial_merge_size", 2) or 2)
        if h_raw % merge != 0 or w_raw % merge != 0:
            raise RuntimeError(f"image_grid_thw {(t_g, h_raw, w_raw)} not divisible by spatial_merge_size={merge}")
        h_g = h_raw // merge
        w_g = w_raw // merge
        expected = t_g * h_g * w_g
        if int(vis_idx.numel()) != expected:
            raise RuntimeError(
                f"Visual token count mismatch for Qwen grid_thw={(t_g, h_raw, w_raw)} merge={merge}: "
                f"found {int(vis_idx.numel())}, expected {expected}"
            )
        return VisualGridSpec(
            vis_grid_indices=vis_idx,
            grid_shape=(h_g, w_g),
            gx=1,
            gy=1,
            t_g=t_g,
            tile_side=None,
        )

    # 2. Vintern (InternVLChatModel)
    if eff_arch == "internvl":
        img_ctx_id: Optional[int] = None
        if tokenizer is not None and hasattr(tokenizer, "convert_tokens_to_ids"):
            unk_id = getattr(tokenizer, "unk_token_id", None)
            tid = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
            if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                img_ctx_id = int(tid)
        if img_ctx_id is None:
            cand_id = getattr(model, "img_context_token_id", None)
            if isinstance(cand_id, int) and cand_id >= 0:
                img_ctx_id = int(cand_id)
        if img_ctx_id is None:
            raise RuntimeError("Failed to resolve <IMG_CONTEXT> token id for Vintern/InternVL model")

        all_vis = (input_ids[0] == img_ctx_id).nonzero(as_tuple=False).squeeze(-1)
        n_tok = int(num_image_token or getattr(model, "num_image_token", 256) or 256)
        side = math.isqrt(n_tok)
        if side * side != n_tok:
            raise RuntimeError(f"Vintern num_image_token={n_tok} is not a perfect square")

        if gx_gy is not None:
            gx, gy = int(gx_gy[0]), int(gx_gy[1])
        else:
            max_patch = int(getattr(cfg, "max_dynamic_patch", 6) or 6)
            vis_cfg = getattr(cfg, "vision_config", None)
            force_sz = int(getattr(cfg, "force_image_size", None) or getattr(vis_cfg, "image_size", None) or 448)
            target_ratios = sorted(
                {
                    (i, j)
                    for n in range(1, max_patch + 1)
                    for i in range(1, n + 1)
                    for j in range(1, n + 1)
                    if 1 <= i * j <= max_patch
                },
                key=lambda x: x[0] * x[1],
            )
            gx, gy = _find_closest_aspect_ratio_grid(aspect_ratio, target_ratios, img_w, img_h, force_sz)

        grid_tokens = gx * gy * n_tok
        if int(all_vis.numel()) < grid_tokens or grid_tokens <= 0:
            raise RuntimeError(
                f"Insufficient Vintern visual tokens: found {int(all_vis.numel())}, "
                f"expected >= {grid_tokens} (gx={gx}, gy={gy}, num_image_token={n_tok})"
            )

        # Strictly exclude trailing thumbnail tile when (gx * gy > 1) -> all_vis[:gx * gy * n_tok]
        vis_grid_indices = all_vis[:grid_tokens]
        h_g = gy * side
        w_g = gx * side
        return VisualGridSpec(
            vis_grid_indices=vis_grid_indices,
            grid_shape=(h_g, w_g),
            gx=gx,
            gy=gy,
            t_g=1,
            tile_side=side,
        )

    # 3. Generic Multi-Tile / Square Grid Fallback (e.g., SigLIP / Cohere2 aya-vision-8b)
    img_tok_id = _resolve_generic_image_token_id(model, tokenizer)
    if img_tok_id is None:
        raise RuntimeError("Failed to resolve image_token_id for generic VLM visual grid extraction")

    vis_all = (input_ids[0] == img_tok_id).nonzero(as_tuple=False).squeeze(-1)
    n_tot = int(vis_all.numel())
    if n_tot <= 0:
        raise RuntimeError(f"No visual tokens found in input_ids for image_token_id={img_tok_id}")

    side_sq = math.isqrt(n_tot)
    if side_sq * side_sq == n_tot and has_thumbnail is not True:
        return VisualGridSpec(
            vis_grid_indices=vis_all,
            grid_shape=(side_sq, side_sq),
            gx=1,
            gy=1,
            t_g=1,
            tile_side=None,
        )

    best_candidate: Optional[Tuple[float, int, int, int, int]] = None  # (score, side, k, gx, gy)
    for side in (16, 14, 24, 27, 12):
        tile_tokens = side * side
        if n_tot % tile_tokens != 0:
            continue
        n_tiles = n_tot // tile_tokens
        if n_tiles < 1:
            continue

        options: List[Tuple[int, bool]] = []
        if has_thumbnail is True:
            if n_tiles >= 2:
                options.append((n_tiles - 1, True))
        elif has_thumbnail is False:
            options.append((n_tiles, False))
        else:
            if n_tiles >= 2:
                options.append((n_tiles - 1, True))
            options.append((n_tiles, False))

        for k, thumb in options:
            if k < 1:
                continue
            (cand_gx, cand_gy), err = _factor_tiles_for_aspect(k, aspect_ratio)
            # Slightly prefer trailing-thumbnail decomposition when aspect error ties
            tie_penalty = 0.0 if thumb else 0.05
            score = err + tie_penalty
            if best_candidate is None or score < best_candidate[0]:
                best_candidate = (score, side, k, cand_gx, cand_gy)

    if best_candidate is not None:
        _, side, k, gx, gy = best_candidate
        vis_grid_indices = vis_all[: k * side * side]
        return VisualGridSpec(
            vis_grid_indices=vis_grid_indices,
            grid_shape=(gy * side, gx * side),
            gx=gx,
            gy=gy,
            t_g=1,
            tile_side=side,
        )

    raise RuntimeError(f"Unresolvable non-grid visual token count N_tot={n_tot} for {type(model).__name__}")


def _find_subsequence(haystack: Sequence[int], needle: Sequence[int], start: int = 0) -> Optional[Tuple[int, int]]:
    n_len = len(needle)
    if n_len == 0 or len(haystack) - start < n_len:
        return None
    for idx in range(start, len(haystack) - n_len + 1):
        if all(haystack[idx + j] == needle[j] for j in range(n_len)):
            return idx, idx + n_len
    return None


def find_query_token_indices(
    input_ids: torch.Tensor,
    vis_indices: torch.Tensor,
    tokenizer: Any = None,
    query_text: str = "",
    *,
    prefix_before_query_ids: Optional[Sequence[int]] = None,
    full_with_query_ids: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    """
    Locate 0-based token indices belonging solely to `query_text.strip()` inside `input_ids[0]`,
    strictly after all visual tokens and strictly before the assistant turn header/tail.
    """
    if input_ids.dim() != 2 or input_ids.shape[0] != 1:
        raise ValueError(f"Expected input_ids shape [1, seq_len], got {tuple(input_ids.shape)}")

    seq_len = int(input_ids.shape[1])
    ids_list = [int(x) for x in input_ids[0].tolist()]
    last_vis = int(vis_indices.max().item()) if vis_indices.numel() > 0 else -1
    min_start = last_vis + 1

    if min_start >= seq_len:
        raise RuntimeError(f"No tokens exist after last visual token index {last_vis} (seq_len={seq_len})")

    # 1. Exact prefix tokenization diff (handles BPE boundary shifts cleanly)
    if prefix_before_query_ids is not None and full_with_query_ids is not None:
        p_ids = [int(x) for x in prefix_before_query_ids]
        f_ids = [int(x) for x in full_with_query_ids]
        lcp = 0
        limit = min(len(p_ids), len(f_ids))
        while lcp < limit and p_ids[lcp] == f_ids[lcp]:
            lcp += 1
        q_slice = f_ids[lcp:]
        if q_slice:
            found = _find_subsequence(ids_list, q_slice, start=min_start)
            if found is not None:
                return torch.arange(found[0], found[1], dtype=torch.long, device=input_ids.device)
            # If prefix length directly aligns inside unpadded sequence
            if lcp >= min_start and len(f_ids) <= seq_len and len(f_ids) > lcp:
                return torch.arange(lcp, len(f_ids), dtype=torch.long, device=input_ids.device)

    # 2. Direct subsequence match of query_text tokens after last visual token
    q_clean = str(query_text or "").strip()
    if q_clean and tokenizer is not None and hasattr(tokenizer, "encode"):
        best_span: Optional[Tuple[int, int]] = None
        for variant in (q_clean, " " + q_clean, "\n" + q_clean):
            try:
                toks = [int(x) for x in tokenizer.encode(variant, add_special_tokens=False)]
            except TypeError:
                toks = [int(x) for x in tokenizer.encode(variant)]
            if not toks:
                continue
            match = _find_subsequence(ids_list, toks, start=min_start)
            if match is not None and (best_span is None or (match[1] - match[0]) > (best_span[1] - best_span[0])):
                best_span = match
        if best_span is not None:
            return torch.arange(best_span[0], best_span[1], dtype=torch.long, device=input_ids.device)

    # 3. Turn-boundary fallback: all text tokens strictly between visual end and assistant turn header
    vis_end_ids: set = set()
    turn_end_ids: set = set()
    if tokenizer is not None:
        unk_id = getattr(tokenizer, "unk_token_id", None)
        eos_id = getattr(tokenizer, "eos_token_id", None)
        if isinstance(eos_id, int) and eos_id >= 0:
            turn_end_ids.add(eos_id)
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if isinstance(pad_id, int) and pad_id >= 0:
            turn_end_ids.add(pad_id)
        if hasattr(tokenizer, "convert_tokens_to_ids"):
            for tok in ("</img>", "<|vision_end|>", "<|image_end|>"):
                tid = tokenizer.convert_tokens_to_ids(tok)
                if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                    vis_end_ids.add(tid)
            for tok in ("<|im_end|>", "<|eot_id|>", "<|END_OF_TURN_TOKEN|>", "<|im_start|>", "<|START_OF_TURN_TOKEN|>"):
                tid = tokenizer.convert_tokens_to_ids(tok)
                if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                    turn_end_ids.add(tid)

    cur_start = min_start
    while cur_start < seq_len and ids_list[cur_start] in vis_end_ids:
        cur_start += 1

    cur_end = cur_start
    while cur_end < seq_len and ids_list[cur_end] not in turn_end_ids:
        cur_end += 1

    if cur_end > cur_start:
        return torch.arange(cur_start, cur_end, dtype=torch.long, device=input_ids.device)

    if min_start < seq_len:
        return torch.arange(min_start, seq_len, dtype=torch.long, device=input_ids.device)

    raise RuntimeError("Failed to find non-empty query token span")


# ==============================================================================
# ZERO-OOM READ-ONLY POST-ROPE Q_q @ K_all^T HOOK
# ==============================================================================


def _resolve_attn_head_dims(attn_module: nn.Module, hidden_dim: int) -> Tuple[int, int, int]:
    cfg = getattr(attn_module, "config", None)
    num_heads = getattr(attn_module, "num_heads", None) or getattr(cfg, "num_attention_heads", None)
    num_kv_heads = getattr(attn_module, "num_key_value_heads", None) or getattr(cfg, "num_key_value_heads", None)
    head_dim = getattr(attn_module, "head_dim", None) or getattr(cfg, "head_dim", None)

    q_proj = getattr(attn_module, "q_proj", None)
    k_proj = getattr(attn_module, "k_proj", None)
    q_out = int(getattr(q_proj, "out_features", 0) or 0)
    k_out = int(getattr(k_proj, "out_features", 0) or 0)

    if num_heads is None:
        if q_out > 0 and head_dim is not None:
            num_heads = q_out // int(head_dim)
        else:
            raise RuntimeError(f"Cannot infer num_heads on {type(attn_module).__name__}")
    num_heads = int(num_heads)

    if head_dim is None:
        head_dim = (q_out // num_heads) if q_out > 0 else (hidden_dim // num_heads)
    head_dim = int(head_dim)

    if num_kv_heads is None:
        num_kv_heads = (k_out // head_dim) if k_out > 0 else num_heads
    num_kv_heads = int(num_kv_heads)

    return num_heads, num_kv_heads, head_dim


def _project_qk_raw(
    attn_module: nn.Module,
    hidden_states: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    bsz, q_len, _ = hidden_states.shape
    if hasattr(attn_module, "q_proj") and hasattr(attn_module, "k_proj"):
        q_raw = attn_module.q_proj(hidden_states).view(bsz, q_len, num_heads, head_dim).transpose(1, 2)
        k_raw = attn_module.k_proj(hidden_states).view(bsz, q_len, num_kv_heads, head_dim).transpose(1, 2)
    elif hasattr(attn_module, "wqkv"):
        # InternLM2 fused QKV fallback
        qkv = attn_module.wqkv(hidden_states)
        n_groups = num_heads // num_kv_heads
        qkv = qkv.view(bsz, q_len, num_kv_heads, n_groups + 2, head_dim)
        q_raw = qkv[:, :, :, :n_groups, :].reshape(bsz, q_len, num_heads, head_dim).transpose(1, 2)
        k_raw = qkv[:, :, :, n_groups, :].transpose(1, 2)
    else:
        raise RuntimeError(f"Attention module {type(attn_module).__name__} lacks q_proj/k_proj or wqkv")

    q_norm = getattr(attn_module, "q_norm", None)
    if callable(q_norm):
        q_raw = q_norm(q_raw)
    k_norm = getattr(attn_module, "k_norm", None)
    if callable(k_norm):
        k_raw = k_norm(k_raw)
    return q_raw, k_raw


def _apply_rope_tensor(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    components: DecoderComponents,
) -> torch.Tensor:
    """Apply 3D M-RoPE or 1D standard/interleaved/native RoPE to `[B, H, L, head_dim]`."""
    if cos.dim() == 4 and components.mrope_section is not None:
        sec = [s * 2 for s in components.mrope_section]
        cos_m = torch.cat([m[i % 3] for i, m in enumerate(cos.split(sec, dim=-1))], dim=-1).unsqueeze(1)
        sin_m = torch.cat([m[i % 3] for i, m in enumerate(sin.split(sec, dim=-1))], dim=-1).unsqueeze(1)
        return (x * cos_m) + (_rotate_half_standard(x) * sin_m)

    if components.apply_rope_fn is not None:
        try:
            out = components.apply_rope_fn(x, x, cos, sin)
            if isinstance(out, (tuple, list)):
                return out[0]
            if isinstance(out, torch.Tensor):
                return out
        except Exception:
            pass

    cos_1 = cos.unsqueeze(1) if cos.dim() == 3 else cos
    sin_1 = sin.unsqueeze(1) if sin.dim() == 3 else sin
    rot_fn = _rotate_half_interleaved if components.use_interleaved_rope else _rotate_half_standard
    return (x * cos_1) + (rot_fn(x) * sin_1)


def _compute_rotary_cos_sin(
    rotary_emb: Optional[nn.Module],
    hidden_states: torch.Tensor,
    position_ids: Optional[torch.Tensor],
    kv_offset: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if rotary_emb is None:
        raise RuntimeError("rotary_emb is required when position_embeddings is absent and RoPE is active")
    bsz, q_len, _ = hidden_states.shape
    if position_ids is None:
        pos_ids = torch.arange(kv_offset, kv_offset + q_len, device=hidden_states.device, dtype=torch.long).unsqueeze(0)
    else:
        pos_ids = position_ids.to(device=hidden_states.device)
    try:
        out = rotary_emb(hidden_states, pos_ids)
    except TypeError:
        out = rotary_emb(hidden_states, seq_len=kv_offset + q_len)
    if not isinstance(out, (tuple, list)) or len(out) < 2:
        raise RuntimeError(f"rotary_emb returned unexpected output type: {type(out).__name__}")
    return out[0], out[1]


def _extract_padding_mask(
    explicit_padding_mask: Optional[torch.Tensor],
    attention_mask: Any,
    t_total: int,
) -> Optional[torch.Tensor]:
    if explicit_padding_mask is not None:
        return explicit_padding_mask[0, :t_total] == 0
    if isinstance(attention_mask, torch.Tensor):
        if attention_mask.dim() == 2 and attention_mask.shape[1] >= t_total:
            return attention_mask[0, :t_total] == 0
        if attention_mask.dim() == 4 and attention_mask.shape[-1] >= t_total:
            # 4D additive causal/pad mask: check last query row
            row = attention_mask[0, 0, -1, :t_total]
            return ~torch.isfinite(row) | (row < -1e4)
    return None


def _extract_layer_attn_map(
    layer_idx: int,
    attn_module: nn.Module,
    args: Tuple[Any, ...],
    kwargs: Dict[str, Any],
    components: DecoderComponents,
    grid_spec: VisualGridSpec,
    q_abs_positions: torch.Tensor,
    seq_len: int,
    explicit_padding_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute post-RoPE `[H_q, h_g, w_g]` visual attention map inside read-only hook."""
    hidden_states = kwargs.get("hidden_states")
    if hidden_states is None and len(args) > 0:
        hidden_states = args[0]
    if hidden_states is None or not isinstance(hidden_states, torch.Tensor):
        raise RuntimeError(f"Hook at layer {layer_idx} received no hidden_states tensor")
    if hidden_states.dim() != 3 or hidden_states.shape[0] != 1:
        raise RuntimeError(f"Expected hidden_states shape [1, q_len, D], got {tuple(hidden_states.shape)}")

    q_len = int(hidden_states.shape[1])
    hidden_dim = int(hidden_states.shape[2])
    attention_mask = kwargs.get("attention_mask")
    position_ids = kwargs.get("position_ids")
    past_key_values = kwargs.get("past_key_values")
    if past_key_values is None:
        past_key_values = kwargs.get("past_key_value")
    position_embeddings = kwargs.get("position_embeddings")

    kv_offset = max(0, int(seq_len) - q_len)
    q_abs = q_abs_positions.to(device=hidden_states.device, dtype=torch.long)
    q_local = q_abs - kv_offset
    if bool((q_local < 0).any()) or bool((q_local >= q_len).any()):
        raise RuntimeError(
            f"Query token indices {q_abs.tolist()} out of bounds for hidden_states q_len={q_len}, kv_offset={kv_offset}"
        )

    num_heads, num_kv_heads, head_dim = _resolve_attn_head_dims(attn_module, hidden_dim)
    q_raw, k_raw = _project_qk_raw(attn_module, hidden_states, num_heads, num_kv_heads, head_dim)
    q_q_raw = q_raw[:, :, q_local, :]  # [1, H_q, |Q|, head_dim]

    skip_rope = (getattr(attn_module, "use_rope", True) is False) or (
        components.arch_family == "cohere2" and getattr(attn_module, "sliding_window", None) is None
    )

    cos = sin = None
    if not skip_rope:
        if position_embeddings is not None:
            cos, sin = position_embeddings[0], position_embeddings[1]
        else:
            layer_rotary = getattr(attn_module, "rotary_emb", None) or components.rotary_emb
            cos, sin = _compute_rotary_cos_sin(layer_rotary, hidden_states, position_ids, kv_offset)

        cos_q = cos[..., q_local, :]
        sin_q = sin[..., q_local, :]
        q_q = _apply_rope_tensor(q_q_raw, cos_q, sin_q, components)
    else:
        q_q = q_q_raw

    if past_key_values is not None:
        k_all = get_kv_layer_keys(past_key_values, layer_idx)
    elif not skip_rope:
        assert cos is not None and sin is not None
        k_all = _apply_rope_tensor(k_raw, cos, sin, components)
    else:
        k_all = k_raw

    num_kv_groups = max(1, num_heads // max(1, num_kv_heads))
    if num_kv_groups > 1:
        k_all = k_all.repeat_interleave(num_kv_groups, dim=1)

    scaling = float(getattr(attn_module, "scaling", head_dim ** -0.5))
    logits = torch.matmul(q_q.float(), k_all.float().transpose(-2, -1)) * scaling  # [1, H_q, |Q|, T_total]

    t_total = int(logits.shape[-1])
    key_pos = torch.arange(t_total, device=logits.device, dtype=torch.long).view(1, -1)
    causal_block = key_pos > q_abs.view(-1, 1)  # [|Q|, T_total]
    logits = logits.masked_fill(causal_block.unsqueeze(0).unsqueeze(0), float("-inf"))

    pad_block = _extract_padding_mask(explicit_padding_mask, attention_mask, t_total)
    if pad_block is not None and bool(pad_block.any()):
        logits = logits.masked_fill(pad_block.to(logits.device).view(1, 1, 1, t_total), float("-inf"))

    # Full-row softmax over 0..t_abs BEFORE slicing visual tokens
    probs = F.softmax(logits, dim=-1)
    vis_idx = grid_spec.vis_grid_indices.to(probs.device)
    vis_probs = probs[0, :, :, vis_idx].mean(dim=1)  # [H_q, N_v]

    h_g, w_g = grid_spec.grid_shape
    if grid_spec.tile_side is not None:
        s = int(grid_spec.tile_side)
        a_map = (
            vis_probs.reshape(num_heads, grid_spec.gy, grid_spec.gx, s, s)
            .permute(0, 1, 3, 2, 4)
            .reshape(num_heads, h_g, w_g)
        )
    elif grid_spec.t_g > 1:
        a_map = vis_probs.reshape(num_heads, grid_spec.t_g, h_g, w_g).mean(dim=1)
    else:
        a_map = vis_probs.reshape(num_heads, h_g, w_g)

    a_map = a_map.detach().float().cpu()
    if bool(torch.isnan(a_map).any()) or bool(torch.isinf(a_map).any()):
        raise RuntimeError(f"Captured attention map at layer {layer_idx} contains NaN or Inf")

    del logits, probs, q_q, k_all, q_raw, k_raw, q_q_raw
    return a_map


@contextmanager
def attach_rel_attention_hooks(
    components: DecoderComponents,
    middle_layers: Sequence[int],
    grid_spec: VisualGridSpec,
    q_abs_positions: torch.Tensor,
    seq_len: int,
    padding_mask: Optional[torch.Tensor] = None,
) -> Iterator[Dict[int, torch.Tensor]]:
    """
    Attach read-only post-RoPE forward hooks ONLY on `middle_layers` inside a guaranteed cleanup
    context. Never mutates `_attn_implementation` or enables `output_attentions`.
    """
    captured: Dict[int, torch.Tensor] = {}
    handles: List[Any] = []

    def _make_hook(l_idx: int) -> Callable:
        def _hook(module: nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any], output: Any) -> None:
            del output
            with torch.inference_mode():
                captured[l_idx] = _extract_layer_attn_map(
                    layer_idx=l_idx,
                    attn_module=module,
                    args=args,
                    kwargs=kwargs or {},
                    components=components,
                    grid_spec=grid_spec,
                    q_abs_positions=q_abs_positions,
                    seq_len=seq_len,
                    explicit_padding_mask=padding_mask,
                )

        return _hook

    try:
        for l_idx in middle_layers:
            layer = components.layers[l_idx]
            attn_mod = getattr(layer, "self_attn", None)
            if attn_mod is None:
                raise RuntimeError(f"Decoder layer {l_idx} has no self_attn attribute")
            handles.append(attn_mod.register_forward_hook(_make_hook(int(l_idx)), with_kwargs=True))
        yield captured
    finally:
        for h in handles:
            try:
                h.remove()
            except Exception:
                pass


def validate_captured_attention_maps(
    captured: Mapping[int, torch.Tensor],
    middle_layers: Sequence[int],
) -> None:
    """Fail-loud validation that every selected middle-band layer produced a finite map."""
    missing = [int(l) for l in middle_layers if int(l) not in captured]
    if missing:
        raise RuntimeError(f"Middle-band attention hooks missed layers: {missing}")
    for l_idx in middle_layers:
        t = captured[int(l_idx)]
        if bool(torch.isnan(t).any()) or bool(torch.isinf(t).any()):
            raise RuntimeError(f"Captured attention map at layer {l_idx} contains NaNs/Infs")


# ==============================================================================
# REL-ATT FUSION, SPATIAL ENTROPY HEAD WEIGHTING & REGION EXTRACTION
# ==============================================================================


def compute_rel_attention_map(
    a_q_by_layer: Mapping[int, torch.Tensor],
    a_gen_by_layer: Optional[Mapping[int, torch.Tensor]],
    image_size: Tuple[int, int],
    grid_shape: Tuple[int, int],
    middle_layers: Optional[Sequence[int]] = None,
    use_relative_attention: bool = True,
) -> AttentionResult:
    """
    Compute `Rel-Att` = `A_q / (A_gen + 1e-6)` (or raw `A_q` when `use_relative_attention=False`)
    with parameter-free spatial entropy head weights `w_{l,h} = max(0, log N_v - H(R_{l,h}))`,
    3x3 Gaussian smoothing, and min-max normalization onto `[0, 1]`.
    """
    if middle_layers is not None:
        layers_used = [int(l) for l in middle_layers]
    elif use_relative_attention and a_gen_by_layer is not None:
        layers_used = sorted(set(int(k) for k in a_q_by_layer.keys()) & set(int(k) for k in a_gen_by_layer.keys()))
    else:
        layers_used = sorted(int(k) for k in a_q_by_layer.keys())
    if not layers_used:
        raise RuntimeError("No middle-band layers available for Rel-Att computation")

    for l_idx in layers_used:
        if l_idx not in a_q_by_layer:
            raise RuntimeError(f"Layer {l_idx} missing from a_q_by_layer")
        if use_relative_attention and (a_gen_by_layer is None or l_idx not in a_gen_by_layer):
            raise RuntimeError(f"Layer {l_idx} missing from a_gen_by_layer")

    h_g, w_g = int(grid_shape[0]), int(grid_shape[1])
    n_v = max(1, h_g * w_g)
    log_nv = math.log(n_v)

    weighted_sum = torch.zeros((h_g, w_g), dtype=torch.float32)
    unweighted_sum = torch.zeros((h_g, w_g), dtype=torch.float32)
    w_total = 0.0
    active_norm_count = 0
    kept_heads = 0
    total_heads = 0
    alpha_vis_vals: List[float] = []

    for l_idx in layers_used:
        aq = a_q_by_layer[l_idx].detach().float().cpu()
        if aq.dim() != 3 or aq.shape[1:] != (h_g, w_g):
            raise RuntimeError(
                f"Shape mismatch at layer {l_idx}: A_q={tuple(aq.shape)}, expected (*, {h_g}, {w_g})"
            )
        if use_relative_attention:
            assert a_gen_by_layer is not None
            ag = a_gen_by_layer[l_idx].detach().float().cpu()
            if aq.shape != ag.shape:
                raise RuntimeError(
                    f"Shape mismatch at layer {l_idx}: A_q={tuple(aq.shape)}, A_gen={tuple(ag.shape)}, "
                    f"expected (*, {h_g}, {w_g})"
                )
            rel = aq / (ag + 1e-6)
        else:
            rel = aq
        num_heads = int(rel.shape[0])
        for h_idx in range(num_heads):
            total_heads += 1
            alpha_vis_vals.append(float(aq[h_idx].sum().item()))
            r_lh = rel[h_idx]
            s_lh = float(r_lh.sum().item())
            if s_lh > 1e-12:
                p_lh = r_lh / s_lh
                unweighted_sum = unweighted_sum + p_lh
                active_norm_count += 1
                ent = -float((p_lh * torch.log(torch.clamp(p_lh, min=1e-12))).sum().item())
                w_lh = max(0.0, log_nv - ent)
                if w_lh > 0.0:
                    kept_heads += 1
                    weighted_sum = weighted_sum + (w_lh * p_lh)
                    w_total += w_lh

    if w_total > 1e-12:
        fused = weighted_sum / w_total
    elif active_norm_count > 0:
        fused = unweighted_sum / float(active_norm_count)
    else:
        fused = torch.full((h_g, w_g), 1.0 / float(n_v), dtype=torch.float32)

    if h_g >= 2 and w_g >= 2:
        gauss_k = torch.tensor(
            [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3) / 16.0
        fused = F.conv2d(fused.unsqueeze(0).unsqueeze(0), gauss_k, padding=1).squeeze(0).squeeze(0)

    s_min = float(fused.min().item())
    s_max = float(fused.max().item())
    s_hat = torch.clamp((fused - s_min) / (s_max - s_min + 1e-12), 0.0, 1.0).float()

    alpha_vis_mean = float(sum(alpha_vis_vals) / max(1, len(alpha_vis_vals)))
    kept_head_ratio = float(kept_heads / max(1, total_heads))

    return AttentionResult(
        saliency_map=s_hat,
        image_size=(int(image_size[0]), int(image_size[1])),
        grid_shape=(h_g, w_g),
        middle_layers=list(layers_used),
        alpha_vis_mean=alpha_vis_mean,
        kept_head_ratio=kept_head_ratio,
        diagnostics={
            "total_heads": total_heads,
            "kept_heads": kept_heads,
            "active_norm_heads": active_norm_count,
            "w_total": w_total,
        },
    )


def _bbox_iou(box_a: Sequence[int], box_b: Sequence[int]) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a]
    bx1, by1, bx2, by2 = [float(v) for v in box_b]
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def _pad_bbox(box: Sequence[int], image_w: int, image_h: int, p_ctx: float) -> List[int]:
    x1, y1, x2, y2 = [int(v) for v in box]
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    pad_x = int(round(float(p_ctx) * bw))
    pad_y = int(round(float(p_ctx) * bh))
    px1 = max(0, x1 - pad_x)
    py1 = max(0, y1 - pad_y)
    px2 = min(image_w, x2 + pad_x)
    py2 = min(image_h, y2 + pad_y)
    if px2 <= px1:
        px1 = max(0, min(px1, image_w - 1))
        px2 = min(image_w, px1 + 1)
    if py2 <= py1:
        py1 = max(0, min(py1, image_h - 1))
        py2 = min(image_h, py1 + 1)
    return [px1, py1, px2, py2]


def extract_regions(
    saliency_map: torch.Tensor,
    image_w: int,
    image_h: int,
    tau_sal: float,
    p_ctx: float,
) -> RegionProposal:
    """
    Threshold normalized `saliency_map` at `tau_sal`, label 8-connected components,
    extract primary region `R_1` and optional disjoint secondary region `R_2`
    (`mass >= 0.5 * mass(R_1)` AND `IoU(R_1, R_2) < 0.2`), and pad by `p_ctx`.
    """
    w = max(1, int(image_w))
    h = max(1, int(image_h))
    s_np = saliency_map.detach().cpu().float().numpy()
    if s_np.ndim != 2:
        raise ValueError(f"Expected 2D saliency_map [h_g, w_g], got shape {s_np.shape}")
    h_g, w_g = s_np.shape

    mask = s_np >= float(tau_sal)
    if not bool(mask.any()):
        flat_idx = int(np.argmax(s_np))
        u_star, v_star = divmod(flat_idx, w_g)
        mask[u_star, v_star] = True

    labeled, num_features = scipy.ndimage.label(mask, structure=np.ones((3, 3), dtype=np.int32))
    components: List[Tuple[float, List[int]]] = []
    for comp_id in range(1, int(num_features) + 1):
        comp_mask = labeled == comp_id
        ys, xs = np.where(comp_mask)
        if ys.size == 0:
            continue
        mass_i = float(s_np[comp_mask].sum())
        gx1, gy1 = int(xs.min()), int(ys.min())
        gx2, gy2 = int(xs.max()) + 1, int(ys.max()) + 1

        x1 = max(0, min(w - 1, int(math.floor(gx1 * w / w_g))))
        y1 = max(0, min(h - 1, int(math.floor(gy1 * h / h_g))))
        x2 = min(w, max(x1 + 1, int(math.ceil(gx2 * w / w_g))))
        y2 = min(h, max(y1 + 1, int(math.ceil(gy2 * h / h_g))))
        components.append((mass_i, [x1, y1, x2, y2]))

    if not components:
        r1 = [0, 0, w, h]
        r1_tilde = _pad_bbox(r1, w, h, p_ctx)
        return RegionProposal(r1=r1, r1_tilde=r1_tilde, r2=None, r2_tilde=None, r1_mass=0.0, r2_mass=0.0)

    components.sort(key=lambda item: (-item[0], item[1][1], item[1][0]))
    r1_mass, r1 = components[0]
    r1_tilde = _pad_bbox(r1, w, h, p_ctx)

    r2: Optional[List[int]] = None
    r2_tilde: Optional[List[int]] = None
    r2_mass = 0.0
    for mass_j, box_j in components[1:]:
        if mass_j >= 0.5 * r1_mass and _bbox_iou(r1, box_j) < 0.2:
            r2 = box_j
            r2_tilde = _pad_bbox(r2, w, h, p_ctx)
            r2_mass = mass_j
            break

    return RegionProposal(
        r1=r1,
        r1_tilde=r1_tilde,
        r2=r2,
        r2_tilde=r2_tilde,
        r1_mass=r1_mass,
        r2_mass=r2_mass,
    )
