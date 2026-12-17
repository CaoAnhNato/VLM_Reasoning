# -*- coding: utf-8 -*-
"""
Pure Forward-Only Model Adapters for R-FOVEA (`experiments/rel_fovea/adapters.py`).

Supports:
  - `VinternAdapter` (`5CD-AI/Vintern-1B-v3_5`, `5CD-AI/Vintern-3B-beta`)
  - `HFVLMAdapter` (`Qwen/Qwen2.5-VL-3B/7B-Instruct`, `erax-ai/EraX-VL-2B/7B-V1.5`, `CohereLabs/aya-vision-8b`)
  - `MockRelFoveaAdapter` (deterministic CPU-only mock for `--mock` CLI & pytest)
  - `build_adapter(...)` factory

Hard invariants:
  - Runs strictly inside `torch.inference_mode()` with zero gradient tracking.
  - ZERO `output_attentions` flags, ZERO `"eager"` mode overrides.
  - `extract_rel_attention` runs full-sequence prefill with `use_cache=False, past_key_values=None`
    and caches `A_gen` per `(image_key, model_name)`.
  - `transformers==5.24.1` safe: `DynamicCache.layers` replication/cropping/key-access,
    dual `Qwen2VLImageProcessor` pixel cap (`max_pixels` AND `size["longest_edge"]`),
    explicit 3D M-RoPE `position_ids` + `mm_token_type_ids`, bounded L4 caches, and fail-loud telemetry.
"""

from collections import OrderedDict
import copy
import functools
import gc
import hashlib
import inspect
import os
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple, Union, runtime_checkable

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from experiments.rel_fovea.config import resolve_model_arch, resolve_torch_dtype
from experiments.rel_fovea.localization import (
    AttentionResult,
    DecoderComponents,
    GENERIC_PROMPT,
    attach_rel_attention_hooks,
    compute_rel_attention_map,
    extract_visual_grid_spec,
    find_query_token_indices,
    get_kv_layer_keys,
    get_middle_band_indices,
    resolve_decoder_components,
    validate_captured_attention_maps,
)

try:
    import torchvision.transforms as T
    from torchvision.transforms.functional import InterpolationMode
except ImportError:  # pragma: no cover
    T = None
    InterpolationMode = None


# ==============================================================================
# COMPATIBILITY PATCHES & CUDNN GUARD
# ==============================================================================


def _configure_cuda_and_cudnn_guard() -> None:
    """Configure TF32/SDPA and disable broken Colab cuDNN sublibraries if Conv2d/Conv3d probe fails."""
    if not torch.cuda.is_available():
        return
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
        if hasattr(torch.backends.cuda, "enable_flash_sdp"):
            torch.backends.cuda.enable_flash_sdp(True)
        if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
            torch.backends.cuda.enable_mem_efficient_sdp(True)
        if hasattr(torch.backends.cuda, "enable_math_sdp"):
            torch.backends.cuda.enable_math_sdp(True)
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    try:
        with torch.inference_mode():
            x3 = torch.zeros((1, 3, 2, 14, 14), device="cuda", dtype=torch.bfloat16)
            w3 = torch.zeros((8, 3, 2, 14, 14), device="cuda", dtype=torch.bfloat16)
            _ = F.conv3d(x3, w3, stride=(2, 14, 14))
            x2 = torch.zeros((1, 3, 14, 14), device="cuda", dtype=torch.bfloat16)
            w2 = torch.zeros((8, 3, 14, 14), device="cuda", dtype=torch.bfloat16)
            _ = F.conv2d(x2, w2, stride=(14, 14))
            del x3, w3, x2, w2
    except Exception:
        torch.backends.cudnn.enabled = False


def _apply_vintern_compat_patches() -> None:
    """Apply InternVLChatModel / Vintern transformers >= 4.45 / 5.x compatibility shims."""
    if hasattr(torch.nn.Module, "__getattr__") and not getattr(torch.nn.Module, "_all_tied_weights_patched", False):
        orig_getattr = torch.nn.Module.__getattr__

        def _safe_nn_getattr(self: Any, name: str) -> Any:
            if name == "all_tied_weights_keys":
                val = self.__dict__.get("all_tied_weights_keys") or getattr(self, "_tied_weights_keys", None)
                return val if isinstance(val, dict) else {}
            return orig_getattr(self, name)

        torch.nn.Module.__getattr__ = _safe_nn_getattr  # type: ignore[method-assign]
        torch.nn.Module._all_tied_weights_patched = True  # type: ignore[attr-defined]

    try:
        import transformers.configuration_utils as config_utils

        config_utils.PretrainedConfig.has_no_defaults_at_init = True
        if hasattr(config_utils.PretrainedConfig, "to_diff_dict") and not getattr(
            config_utils.PretrainedConfig, "_safe_diff_dict_patched", False
        ):
            orig_diff_dict = config_utils.PretrainedConfig.to_diff_dict

            def _safe_diff_dict(cfg_self: Any) -> Dict[str, Any]:
                try:
                    return orig_diff_dict(cfg_self)
                except Exception:
                    return cfg_self.to_dict()

            config_utils.PretrainedConfig.to_diff_dict = _safe_diff_dict  # type: ignore[method-assign]
            config_utils.PretrainedConfig._safe_diff_dict_patched = True  # type: ignore[attr-defined]
    except Exception:
        pass


def _wrap_return_dict_generate(model: Any) -> None:
    for target in (getattr(model, "language_model", None), model):
        if target is not None and hasattr(target, "generate"):
            orig_gen = target.generate
            if getattr(orig_gen, "_rel_fovea_return_dict_wrapped", False):
                continue

            @functools.wraps(orig_gen)
            def _safe_gen(*args: Any, __orig: Any = orig_gen, **kwargs: Any) -> Any:
                kwargs.pop("return_dict", None)
                return __orig(*args, **kwargs)

            _safe_gen._rel_fovea_return_dict_wrapped = True  # type: ignore[attr-defined]
            target.generate = _safe_gen


# ==============================================================================
# VINTERN TILING & TRANSFORM HELPERS
# ==============================================================================


def _build_vintern_transform(input_size: int = 448):
    if T is not None and InterpolationMode is not None:
        return T.Compose([
            T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
            T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])

    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)

    def _fallback_transform(img: Image.Image) -> torch.Tensor:
        rgb = img.convert("RGB") if img.mode != "RGB" else img
        resized = rgb.resize((input_size, input_size), Image.Resampling.BICUBIC)
        arr = torch.from_numpy(np.asarray(resized, dtype=np.float32) / 255.0).permute(2, 0, 1)
        return (arr - mean) / std

    return _fallback_transform


def _find_closest_aspect_ratio(
    aspect_ratio: float,
    target_ratios: List[Tuple[int, int]],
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


def _dynamic_preprocess_vintern_with_grid(
    image: Image.Image,
    min_num: int = 1,
    max_num: int = 6,
    image_size: int = 448,
    use_thumbnail: bool = True,
) -> Tuple[List[Image.Image], Tuple[int, int]]:
    orig_w, orig_h = image.size
    aspect_ratio = orig_w / max(1, orig_h)
    target_ratios = sorted(
        {
            (i, j)
            for n in range(min_num, max_num + 1)
            for i in range(1, n + 1)
            for j in range(1, n + 1)
            if min_num <= i * j <= max_num
        },
        key=lambda x: x[0] * x[1],
    )
    gx, gy = _find_closest_aspect_ratio(aspect_ratio, target_ratios, orig_w, orig_h, image_size)
    target_w = image_size * gx
    target_h = image_size * gy
    blocks = gx * gy
    resized_img = image.resize((target_w, target_h), Image.Resampling.BICUBIC)
    tiles: List[Image.Image] = []
    for i in range(blocks):
        box = (
            (i % gx) * image_size,
            (i // gx) * image_size,
            ((i % gx) + 1) * image_size,
            ((i // gx) + 1) * image_size,
        )
        tiles.append(resized_img.crop(box))
    if use_thumbnail and len(tiles) != 1:
        tiles.append(image.resize((image_size, image_size), Image.Resampling.BICUBIC))
    return tiles, (gx, gy)


# ==============================================================================
# DYNAMIC CACHE & SHARED HELPERS (transformers==5.24.1 SAFE)
# ==============================================================================


def _as_image_list(img_or_imgs: Union[Image.Image, Sequence[Image.Image]]) -> List[Image.Image]:
    if isinstance(img_or_imgs, Image.Image):
        return [img_or_imgs]
    imgs = list(img_or_imgs)
    if not imgs:
        raise ValueError("Expected non-empty image sequence")
    return imgs


def _make_image_key(image: Image.Image) -> Tuple[int, int, bytes]:
    w, h = image.size
    rgb = image.convert("RGB") if image.mode != "RGB" else image
    digest = hashlib.blake2b(rgb.tobytes(), digest_size=16).digest()
    return (w, h, digest)


def _make_view_key(img_or_imgs: Union[Image.Image, Sequence[Image.Image]]) -> Tuple[Tuple[int, int, bytes], ...]:
    return tuple(_make_image_key(im) for im in _as_image_list(img_or_imgs))


def _match_blind_image(view: Image.Image, blind_image: Optional[Image.Image]) -> Optional[Image.Image]:
    """Ensure blind_image has exact (W_k, H_k) parity with `view`."""
    if blind_image is None:
        return None
    if blind_image.size == view.size:
        return blind_image
    return blind_image.resize(view.size, Image.Resampling.NEAREST)


def _match_blind_view(
    view: Union[Image.Image, Sequence[Image.Image]],
    blind_image: Optional[Union[Image.Image, Sequence[Image.Image]]],
) -> Optional[Union[Image.Image, List[Image.Image]]]:
    """Match blind_image resolution to either a single image or every image in a sequence."""
    if blind_image is None:
        return None
    if isinstance(view, Image.Image):
        b_single = blind_image if isinstance(blind_image, Image.Image) else _as_image_list(blind_image)[0]
        return _match_blind_image(view, b_single)
    b_list = _as_image_list(blind_image)
    matched: List[Image.Image] = []
    for idx, im in enumerate(view):
        b_ref = b_list[idx] if idx < len(b_list) else b_list[-1]
        b_im = _match_blind_image(im, b_ref)
        if b_im is not None:
            matched.append(b_im)
    return matched


def _entropy_masked_cd_step(
    logits_pos: torch.Tensor,
    logits_neg: Optional[torch.Tensor],
    lambda_cd: float,
    step: int = 0,
) -> Tuple[int, float]:
    """
    Parameter-free entropy-adaptive support masking + Fisher-Rao IG-VFED geodesic coupling:
        bc      = sum_y sqrt(p_pos(y) * p_neg(y))
        alpha_t = lambda_cd * sqrt(1 - bc^2) + (lambda_cd * bc if step == 0 else 0)
        mask    = p_pos >= exp(-H(p_pos)) * max(p_pos)
        z_cd    = logits_pos + alpha_t * (logits_pos - logits_neg)
    Returns `(next_token_id, margin_uncertainty)` where `u = 1 - max(p_pos)`.
    """
    lp = logits_pos.float()
    if lp.dim() == 1:
        lp = lp.unsqueeze(0)
    p_pos = F.softmax(lp, dim=-1)
    max_p = p_pos.max(dim=-1, keepdim=True).values
    u_val = float(max(0.0, min(1.0, 1.0 - float(max_p.squeeze().item()))))

    if float(lambda_cd) <= 0.0 or logits_neg is None:
        next_id = int(torch.argmax(lp, dim=-1).squeeze().item())
        return next_id, u_val

    ln = logits_neg.float()
    if ln.dim() == 1:
        ln = ln.unsqueeze(0)
    p_neg = F.softmax(ln, dim=-1)
    bc = torch.clamp((p_pos.clamp(0.0, 1.0) * p_neg.clamp(0.0, 1.0)).sqrt().sum(dim=-1, keepdim=True), 0.0, 1.0)
    lam = float(lambda_cd)
    alpha_t = lam * torch.sqrt(torch.clamp(1.0 - bc * bc, 0.0, 1.0))
    if int(step) == 0:
        alpha_t = alpha_t + lam * bc

    log_p = F.log_softmax(lp, dim=-1)
    entropy = -(p_pos * torch.nan_to_num(log_p, nan=0.0, posinf=0.0, neginf=0.0)).sum(dim=-1, keepdim=True)
    mask = p_pos >= torch.exp(-entropy) * max_p
    z_cd = lp + alpha_t * (lp - ln)
    z_masked = torch.where(mask, z_cd, torch.full_like(z_cd, -1e9))
    next_id = int(torch.argmax(z_masked, dim=-1).squeeze().item())
    return next_id, u_val


def _is_oom_error(err: BaseException) -> bool:
    oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(err, oom_cls):
        return True
    return "out of memory" in str(err).lower()


def _supports_kwarg(fn: Any, kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
        return kwarg_name in sig.parameters
    except Exception:
        return False


def _replicate_past_kv(past_kv: Any, batch_size: int) -> Any:
    """
    Replicate `past_kv` along batch dim for `batch_size = M_c`:
      1. `transformers >= 5.x` `DynamicCache.batch_repeat_interleave(M_c)` via `copy.deepcopy`
      2. `DynamicCache.layers` with `.keys` / `.values`
      3. Older `DynamicCache(key_cache, value_cache)` `.repeat_interleave(M_c, dim=0)`
      4. Legacy tuple of `(k, v)` tensors
    """
    if past_kv is None:
        return None
    if batch_size == 1:
        if isinstance(past_kv, (tuple, list)):
            return tuple((layer_kv[0].clone(), layer_kv[1].clone()) for layer_kv in past_kv)
        return copy.deepcopy(past_kv)

    if hasattr(past_kv, "batch_repeat_interleave"):
        kv_clone = copy.deepcopy(past_kv)
        kv_clone.batch_repeat_interleave(batch_size)
        return kv_clone

    if hasattr(past_kv, "layers") and not isinstance(past_kv, (tuple, list)):
        kv_clone = copy.deepcopy(past_kv)
        for layer_obj in kv_clone.layers:
            if isinstance(getattr(layer_obj, "keys", None), torch.Tensor):
                layer_obj.keys = layer_obj.keys.repeat_interleave(batch_size, dim=0)
            if isinstance(getattr(layer_obj, "values", None), torch.Tensor):
                layer_obj.values = layer_obj.values.repeat_interleave(batch_size, dim=0)
        return kv_clone

    if hasattr(past_kv, "key_cache") and hasattr(past_kv, "value_cache"):
        from transformers.cache_utils import DynamicCache

        new_cache = DynamicCache()
        for k, v in zip(past_kv.key_cache, past_kv.value_cache):
            new_cache.key_cache.append(k.repeat_interleave(batch_size, dim=0))
            new_cache.value_cache.append(v.repeat_interleave(batch_size, dim=0))
        if hasattr(past_kv, "_seen_tokens"):
            new_cache._seen_tokens = getattr(past_kv, "_seen_tokens", 0)
        return new_cache

    if isinstance(past_kv, (tuple, list)):
        return tuple(
            (layer_kv[0].repeat_interleave(batch_size, dim=0), layer_kv[1].repeat_interleave(batch_size, dim=0))
            for layer_kv in past_kv
        )

    raise TypeError(f"Unsupported past_key_values type for replication: {type(past_kv).__name__}")


def _crop_past_kv(past_kv: Any, max_length: int) -> Any:
    """
    Crop `past_kv` sequence length to `max_length` across `transformers >= 5.0`
    (`past_kv.crop(max_length)` or `.layers[i].keys[:, :, :max_length, :]`),
    legacy `.key_cache`, and tuple/list caches. Mutates mutable cache objects
    in-place and returns the cropped cache.
    """
    if past_kv is None:
        return None
    max_len = max(0, int(max_length))

    if hasattr(past_kv, "crop") and callable(past_kv.crop):
        past_kv.crop(max_len)
        return past_kv

    if hasattr(past_kv, "layers") and not isinstance(past_kv, (tuple, list)):
        for layer_obj in past_kv.layers:
            if isinstance(getattr(layer_obj, "keys", None), torch.Tensor):
                layer_obj.keys = layer_obj.keys[:, :, :max_len, :]
            if isinstance(getattr(layer_obj, "values", None), torch.Tensor):
                layer_obj.values = layer_obj.values[:, :, :max_len, :]
        return past_kv

    if hasattr(past_kv, "key_cache") and hasattr(past_kv, "value_cache"):
        for idx in range(len(past_kv.key_cache)):
            past_kv.key_cache[idx] = past_kv.key_cache[idx][:, :, :max_len, :]
        for idx in range(len(past_kv.value_cache)):
            past_kv.value_cache[idx] = past_kv.value_cache[idx][:, :, :max_len, :]
        if hasattr(past_kv, "_seen_tokens"):
            past_kv._seen_tokens = min(int(getattr(past_kv, "_seen_tokens", 0)), max_len)
        return past_kv

    if isinstance(past_kv, (tuple, list)):
        return tuple((k[:, :, :max_len, :], v[:, :, :max_len, :]) for k, v in past_kv)

    raise TypeError(f"Unsupported past_key_values type for cropping: {type(past_kv).__name__}")


def _is_large_vlm(model_name: str, model: Any = None) -> bool:
    low = str(model_name or "").lower()
    if any(tag in low for tag in ("7b", "8b", "9b", "11b", "13b", "14b")):
        return True
    if model is not None and hasattr(model, "parameters"):
        try:
            total_params = sum(p.numel() for p in model.parameters())
            return total_params >= 4_500_000_000
        except Exception:
            pass
    return False


def _inspect_attn_implementation(model: Any) -> Optional[str]:
    """Inspect `_attn_implementation` safely across `model.config`, `text_config`, and `language_model.config`."""
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", None) if cfg is not None else None
    lm = getattr(model, "language_model", None)
    lm_cfg = getattr(lm, "config", None) if lm is not None else None

    for c in (lm_cfg, text_cfg, cfg):
        if c is None:
            continue
        impl = getattr(c, "_attn_implementation", None)
        if impl is not None:
            return str(impl)
    return None


def _detect_dynamic_cache_mode() -> str:
    try:
        from transformers.cache_utils import DynamicCache

        sample = DynamicCache()
        if hasattr(sample, "layers"):
            return "layers"
        if hasattr(sample, "key_cache"):
            return "key_cache"
    except Exception:
        pass
    return "tuple"


class _BoundedLRUCache:
    """Small bounded LRU cache preventing unbounded VRAM growth across 400 images."""

    def __init__(self, max_entries: int = 8) -> None:
        self.max_entries = max(1, int(max_entries))
        self._store: OrderedDict[Any, Any] = OrderedDict()

    def get(self, key: Any) -> Any:
        if key not in self._store:
            return None
        self._store.move_to_end(key)
        return self._store[key]

    def put(self, key: Any, value: Any) -> None:
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = value
        while len(self._store) > self.max_entries:
            _, evicted = self._store.popitem(last=False)
            del evicted

    def clear(self) -> None:
        self._store.clear()


# ==============================================================================
# RelFoveaAdapter PROTOCOL
# ==============================================================================


@runtime_checkable
class RelFoveaAdapter(Protocol):
    model_name: str
    device: str
    dtype: torch.dtype

    def capability_report(self) -> Dict[str, Any]: ...

    def supports_multiview(self) -> bool: ...

    def extract_rel_attention(
        self,
        image: Image.Image,
        question: str,
        generic_prompt: str = GENERIC_PROMPT,
        use_relative_attention: bool = True,
    ) -> AttentionResult: ...

    def generate_view(
        self,
        image: Union[Image.Image, Sequence[Image.Image]],
        prompt: str,
        max_new_tokens: int = 48,
    ) -> str: ...

    def score_candidates_single_view(
        self,
        view: Union[Image.Image, Sequence[Image.Image]],
        prompt: str,
        candidates: Sequence[str],
    ) -> List[float]: ...

    def score_candidates_views(
        self,
        views: Sequence[Union[Image.Image, Sequence[Image.Image]]],
        prompt: str,
        candidates: Sequence[str],
    ) -> List[List[float]]: ...

    def count_candidate_tokens(self, candidates: Sequence[str]) -> List[int]: ...

    def clear_cache(self) -> None: ...


# ==============================================================================
# VINTERN ADAPTER (5CD-AI/Vintern-1B-v3_5, 5CD-AI/Vintern-3B-beta)
# ==============================================================================


class VinternAdapter:
    """Pure forward-only R-FOVEA adapter for Vintern / InternVLChatModel backbones."""

    supports_visual_cd: bool = True

    def __init__(
        self,
        model_name: str = "5CD-AI/Vintern-1B-v3_5",
        dtype: Union[str, torch.dtype] = torch.bfloat16,
        device: str = "cuda",
        hf_token: Optional[str] = None,
        model: Any = None,
        tokenizer: Any = None,
        transform: Any = None,
    ) -> None:
        self.model_name = model_name
        self.device = device if (not str(device).startswith("cuda") or torch.cuda.is_available()) else "cpu"
        self.dtype = (
            dtype
            if isinstance(dtype, torch.dtype)
            else resolve_torch_dtype(dtype, device=self.device)
        )
        self.hf_token = hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

        if model is not None and tokenizer is not None:
            self.model = model
            self.tokenizer = tokenizer
            model_cfg = getattr(model, "config", None)
            vis_cfg = getattr(model_cfg, "vision_config", None)
            self.force_image_size = int(
                getattr(model_cfg, "force_image_size", None)
                or getattr(vis_cfg, "image_size", None)
                or 448
            )
            self.transform = transform or _build_vintern_transform(self.force_image_size)
        else:
            self._load_pretrained(transform=transform)

        model_cfg = getattr(self.model, "config", None)
        vis_cfg = getattr(model_cfg, "vision_config", None)
        self.force_image_size = int(
            getattr(model_cfg, "force_image_size", None)
            or getattr(vis_cfg, "image_size", None)
            or 448
        )
        self.max_dynamic_patch = int(getattr(model_cfg, "max_dynamic_patch", 6) or 6)
        self.num_image_token = int(getattr(self.model, "num_image_token", 256) or 256)
        self.system_message = getattr(self.model, "system_message", "Bạn là một trợ lý AI hữu ích.")
        self._is_large = _is_large_vlm(self.model_name, self.model)
        self.supports_visual_cd = True

        self._vit_cache = _BoundedLRUCache(max_entries=8)
        self._prefix_cache = _BoundedLRUCache(max_entries=2 if self._is_large else 8)
        self._a_gen_cache = _BoundedLRUCache(max_entries=32)

        self._decoder_components: DecoderComponents = resolve_decoder_components(self.model)
        self._middle_band_layers: List[int] = get_middle_band_indices(len(self._decoder_components.layers))
        llm = getattr(self.model, "language_model", self.model)
        self._supports_logits_to_keep = _supports_kwarg(getattr(llm, "forward", llm), "logits_to_keep")
        # Fail-loud capability verification at construction
        self._capability = self.capability_report()

    @classmethod
    def from_pretrained(
        cls,
        model_name: str = "5CD-AI/Vintern-1B-v3_5",
        dtype: Union[str, torch.dtype] = torch.bfloat16,
        device: str = "cuda",
        hf_token: Optional[str] = None,
    ) -> "VinternAdapter":
        return cls(model_name=model_name, dtype=dtype, device=device, hf_token=hf_token)

    def _load_pretrained(self, transform: Any = None) -> None:
        _configure_cuda_and_cudnn_guard()
        _apply_vintern_compat_patches()
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        hf_kwargs = {"token": self.hf_token} if self.hf_token else {}
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, trust_remote_code=True, use_fast=False, **hf_kwargs
            )
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, trust_remote_code=True, **hf_kwargs
            )

        config = AutoConfig.from_pretrained(self.model_name, trust_remote_code=True, **hf_kwargs)
        config.has_no_defaults_at_init = True

        self.model = (
            AutoModel.from_pretrained(
                self.model_name,
                config=config,
                torch_dtype=self.dtype,
                low_cpu_mem_usage=True,
                trust_remote_code=True,
                **hf_kwargs,
            )
            .eval()
            .to(self.device)
        )
        self._upgrade_vintern_eager_to_sdpa()
        _wrap_return_dict_generate(self.model)

        vis_cfg = getattr(config, "vision_config", None)
        force_sz = int(getattr(config, "force_image_size", None) or getattr(vis_cfg, "image_size", None) or 448)
        self.transform = transform or _build_vintern_transform(force_sz)

    def _upgrade_vintern_eager_to_sdpa(self) -> None:
        """
        InternVLChatModel.__init__ hardcodes `config.llm_config._attn_implementation = 'eager'`
        when `use_flash_attn=False`. Upgrade the pretrained backbone from `'eager'` to `'sdpa'`
        so SDPA remains active without tripping `capability_report()`.
        """
        lm = getattr(self.model, "language_model", None)
        lm_cfg = getattr(lm, "config", None) if lm is not None else None
        model_cfg = getattr(self.model, "config", None)
        llm_cfg = getattr(model_cfg, "llm_config", None) if model_cfg is not None else None

        if lm is not None and getattr(lm_cfg, "_attn_implementation", None) == "eager":
            if hasattr(lm, "set_attn_implementation") and callable(lm.set_attn_implementation):
                try:
                    lm.set_attn_implementation("sdpa")
                except Exception:
                    pass
            if getattr(lm_cfg, "_attn_implementation", None) == "eager":
                lm_cfg._attn_implementation = "sdpa"

        for cfg_obj in (llm_cfg, model_cfg):
            if cfg_obj is not None and getattr(cfg_obj, "_attn_implementation", None) == "eager":
                cfg_obj._attn_implementation = "sdpa"

        try:
            components = resolve_decoder_components(self.model)
            for layer in components.layers:
                attn_mod = getattr(layer, "self_attn", None)
                attn_cfg = getattr(attn_mod, "config", None) if attn_mod is not None else None
                if attn_cfg is not None and getattr(attn_cfg, "_attn_implementation", None) == "eager":
                    attn_cfg._attn_implementation = "sdpa"
        except Exception:
            pass

    def supports_multiview(self) -> bool:
        return True

    def capability_report(self) -> Dict[str, Any]:
        components = resolve_decoder_components(self.model)
        mid_layers = get_middle_band_indices(len(components.layers))
        if not mid_layers:
            raise RuntimeError(f"Empty middle_band_layers for {self.model_name}")
        for idx in mid_layers:
            if getattr(components.layers[idx], "self_attn", None) is None:
                raise RuntimeError(f"Layer {idx} missing self_attn for {self.model_name}")

        attn_impl = _inspect_attn_implementation(self.model)
        if attn_impl == "eager":
            raise RuntimeError(
                f"Unexpected attn_implementation='eager' on {self.model_name}; "
                "R-FOVEA requires sdpa/flash_attention_2."
            )

        return {
            "model_name": str(self.model_name),
            "arch": components.arch_family,
            "attn_implementation": attn_impl,
            "num_layers": len(components.layers),
            "middle_band_layers": list(mid_layers),
            "supports_mrope": components.mrope_section is not None,
            "supports_logits_to_keep": bool(self._supports_logits_to_keep),
            "supports_multiview": bool(self.supports_multiview()),
            "dynamic_cache_mode": _detect_dynamic_cache_mode(),
            "img_proc_max_pixels": None,
            "img_proc_longest_edge": None,
        }

    def _get_stop_ids(self) -> List[int]:
        stop_ids: List[int] = []
        unk_id = getattr(self.tokenizer, "unk_token_id", None)
        eos_im = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(eos_im, int) and eos_im >= 0 and eos_im != unk_id:
            stop_ids.append(eos_im)
        eos_std = getattr(self.tokenizer, "eos_token_id", None)
        if isinstance(eos_std, int) and eos_std >= 0 and eos_std not in stop_ids:
            stop_ids.append(eos_std)
        return stop_ids

    def _get_eos_id(self) -> int:
        stop_ids = self._get_stop_ids()
        return stop_ids[0] if stop_ids else 0

    def _get_pad_id(self) -> int:
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        if isinstance(pad_id, int) and pad_id >= 0:
            return pad_id
        return self._get_eos_id()

    def count_candidate_tokens(self, candidates: Sequence[str]) -> List[int]:
        counts: List[int] = []
        for cand in candidates:
            toks = self.tokenizer.encode(str(cand), add_special_tokens=False)
            counts.append(max(1, len(toks) + 1))
        return counts

    def clear_cache(self) -> None:
        self._prefix_cache.clear()
        self._vit_cache.clear()
        self._a_gen_cache.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _extract_vit_embeds_with_grid(
        self,
        image: Image.Image,
        max_patches: Optional[int] = None,
        min_patches: int = 1,
    ) -> Tuple[torch.Tensor, Tuple[int, int]]:
        eff_max_patches = max(1, int(max_patches)) if max_patches is not None else max(1, int(self.max_dynamic_patch))
        eff_min_patches = max(1, min(eff_max_patches, int(min_patches)))
        key = (_make_image_key(image), eff_min_patches, eff_max_patches)
        cached = self._vit_cache.get(key)
        if cached is not None:
            return cached

        tiles, gx_gy = _dynamic_preprocess_vintern_with_grid(
            image,
            min_num=eff_min_patches,
            max_num=eff_max_patches,
            image_size=self.force_image_size,
            use_thumbnail=True,
        )
        vision_mod = getattr(self.model, "vision_model", None)
        vis_dtype = self.dtype
        if vision_mod is not None:
            p0 = next(vision_mod.parameters(), None)
            if p0 is not None:
                vis_dtype = p0.dtype

        pv = torch.stack([self.transform(t) for t in tiles]).to(device=self.device, dtype=vis_dtype)
        with torch.inference_mode():
            vit_embeds = self.model.extract_feature(pv)
        del pv
        if vit_embeds.dim() == 4 and vit_embeds.shape[0] == 1:
            vit_embeds = vit_embeds.squeeze(0)
        vit_embeds = vit_embeds.detach().to(device=self.device, dtype=self.dtype)
        entry = (vit_embeds, gx_gy)
        self._vit_cache.put(key, entry)
        return entry

    def _build_multimodal_embeds(
        self, vit_embeds: Union[torch.Tensor, Sequence[torch.Tensor]], prompt: str
    ) -> Tuple[torch.Tensor, torch.Tensor, List[int], List[int]]:
        llm = getattr(self.model, "language_model", self.model)
        embed_layer = llm.get_input_embeddings()
        vit_list = list(vit_embeds) if isinstance(vit_embeds, (list, tuple)) else [vit_embeds]

        blocks: List[str] = []
        for ve in vit_list:
            n_tiles_i = int(ve.shape[0]) if ve.dim() == 3 else 1
            total_i = n_tiles_i * self.num_image_token
            blocks.append("<img>" + ("<IMG_CONTEXT>" * total_i) + "</img>")

        p_clean = prompt.strip()
        if "<image>" in p_clean and p_clean.count("<image>") == len(blocks):
            p_body = p_clean
            for blk in blocks:
                p_body = p_body.replace("<image>", blk, 1)
            prefix_before_q = f"<|im_start|>system\n{self.system_message}<|im_end|>\n<|im_start|>user\n"
            with_q_str = prefix_before_q + p_body
        else:
            prefix_before_q = (
                f"<|im_start|>system\n{self.system_message}<|im_end|>\n"
                "<|im_start|>user\n"
                + "\n".join(blocks)
                + "\n"
            )
            with_q_str = prefix_before_q + p_clean

        prompt_str = with_q_str + "<|im_end|>\n<|im_start|>assistant\n"
        prefix_ids = [int(x) for x in self.tokenizer.encode(prefix_before_q, add_special_tokens=False)]
        with_q_ids = [int(x) for x in self.tokenizer.encode(with_q_str, add_special_tokens=False)]
        tok_out = self.tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False)
        raw_ids = tok_out["input_ids"] if isinstance(tok_out, dict) else tok_out.input_ids
        prompt_ids = raw_ids.to(self.device)
        embeds = embed_layer(prompt_ids).clone()

        img_ctx_id = self.tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
        mask = (prompt_ids == img_ctx_id).squeeze(0)
        vis_idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if vis_idx.numel() > 0:
            flat_vit = torch.cat(
                [ve.reshape(-1, ve.shape[-1]) for ve in vit_list], dim=0
            ).to(device=embeds.device, dtype=embeds.dtype)
            n_copy = min(int(vis_idx.numel()), int(flat_vit.shape[0]))
            embeds[0, vis_idx[:n_copy], :] = flat_vit[:n_copy]
        return embeds, prompt_ids, prefix_ids, with_q_ids

    def _forward_llm_step(
        self,
        inputs_embeds: torch.Tensor,
        past_key_values: Any = None,
        attention_mask: Optional[torch.Tensor] = None,
        cache_position: Optional[torch.Tensor] = None,
        last_only: bool = True,
        use_cache: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, Any]:
        llm = getattr(self.model, "language_model", self.model)
        has_backbone = hasattr(llm, "model") and hasattr(llm, "lm_head")
        target = llm.model if has_backbone else llm
        target_fn = getattr(target, "forward", target)

        eff_use_cache = (past_key_values is not None or last_only) if use_cache is None else bool(use_cache)
        kwargs: Dict[str, Any] = dict(
            inputs_embeds=inputs_embeds,
            use_cache=eff_use_cache,
            return_dict=True,
        )
        if past_key_values is not None:
            kwargs["past_key_values"] = past_key_values
        if attention_mask is not None and _supports_kwarg(target_fn, "attention_mask"):
            kwargs["attention_mask"] = attention_mask
        if cache_position is not None and _supports_kwarg(target_fn, "cache_position"):
            kwargs["cache_position"] = cache_position
        if last_only and (not has_backbone) and _supports_kwarg(target_fn, "logits_to_keep"):
            kwargs["logits_to_keep"] = 1

        out = target(**kwargs)
        if has_backbone:
            hidden = out.last_hidden_state[:, -1:, :] if last_only else out.last_hidden_state
            logits = llm.lm_head(hidden)
            if last_only:
                logits = logits[:, -1, :]
        else:
            logits = out.logits[:, -1, :] if last_only else out.logits
        return logits, getattr(out, "past_key_values", None)

    def _extract_single_prompt_attention(
        self, image: Image.Image, query_text: str
    ) -> Tuple[Dict[int, torch.Tensor], Tuple[int, int]]:
        with torch.inference_mode():
            vit_embeds, gx_gy = self._extract_vit_embeds_with_grid(image, max_patches=None)
            embeds, prompt_ids, prefix_ids, with_q_ids = self._build_multimodal_embeds(vit_embeds, query_text)
            seq_len = int(prompt_ids.shape[1])

            grid_spec = extract_visual_grid_spec(
                self.model,
                prompt_ids,
                image.size,
                tokenizer=self.tokenizer,
                gx_gy=gx_gy,
                num_image_token=self.num_image_token,
                arch_family=self._decoder_components.arch_family,
            )
            q_abs = find_query_token_indices(
                prompt_ids,
                grid_spec.vis_grid_indices,
                tokenizer=self.tokenizer,
                query_text=query_text,
                prefix_before_query_ids=prefix_ids,
                full_with_query_ids=with_q_ids,
            )

            with attach_rel_attention_hooks(
                components=self._decoder_components,
                middle_layers=self._middle_band_layers,
                grid_spec=grid_spec,
                q_abs_positions=q_abs,
                seq_len=seq_len,
                padding_mask=None,
            ) as captured:
                _, _ = self._forward_llm_step(
                    embeds,
                    past_key_values=None,
                    last_only=True,
                    use_cache=False,
                )
            validate_captured_attention_maps(captured, self._middle_band_layers)
            del embeds
        return captured, grid_spec.grid_shape

    def extract_rel_attention(
        self,
        image: Image.Image,
        question: str,
        generic_prompt: str = GENERIC_PROMPT,
        use_relative_attention: bool = True,
    ) -> AttentionResult:
        rgb = image.convert("RGB") if image.mode != "RGB" else image
        gen_key = (_make_image_key(rgb), str(self.model_name), str(generic_prompt))
        cached_gen = self._a_gen_cache.get(gen_key) if use_relative_attention else None
        a_gen_maps: Optional[Dict[int, torch.Tensor]] = None

        try:
            a_q_maps, grid_shape = self._extract_single_prompt_attention(rgb, question)
            if use_relative_attention:
                if cached_gen is not None:
                    a_gen_maps, gen_grid_shape = cached_gen
                    if gen_grid_shape != grid_shape:
                        cached_gen = None
                        a_gen_maps = None
                if cached_gen is None:
                    a_gen_maps, _ = self._extract_single_prompt_attention(rgb, generic_prompt)
                    self._a_gen_cache.put(gen_key, (a_gen_maps, grid_shape))
        except Exception as err:
            if not _is_oom_error(err):
                raise
            self.clear_cache()
            a_q_maps, grid_shape = self._extract_single_prompt_attention(rgb, question)
            if use_relative_attention:
                a_gen_maps, _ = self._extract_single_prompt_attention(rgb, generic_prompt)
                self._a_gen_cache.put(gen_key, (a_gen_maps, grid_shape))

        return compute_rel_attention_map(
            a_q_by_layer=a_q_maps,
            a_gen_by_layer=a_gen_maps,
            image_size=rgb.size,
            grid_shape=grid_shape,
            middle_layers=self._middle_band_layers,
            use_relative_attention=use_relative_attention,
        )

    def _get_or_prefill_prefix(
        self, image: Union[Image.Image, Sequence[Image.Image]], prompt: str
    ) -> Tuple[Any, torch.Tensor, int]:
        img_list = _as_image_list(image)
        cache_key = (_make_view_key(img_list), prompt)
        cached = self._prefix_cache.get(cache_key)
        if cached is not None:
            return cached

        def _prefill_once() -> Tuple[Any, torch.Tensor, int]:
            with torch.inference_mode():
                vit_list: List[torch.Tensor] = []
                for idx, im in enumerate(img_list):
                    if len(img_list) > 1:
                        if idx == 0:
                            per_img_min = 1
                            per_img_patches: Optional[int] = min(int(self.max_dynamic_patch), 4)
                        else:
                            per_img_min = 2
                            per_img_patches = min(int(self.max_dynamic_patch), 4)
                    else:
                        per_img_min = 1
                        per_img_patches = None
                    vit_list.append(
                        self._extract_vit_embeds_with_grid(
                            im, max_patches=per_img_patches, min_patches=per_img_min
                        )[0]
                    )
                embeds, _, _, _ = self._build_multimodal_embeds(vit_list, prompt)
                prefix_len = int(embeds.shape[1])
                first_logits, prefix_kv = self._forward_llm_step(
                    embeds, past_key_values=None, last_only=True, use_cache=True
                )
                del embeds
            return (prefix_kv, first_logits.detach(), prefix_len)

        try:
            entry = _prefill_once()
        except Exception as err:
            if not _is_oom_error(err):
                raise
            self._prefix_cache.clear()
            self._vit_cache.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            entry = _prefill_once()

        self._prefix_cache.put(cache_key, entry)
        return entry

    def generate_view(
        self,
        image: Union[Image.Image, Sequence[Image.Image]],
        prompt: str,
        max_new_tokens: int = 48,
        blind_image: Optional[Union[Image.Image, Sequence[Image.Image]]] = None,
        lambda_cd: float = 0.0,
    ) -> str:
        llm = getattr(self.model, "language_model", self.model)
        embed_layer = llm.get_input_embeddings()
        stop_ids = set(self._get_stop_ids())
        use_cd = float(lambda_cd) > 0.0 and blind_image is not None

        def _decode_once() -> str:
            with torch.inference_mode():
                pos_kv_cached, pos_logits, pos_len = self._get_or_prefill_prefix(image, prompt)
                pos_kv = _replicate_past_kv(pos_kv_cached, 1) if pos_kv_cached is not None else None

                neg_kv = None
                neg_logits = None
                neg_len = pos_len
                if use_cd:
                    blind_matched = _match_blind_view(image, blind_image)
                    assert blind_matched is not None
                    neg_kv_cached, neg_logits, neg_len = self._get_or_prefill_prefix(blind_matched, prompt)
                    neg_kv = _replicate_past_kv(neg_kv_cached, 1) if neg_kv_cached is not None else None

                gen_ids: List[int] = []
                for step in range(max(1, int(max_new_tokens))):
                    if use_cd:
                        next_id, _ = _entropy_masked_cd_step(pos_logits, neg_logits, lambda_cd, step=step)
                    else:
                        next_id = int(torch.argmax(pos_logits.float(), dim=-1).squeeze().item())
                    if next_id in stop_ids:
                        break
                    gen_ids.append(next_id)
                    if step == max_new_tokens - 1:
                        break

                    next_tok = torch.tensor([[next_id]], dtype=torch.long, device=pos_logits.device)
                    next_emb = embed_layer(next_tok).to(dtype=self.dtype)
                    pos_cache_pos = torch.tensor([pos_len + step], dtype=torch.long, device=pos_logits.device)
                    pos_logits, pos_kv = self._forward_llm_step(
                        next_emb,
                        past_key_values=pos_kv,
                        cache_position=pos_cache_pos,
                        last_only=True,
                        use_cache=True,
                    )
                    if use_cd:
                        neg_cache_pos = torch.tensor([neg_len + step], dtype=torch.long, device=pos_logits.device)
                        neg_logits, neg_kv = self._forward_llm_step(
                            next_emb,
                            past_key_values=neg_kv,
                            cache_position=neg_cache_pos,
                            last_only=True,
                            use_cache=True,
                        )
                del pos_kv, neg_kv
            return self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        try:
            return _decode_once()
        except Exception as err:
            if not _is_oom_error(err):
                raise
            self._prefix_cache.clear()
            self._vit_cache.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return _decode_once()

    def _score_prefix_candidates(
        self,
        prefix_kv: Any,
        first_logits: torch.Tensor,
        prefix_len: int,
        cand_id_lists: Sequence[List[int]],
    ) -> List[float]:
        n_cand = len(cand_id_lists)
        if n_cand == 0:
            return []

        log_p0 = F.log_softmax(first_logits.float(), dim=-1)  # [1, V]
        t0_scores = [float(log_p0[0, ids[0]].item()) if ids else 0.0 for ids in cand_id_lists]

        l_max = max(len(ids) for ids in cand_id_lists)
        if l_max <= 1:
            return t0_scores

        llm = getattr(self.model, "language_model", self.model)
        embed_layer = llm.get_input_embeddings()
        pad_id = self._get_pad_id()
        dev = first_logits.device
        chunk_cap = 2 if self._is_large else 8

        out_scores = list(t0_scores)
        for start in range(0, n_cand, chunk_cap):
            sub = cand_id_lists[start : start + chunk_cap]
            if max(len(ids) for ids in sub) <= 1:
                continue

            def _score_chunk(sub_list: Sequence[List[int]], offset: int) -> None:
                cur_mc = len(sub_list)
                cur_lmax = max(len(ids) for ids in sub_list)
                cont_len = cur_lmax - 1
                cand_in = torch.full((cur_mc, cont_len), pad_id, dtype=torch.long, device=dev)
                cand_tgt = torch.zeros((cur_mc, cont_len), dtype=torch.long, device=dev)
                valid_mask = torch.zeros((cur_mc, cont_len), dtype=torch.bool, device=dev)
                for row_i, ids in enumerate(sub_list):
                    n_cont = len(ids) - 1
                    if n_cont > 0:
                        cand_in[row_i, :n_cont] = torch.tensor(ids[:-1], dtype=torch.long, device=dev)
                        cand_tgt[row_i, :n_cont] = torch.tensor(ids[1:], dtype=torch.long, device=dev)
                        valid_mask[row_i, :n_cont] = True

                kv_rep = _replicate_past_kv(prefix_kv, cur_mc)
                cand_emb = embed_layer(cand_in).to(dtype=self.dtype)
                cpos = torch.arange(prefix_len, prefix_len + cont_len, dtype=torch.long, device=dev)
                attn_mask = torch.ones((cur_mc, prefix_len + cont_len), dtype=torch.long, device=dev)
                cont_logits, _ = self._forward_llm_step(
                    cand_emb,
                    past_key_values=kv_rep,
                    attention_mask=attn_mask,
                    cache_position=cpos,
                    last_only=False,
                    use_cache=False,
                )
                log_p = F.log_softmax(cont_logits.float(), dim=-1)
                gathered = log_p.gather(dim=-1, index=cand_tgt.unsqueeze(-1)).squeeze(-1)
                seq_sum = (gathered * valid_mask.float()).sum(dim=-1)
                for row_i in range(cur_mc):
                    out_scores[offset + row_i] = t0_scores[offset + row_i] + float(seq_sum[row_i].item())
                del kv_rep, cand_emb, cont_logits, log_p

            try:
                _score_chunk(sub, start)
            except Exception:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                for row_i, single_ids in enumerate(sub):
                    _score_chunk([single_ids], start + row_i)

        return out_scores

    def _encode_candidates(self, candidates: Sequence[str]) -> List[List[int]]:
        eos_id = self._get_eos_id()
        return [
            list(self.tokenizer.encode(str(cand), add_special_tokens=False)) + [eos_id]
            for cand in candidates
        ]

    def score_candidates_single_view(
        self,
        view: Union[Image.Image, Sequence[Image.Image]],
        prompt: str,
        candidates: Sequence[str],
    ) -> List[float]:
        if not candidates:
            return []
        cand_id_lists = self._encode_candidates(candidates)
        with torch.inference_mode():
            v_kv, v_logits, v_len = self._get_or_prefill_prefix(view, prompt)
            return self._score_prefix_candidates(v_kv, v_logits, v_len, cand_id_lists)

    def score_candidates_views(
        self,
        views: Sequence[Union[Image.Image, Sequence[Image.Image]]],
        prompt: str,
        candidates: Sequence[str],
    ) -> List[List[float]]:
        if not views:
            return []
        if not candidates:
            return [[] for _ in views]
        cand_id_lists = self._encode_candidates(candidates)
        scores: List[List[float]] = []
        with torch.inference_mode():
            for view in views:
                v_kv, v_logits, v_len = self._get_or_prefill_prefix(view, prompt)
                scores.append(self._score_prefix_candidates(v_kv, v_logits, v_len, cand_id_lists))
        return scores


# ==============================================================================
# HF VLM ADAPTER (Qwen2.5-VL, EraX-VL, CohereLabs/aya-vision-8b)
# ==============================================================================


class HFVLMAdapter:
    """
    Pure forward-only R-FOVEA adapter for modern HF multimodal causal VLMs
    (`Qwen2.5-VL-3B/7B`, `EraX-VL-2B/7B`, `CohereLabs/aya-vision-8b`).
    """

    supports_visual_cd: bool = False

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        dtype: Union[str, torch.dtype] = torch.bfloat16,
        device: str = "cuda",
        hf_token: Optional[str] = None,
        model: Any = None,
        processor: Any = None,
    ) -> None:
        self.model_name = model_name
        self.device = device if (not str(device).startswith("cuda") or torch.cuda.is_available()) else "cpu"
        self.dtype = (
            dtype
            if isinstance(dtype, torch.dtype)
            else resolve_torch_dtype(dtype, device=self.device)
        )
        self.hf_token = hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

        if model is not None and processor is not None:
            self.model = model
            self.processor = processor
        else:
            self._load_pretrained()

        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
        if self.tokenizer is not None:
            if hasattr(self.tokenizer, "padding_side"):
                self.tokenizer.padding_side = "left"
            if getattr(self.tokenizer, "pad_token", None) is None and getattr(self.tokenizer, "eos_token", None) is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

        self._is_large = _is_large_vlm(self.model_name, self.model)
        self.supports_visual_cd = False
        max_px = 768 * 28 * 28 if self._is_large else 1024 * 28 * 28
        self._apply_image_processor_caps(max_px)

        self._supports_logits_to_keep = _supports_kwarg(getattr(self.model, "forward", self.model), "logits_to_keep")
        inner_model = getattr(self.model, "model", None)
        self._supports_mm_token_type_ids = (
            _supports_kwarg(getattr(self.model, "forward", self.model), "mm_token_type_ids")
            or _supports_kwarg(getattr(self.model, "compute_3d_position_ids", None), "mm_token_type_ids")
            or _supports_kwarg(getattr(inner_model, "compute_3d_position_ids", None), "mm_token_type_ids")
        )
        self._prefix_cache = _BoundedLRUCache(max_entries=2 if self._is_large else 8)
        self._a_gen_cache = _BoundedLRUCache(max_entries=32)

        self._decoder_components: DecoderComponents = resolve_decoder_components(self.model)
        self._middle_band_layers: List[int] = get_middle_band_indices(len(self._decoder_components.layers))
        self._capability = self.capability_report()

    def _apply_image_processor_caps(self, max_px: int) -> None:
        img_proc = getattr(self.processor, "image_processor", None)
        if img_proc is None:
            return
        if hasattr(img_proc, "max_pixels"):
            cur_max = getattr(img_proc, "max_pixels", None)
            if cur_max is None or (isinstance(cur_max, (int, float)) and cur_max > max_px):
                img_proc.max_pixels = int(max_px)
        ip_size = getattr(img_proc, "size", None)
        if isinstance(ip_size, dict) and "longest_edge" in ip_size:
            cur_le = ip_size.get("longest_edge")
            if cur_le is None or (isinstance(cur_le, (int, float)) and cur_le > max_px):
                ip_size["longest_edge"] = int(max_px)

    @classmethod
    def from_pretrained(
        cls,
        model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        dtype: Union[str, torch.dtype] = torch.bfloat16,
        device: str = "cuda",
        hf_token: Optional[str] = None,
    ) -> "HFVLMAdapter":
        return cls(model_name=model_name, dtype=dtype, device=device, hf_token=hf_token)

    def _load_pretrained(self) -> None:
        _configure_cuda_and_cudnn_guard()
        import transformers
        from transformers import AutoProcessor, AutoTokenizer

        is_large = _is_large_vlm(self.model_name)
        max_px = 768 * 28 * 28 if is_large else 1024 * 28 * 28
        min_px = 256 * 28 * 28
        hf_kwargs = {"token": self.hf_token} if self.hf_token else {}
        try:
            try:
                self.processor = AutoProcessor.from_pretrained(
                    self.model_name,
                    trust_remote_code=True,
                    min_pixels=min_px,
                    max_pixels=max_px,
                    **hf_kwargs,
                )
            except TypeError:
                self.processor = AutoProcessor.from_pretrained(
                    self.model_name,
                    trust_remote_code=True,
                    **hf_kwargs,
                )
        except Exception:
            self.processor = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True, **hf_kwargs)

        candidate_classes = []
        for cls_name in (
            "AutoModelForImageTextToText",
            "AutoModelForVision2Seq",
            "Qwen2_5_VLForConditionalGeneration",
            "Qwen2VLForConditionalGeneration",
            "AutoModelForMultimodalLM",
            "AutoModelForCausalLM",
        ):
            if hasattr(transformers, cls_name):
                candidate_classes.append((cls_name, getattr(transformers, cls_name)))

        attn_impl = "sdpa"
        if torch.cuda.is_available():
            try:
                import flash_attn  # noqa: F401
                attn_impl = "flash_attention_2"
            except Exception:
                attn_impl = "sdpa"

        base_kwargs: Dict[str, Any] = dict(
            torch_dtype=self.dtype,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
            device_map={"": self.device} if str(self.device).startswith("cuda") and torch.cuda.is_available() else "auto",
            **hf_kwargs,
        )

        errors: List[Tuple[str, bool, str]] = []
        for cls_name, cls_obj in candidate_classes:
            for use_attn in (True, False):
                loaded = None
                try:
                    kw = dict(base_kwargs)
                    if use_attn:
                        kw["attn_implementation"] = attn_impl
                    loaded = cls_obj.from_pretrained(self.model_name, **kw)
                    if not hasattr(loaded, "generate"):
                        errors.append((cls_name, use_attn, f"Missing generate() on {type(loaded).__name__}"))
                        del loaded
                        loaded = None
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        continue
                    self.model = loaded.eval()
                    return
                except Exception as exc:
                    errors.append((cls_name, use_attn, repr(exc)))
                    if loaded is not None:
                        del loaded
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    continue

        formatted_errors = "; ".join(f"{c}(use_attn={a}): {e}" for c, a, e in errors)
        raise RuntimeError(f"Failed to load HF VLM '{self.model_name}': [{formatted_errors}]")

    def supports_multiview(self) -> bool:
        return True

    def capability_report(self) -> Dict[str, Any]:
        components = resolve_decoder_components(self.model)
        mid_layers = get_middle_band_indices(len(components.layers))
        if not mid_layers:
            raise RuntimeError(f"Empty middle_band_layers for {self.model_name}")
        for idx in mid_layers:
            if getattr(components.layers[idx], "self_attn", None) is None:
                raise RuntimeError(f"Layer {idx} missing self_attn for {self.model_name}")

        attn_impl = _inspect_attn_implementation(self.model)
        if attn_impl == "eager":
            raise RuntimeError(
                f"Unexpected attn_implementation='eager' on {self.model_name}; "
                "R-FOVEA requires sdpa/flash_attention_2."
            )

        img_proc = getattr(self.processor, "image_processor", None)
        ip_max = getattr(img_proc, "max_pixels", None) if img_proc is not None else None
        ip_size = getattr(img_proc, "size", None) if img_proc is not None else None
        ip_le = ip_size.get("longest_edge") if isinstance(ip_size, dict) else None

        return {
            "model_name": str(self.model_name),
            "arch": components.arch_family,
            "attn_implementation": attn_impl,
            "num_layers": len(components.layers),
            "middle_band_layers": list(mid_layers),
            "supports_mrope": components.mrope_section is not None,
            "supports_logits_to_keep": bool(self._supports_logits_to_keep),
            "supports_multiview": bool(self.supports_multiview()),
            "dynamic_cache_mode": _detect_dynamic_cache_mode(),
            "img_proc_max_pixels": int(ip_max) if isinstance(ip_max, (int, float)) else None,
            "img_proc_longest_edge": int(ip_le) if isinstance(ip_le, (int, float)) else None,
        }

    def _model_device(self) -> torch.device:
        dev = getattr(self.model, "device", None)
        if dev is not None:
            return torch.device(dev)
        p0 = next(self.model.parameters(), None)
        return p0.device if p0 is not None else torch.device("cpu")

    def _get_stop_ids(self) -> List[int]:
        stop_ids: List[int] = []
        eos_std = getattr(self.tokenizer, "eos_token_id", None)
        if isinstance(eos_std, int) and eos_std >= 0:
            stop_ids.append(eos_std)
        elif isinstance(eos_std, (list, tuple)):
            for eid in eos_std:
                if isinstance(eid, int) and eid >= 0 and eid not in stop_ids:
                    stop_ids.append(eid)
        unk_id = getattr(self.tokenizer, "unk_token_id", None)
        for tok_str in ("<|im_end|>", "<|eot_id|>", "<|END_OF_TURN_TOKEN|>"):
            if hasattr(self.tokenizer, "convert_tokens_to_ids"):
                tid = self.tokenizer.convert_tokens_to_ids(tok_str)
                if isinstance(tid, int) and tid >= 0 and tid != unk_id and tid not in stop_ids:
                    stop_ids.append(tid)
        return stop_ids

    def _get_eos_id(self) -> int:
        stop_ids = self._get_stop_ids()
        return stop_ids[0] if stop_ids else 0

    def _get_pad_id(self) -> int:
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        if isinstance(pad_id, int) and pad_id >= 0:
            return pad_id
        return self._get_eos_id()

    def count_candidate_tokens(self, candidates: Sequence[str]) -> List[int]:
        counts: List[int] = []
        for cand in candidates:
            toks = self.tokenizer.encode(str(cand), add_special_tokens=False)
            counts.append(max(1, len(toks) + 1))
        return counts

    def clear_cache(self) -> None:
        self._prefix_cache.clear()
        self._a_gen_cache.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _prepare_inputs(
        self,
        images: Sequence[Union[Image.Image, Sequence[Image.Image]]],
        prompts: Sequence[str],
    ) -> Dict[str, Any]:
        dev = self._model_device()
        view_lists = [_as_image_list(v) for v in images]
        flat_images = [im for vlist in view_lists for im in vlist]
        if hasattr(self.processor, "apply_chat_template"):
            messages_batch = [
                [
                    {
                        "role": "user",
                        "content": [{"type": "image", "image": im} for im in vlist]
                        + [{"type": "text", "text": pr}],
                    }
                ]
                for vlist, pr in zip(view_lists, prompts)
            ]
            try:
                tmpl_kwargs: Dict[str, Any] = {
                    "add_generation_prompt": True,
                    "tokenize": True,
                    "return_dict": True,
                    "return_tensors": "pt",
                }
                if len(messages_batch) > 1:
                    tmpl_kwargs["padding"] = True
                inp = self.processor.apply_chat_template(
                    messages_batch if len(messages_batch) > 1 else messages_batch[0],
                    **tmpl_kwargs,
                )
            except Exception:
                texts = [
                    self.processor.apply_chat_template(m, add_generation_prompt=True, tokenize=False)
                    for m in messages_batch
                ]
                inp = self.processor(
                    text=texts,
                    images=flat_images,
                    padding=True,
                    return_tensors="pt",
                )
        else:
            inp = self.processor(
                images=flat_images,
                text=list(prompts),
                padding=True,
                return_tensors="pt",
            )

        out: Dict[str, Any] = {}
        for k, v in inp.items():
            if isinstance(v, torch.Tensor):
                if v.is_floating_point():
                    out[k] = v.to(device=dev, dtype=self.dtype)
                else:
                    out[k] = v.to(device=dev)
            else:
                out[k] = v

        # Synthesize mm_token_type_ids if image_grid_thw present and model accepts it
        img_tok_id = getattr(getattr(self.model, "config", None), "image_token_id", None)
        if (
            "image_grid_thw" in out
            and "mm_token_type_ids" not in out
            and isinstance(img_tok_id, int)
            and img_tok_id >= 0
            and "input_ids" in out
            and self._supports_mm_token_type_ids
        ):
            out["mm_token_type_ids"] = (out["input_ids"] == int(img_tok_id)).to(torch.int32)

        return out

    def _call_model_forward(self, **kwargs: Any) -> Any:
        try:
            return self.model(**kwargs)
        except Exception as err:
            if "cudnn" in str(err).lower():
                torch.backends.cudnn.enabled = False
                return self.model(**kwargs)
            if _is_oom_error(err):
                self._prefix_cache.clear()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                return self.model(**kwargs)
            raise

    @staticmethod
    def _clone_rope_deltas(model: Any) -> Optional[torch.Tensor]:
        for target in (model, getattr(model, "model", None)):
            if target is None:
                continue
            rd = getattr(target, "rope_deltas", None)
            if isinstance(rd, torch.Tensor):
                return rd.detach().clone()
        return None

    @staticmethod
    def _set_rope_deltas(model: Any, val: torch.Tensor) -> None:
        inner = getattr(model, "model", None)
        if inner is not None and hasattr(inner, "rope_deltas"):
            inner.rope_deltas = val
        elif hasattr(model, "rope_deltas"):
            model.rope_deltas = val

    @staticmethod
    def _build_step_position_ids(
        attn_mask: torch.Tensor,
        cache_pos: torch.Tensor,
        rope_deltas: Optional[torch.Tensor],
    ) -> torch.Tensor:
        bsz = int(attn_mask.shape[0])
        seq_len = int(cache_pos.numel())
        if rope_deltas is not None:
            rd = rope_deltas.to(device=attn_mask.device).reshape(1, bsz, 1)
            return (cache_pos.view(1, 1, seq_len) + rd).expand(3, bsz, seq_len)
        return (attn_mask.long().cumsum(-1) - 1)[:, -seq_len:]

    def _extract_single_prompt_attention(
        self, image: Image.Image, query_text: str
    ) -> Tuple[Dict[int, torch.Tensor], Tuple[int, int]]:
        with torch.inference_mode():
            inputs = self._prepare_inputs([image], [query_text])
            input_ids = inputs["input_ids"]
            seq_len = int(input_ids.shape[1])
            attn_mask = inputs.get("attention_mask")

            grid_spec = extract_visual_grid_spec(
                self.model,
                input_ids,
                image.size,
                tokenizer=self.tokenizer,
                image_grid_thw=inputs.get("image_grid_thw"),
                arch_family=self._decoder_components.arch_family,
            )
            q_abs = find_query_token_indices(
                input_ids,
                grid_spec.vis_grid_indices,
                tokenizer=self.tokenizer,
                query_text=query_text,
            )

            fwd_kwargs = dict(inputs)
            fwd_kwargs["use_cache"] = False
            fwd_kwargs["past_key_values"] = None
            fwd_kwargs["return_dict"] = True
            if self._supports_logits_to_keep:
                fwd_kwargs["logits_to_keep"] = 1

            with attach_rel_attention_hooks(
                components=self._decoder_components,
                middle_layers=self._middle_band_layers,
                grid_spec=grid_spec,
                q_abs_positions=q_abs,
                seq_len=seq_len,
                padding_mask=attn_mask,
            ) as captured:
                _ = self._call_model_forward(**fwd_kwargs)
            validate_captured_attention_maps(captured, self._middle_band_layers)
        return captured, grid_spec.grid_shape

    def extract_rel_attention(
        self,
        image: Image.Image,
        question: str,
        generic_prompt: str = GENERIC_PROMPT,
        use_relative_attention: bool = True,
    ) -> AttentionResult:
        rgb = image.convert("RGB") if image.mode != "RGB" else image
        gen_key = (_make_image_key(rgb), str(self.model_name), str(generic_prompt))
        cached_gen = self._a_gen_cache.get(gen_key) if use_relative_attention else None
        a_gen_maps: Optional[Dict[int, torch.Tensor]] = None

        try:
            a_q_maps, grid_shape = self._extract_single_prompt_attention(rgb, question)
            if use_relative_attention:
                if cached_gen is not None:
                    a_gen_maps, gen_grid_shape = cached_gen
                    if gen_grid_shape != grid_shape:
                        cached_gen = None
                        a_gen_maps = None
                if cached_gen is None:
                    a_gen_maps, _ = self._extract_single_prompt_attention(rgb, generic_prompt)
                    self._a_gen_cache.put(gen_key, (a_gen_maps, grid_shape))
        except Exception as err:
            if not _is_oom_error(err):
                raise
            self.clear_cache()
            a_q_maps, grid_shape = self._extract_single_prompt_attention(rgb, question)
            if use_relative_attention:
                a_gen_maps, _ = self._extract_single_prompt_attention(rgb, generic_prompt)
                self._a_gen_cache.put(gen_key, (a_gen_maps, grid_shape))

        return compute_rel_attention_map(
            a_q_by_layer=a_q_maps,
            a_gen_by_layer=a_gen_maps,
            image_size=rgb.size,
            grid_shape=grid_shape,
            middle_layers=self._middle_band_layers,
            use_relative_attention=use_relative_attention,
        )

    def _get_or_prefill_prefix(
        self, image: Union[Image.Image, Sequence[Image.Image]], prompt: str
    ) -> Tuple[Any, torch.Tensor, int, torch.Tensor, Optional[torch.Tensor]]:
        cache_key = (_make_view_key(image), prompt)
        cached = self._prefix_cache.get(cache_key)
        if cached is not None:
            return cached

        inputs = self._prepare_inputs([image], [prompt])
        input_ids = inputs["input_ids"]
        attn_mask = inputs.get("attention_mask")
        if attn_mask is None:
            attn_mask = torch.ones_like(input_ids, dtype=torch.long)
        prefix_len = int(input_ids.shape[1])

        fwd_kwargs = dict(inputs)
        fwd_kwargs["use_cache"] = True
        fwd_kwargs["return_dict"] = True
        if self._supports_logits_to_keep:
            fwd_kwargs["logits_to_keep"] = 1

        with torch.inference_mode():
            out = self._call_model_forward(**fwd_kwargs)
            prefill_logits = out.logits[:, -1, :].detach()
            prefix_kv = out.past_key_values
            rope_deltas = self._clone_rope_deltas(self.model)

        entry = (prefix_kv, prefill_logits, prefix_len, attn_mask.detach(), rope_deltas)
        self._prefix_cache.put(cache_key, entry)
        return entry

    def _decode_batch_decode(self, token_ids: torch.Tensor) -> List[str]:
        if hasattr(self.processor, "batch_decode"):
            return [s.strip() for s in self.processor.batch_decode(token_ids, skip_special_tokens=True)]
        if hasattr(self.tokenizer, "batch_decode"):
            return [s.strip() for s in self.tokenizer.batch_decode(token_ids, skip_special_tokens=True)]
        return [str(x).strip() for x in token_ids]

    def generate_view(
        self,
        image: Union[Image.Image, Sequence[Image.Image]],
        prompt: str,
        max_new_tokens: int = 48,
        blind_image: Optional[Union[Image.Image, Sequence[Image.Image]]] = None,
        lambda_cd: float = 0.0,
    ) -> str:
        del blind_image, lambda_cd
        inputs = self._prepare_inputs([image], [prompt])
        prompt_len = int(inputs["input_ids"].shape[1])
        gen_kwargs = dict(
            **inputs,
            max_new_tokens=max(1, int(max_new_tokens)),
            do_sample=False,
            use_cache=True,
            return_dict_in_generate=True,
        )

        def _run_generate_once() -> Any:
            with torch.inference_mode():
                try:
                    return self.model.generate(**gen_kwargs)
                except Exception as err:
                    if "cudnn" in str(err).lower():
                        torch.backends.cudnn.enabled = False
                        return self.model.generate(**gen_kwargs)
                    raise

        try:
            out = _run_generate_once()
        except Exception as err:
            if not _is_oom_error(err):
                raise
            self._prefix_cache.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            out = _run_generate_once()

        sequences = out.sequences if hasattr(out, "sequences") else out
        gen_tokens = sequences[:, prompt_len:]
        return self._decode_batch_decode(gen_tokens)[0]

    def _score_prefix_candidates(
        self,
        prefix_kv: Any,
        prefill_logits: torch.Tensor,
        prefix_len: int,
        prefix_attn: torch.Tensor,
        rope_deltas: Optional[torch.Tensor],
        cand_id_lists: Sequence[List[int]],
    ) -> List[float]:
        n_cand = len(cand_id_lists)
        if n_cand == 0:
            return []

        log_p0 = F.log_softmax(prefill_logits.float(), dim=-1)  # [1, V]
        t0_scores = [float(log_p0[0, ids[0]].item()) if ids else 0.0 for ids in cand_id_lists]

        l_max = max(len(ids) for ids in cand_id_lists)
        if l_max <= 1:
            return t0_scores

        pad_id = self._get_pad_id()
        dev = prefill_logits.device
        chunk_cap = 2 if self._is_large else 8
        out_scores = list(t0_scores)

        for start in range(0, n_cand, chunk_cap):
            sub = cand_id_lists[start : start + chunk_cap]
            if max(len(ids) for ids in sub) <= 1:
                continue

            def _score_chunk(sub_list: Sequence[List[int]], offset: int) -> None:
                cur_mc = len(sub_list)
                cur_lmax = max(len(ids) for ids in sub_list)
                cont_len = cur_lmax - 1
                cand_in = torch.full((cur_mc, cont_len), pad_id, dtype=torch.long, device=dev)
                cand_tgt = torch.zeros((cur_mc, cont_len), dtype=torch.long, device=dev)
                valid_mask = torch.zeros((cur_mc, cont_len), dtype=torch.bool, device=dev)

                for row_i, ids in enumerate(sub_list):
                    n_cont = len(ids) - 1
                    if n_cont > 0:
                        cand_in[row_i, :n_cont] = torch.tensor(ids[:-1], dtype=torch.long, device=dev)
                        cand_tgt[row_i, :n_cont] = torch.tensor(ids[1:], dtype=torch.long, device=dev)
                        valid_mask[row_i, :n_cont] = True

                kv_rep = _replicate_past_kv(prefix_kv, cur_mc)
                if rope_deltas is not None:
                    rd_rep = rope_deltas.reshape(1, -1).repeat_interleave(cur_mc, dim=0)
                    self._set_rope_deltas(self.model, rd_rep)
                else:
                    rd_rep = None

                cpos = torch.arange(prefix_len, prefix_len + cont_len, dtype=torch.long, device=dev)
                full_attn = torch.cat(
                    [
                        prefix_attn.repeat_interleave(cur_mc, dim=0),
                        torch.ones((cur_mc, cont_len), dtype=prefix_attn.dtype, device=dev),
                    ],
                    dim=1,
                )
                cont_pids = self._build_step_position_ids(full_attn, cpos, rd_rep)

                # Never pass mm_token_type_ids on continuation text tokens
                out = self._call_model_forward(
                    input_ids=cand_in,
                    attention_mask=full_attn,
                    position_ids=cont_pids,
                    cache_position=cpos,
                    past_key_values=kv_rep,
                    use_cache=False,
                    return_dict=True,
                )
                log_p = F.log_softmax(out.logits.float(), dim=-1)
                gathered = log_p.gather(dim=-1, index=cand_tgt.unsqueeze(-1)).squeeze(-1)
                seq_sum = (gathered * valid_mask.float()).sum(dim=-1)
                for row_i in range(cur_mc):
                    out_scores[offset + row_i] = t0_scores[offset + row_i] + float(seq_sum[row_i].item())
                del kv_rep, out, log_p

            try:
                _score_chunk(sub, start)
            except Exception:
                # OOM / custom-cache safe sequential batch_size=1 fallback (never images=[view]*M)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                for row_i, single_ids in enumerate(sub):
                    _score_chunk([single_ids], start + row_i)

        return out_scores

    def _encode_candidates(self, candidates: Sequence[str]) -> List[List[int]]:
        eos_id = self._get_eos_id()
        return [
            list(self.tokenizer.encode(str(cand), add_special_tokens=False)) + [eos_id]
            for cand in candidates
        ]

    def score_candidates_single_view(
        self,
        view: Union[Image.Image, Sequence[Image.Image]],
        prompt: str,
        candidates: Sequence[str],
    ) -> List[float]:
        if not candidates:
            return []
        cand_id_lists = self._encode_candidates(candidates)
        with torch.inference_mode():
            v_kv, v_logits, v_len, v_attn, v_rd = self._get_or_prefill_prefix(view, prompt)
            return self._score_prefix_candidates(v_kv, v_logits, v_len, v_attn, v_rd, cand_id_lists)

    def score_candidates_views(
        self,
        views: Sequence[Union[Image.Image, Sequence[Image.Image]]],
        prompt: str,
        candidates: Sequence[str],
    ) -> List[List[float]]:
        if not views:
            return []
        if not candidates:
            return [[] for _ in views]
        cand_id_lists = self._encode_candidates(candidates)
        scores: List[List[float]] = []
        with torch.inference_mode():
            for view in views:
                v_kv, v_logits, v_len, v_attn, v_rd = self._get_or_prefill_prefix(view, prompt)
                scores.append(self._score_prefix_candidates(v_kv, v_logits, v_len, v_attn, v_rd, cand_id_lists))
        return scores


# ==============================================================================
# MOCK R-FOVEA ADAPTER (CPU TESTS & --mock END-TO-END RUNS)
# ==============================================================================


class MockRelFoveaAdapter:
    """Deterministic CPU-only mock adapter implementing `RelFoveaAdapter`."""

    supports_visual_cd: bool = False

    def __init__(
        self,
        model_name: str = "mock-vlm",
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
        grid_size: Tuple[int, int] = (16, 16),
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.dtype = dtype
        self.supports_visual_cd = False
        self.grid_size = (int(grid_size[0]), int(grid_size[1]))
        self.middle_layers = [8, 12, 16]
        self._a_gen_cache = _BoundedLRUCache(max_entries=32)
        self.calls: List[Tuple[str, Tuple[int, int]]] = []
        self.a_gen_computes: int = 0

    def supports_multiview(self) -> bool:
        return True

    def capability_report(self) -> Dict[str, Any]:
        return {
            "model_name": str(self.model_name),
            "arch": "mock",
            "attn_implementation": "sdpa",
            "num_layers": 24,
            "middle_band_layers": list(self.middle_layers),
            "supports_mrope": False,
            "supports_logits_to_keep": True,
            "supports_multiview": True,
            "dynamic_cache_mode": _detect_dynamic_cache_mode(),
            "img_proc_max_pixels": None,
            "img_proc_longest_edge": None,
        }

    def clear_cache(self) -> None:
        self._a_gen_cache.clear()

    def count_candidate_tokens(self, candidates: Sequence[str]) -> List[int]:
        return [max(1, len(str(c).strip().split())) + 1 for c in candidates]

    def _view_signal(self, image: Union[Image.Image, Sequence[Image.Image]]) -> float:
        imgs = _as_image_list(image)
        sigs: List[float] = []
        for im in imgs:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32)
            if arr.size == 0:
                sigs.append(0.0)
                continue
            gray = arr.mean(axis=2)
            gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1])).mean()
            gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :])).mean()
            sigs.append(float((np.std(arr) + 2.0 * (gx + gy)) / 255.0))
        return float(max(sigs)) if sigs else 0.0

    def _compute_mock_a_gen(self, image: Image.Image) -> Dict[int, torch.Tensor]:
        h_g, w_g = self.grid_size
        base = torch.full((4, h_g, w_g), 0.0015, dtype=torch.float32)
        # Corner attention sinks suppressed by ReLU(A_q - A_gen)
        base[:, 0, 0] += 0.25
        base[:, 0, -1] += 0.15
        out: Dict[int, torch.Tensor] = {}
        for idx, l_idx in enumerate(self.middle_layers):
            out[l_idx] = base * (1.0 + 0.05 * idx)
        self.a_gen_computes += 1
        del image
        return out

    def extract_rel_attention(
        self,
        image: Image.Image,
        question: str,
        generic_prompt: str = GENERIC_PROMPT,
        use_relative_attention: bool = True,
    ) -> AttentionResult:
        rgb = image.convert("RGB") if image.mode != "RGB" else image
        self.calls.append(("extract_rel_attention", rgb.size))
        gen_key = (_make_image_key(rgb), str(self.model_name), str(generic_prompt))
        a_gen = self._a_gen_cache.get(gen_key)
        if a_gen is None:
            a_gen = self._compute_mock_a_gen(rgb)
            self._a_gen_cache.put(gen_key, a_gen)

        h_g, w_g = self.grid_size
        arr = np.asarray(rgb.resize((w_g * 4, h_g * 4), Image.Resampling.BILINEAR), dtype=np.float32).mean(axis=2)
        gx = np.abs(np.diff(arr, axis=1, prepend=arr[:, :1]))
        gy = np.abs(np.diff(arr, axis=0, prepend=arr[:1, :]))
        edge = (gx + gy).reshape(h_g, 4, w_g, 4).mean(axis=(1, 3))
        edge_t = torch.from_numpy(edge).float()
        edge_norm = edge_t / (float(edge_t.sum().item()) + 1e-6)

        q_bias = 1.0 + 0.01 * (sum(ord(ch) for ch in str(question)) % 7)
        a_q: Dict[int, torch.Tensor] = {}
        for idx, l_idx in enumerate(self.middle_layers):
            layer_map = torch.zeros((4, h_g, w_g), dtype=torch.float32)
            for h_idx in range(4):
                # Sharp heads respond to edge contrast; keep shared corner sink
                scale = (0.35 + 0.15 * h_idx) * q_bias if h_idx < 3 else 0.02
                layer_map[h_idx] = a_gen[l_idx][h_idx] + scale * edge_norm
            a_q[l_idx] = layer_map

        return compute_rel_attention_map(
            a_q_by_layer=a_q,
            a_gen_by_layer=a_gen if use_relative_attention else None,
            image_size=rgb.size,
            grid_shape=self.grid_size,
            middle_layers=self.middle_layers,
            use_relative_attention=use_relative_attention,
        )

    def generate_view(
        self,
        image: Union[Image.Image, Sequence[Image.Image]],
        prompt: str,
        max_new_tokens: int = 48,
        blind_image: Optional[Union[Image.Image, Sequence[Image.Image]]] = None,
        lambda_cd: float = 0.0,
    ) -> str:
        del max_new_tokens, blind_image, lambda_cd
        last_im = _as_image_list(image)[-1]
        self.calls.append(("generate_view", last_im.size))
        sig = self._view_signal(image)
        if sig < 1e-4:
            return "không rõ"
        w, h = last_im.size
        is_verb = "nguyên văn" in prompt.lower() or "đầy đủ" in prompt.lower()
        if is_verb:
            return f"Cửa hàng ABC {w}x{h}"
        return "Cửa hàng ABC"

    def score_candidates_single_view(
        self,
        view: Union[Image.Image, Sequence[Image.Image]],
        prompt: str,
        candidates: Sequence[str],
    ) -> List[float]:
        del prompt
        if not candidates:
            return []
        sig = self._view_signal(view)
        scores: List[float] = []
        for cand in candidates:
            tok_len = max(1, len(str(cand).strip().split()))
            digest = int.from_bytes(hashlib.md5(str(cand).encode("utf-8")).digest()[:2], "little") % 100
            base = -2.2 * tok_len - 0.0005 * digest
            vis_boost = (1.2 + sig * 12.0) * min(4.0, 0.45 * tok_len)
            scores.append(float(base + vis_boost))
        return scores

    def score_candidates_views(
        self,
        views: Sequence[Union[Image.Image, Sequence[Image.Image]]],
        prompt: str,
        candidates: Sequence[str],
    ) -> List[List[float]]:
        if not views:
            return []
        if not candidates:
            return [[] for _ in views]
        return [self.score_candidates_single_view(v, prompt, candidates) for v in views]


# ==============================================================================
# FACTORY HELPER
# ==============================================================================


def build_adapter(
    model_name: str,
    dtype: Union[str, torch.dtype] = "bf16",
    device: str = "cuda",
    hf_token: Optional[str] = None,
    mock: bool = False,
) -> RelFoveaAdapter:
    """Construct the appropriate pure-forward `RelFoveaAdapter` for `model_name`."""
    eff_device = device if (mock or not str(device).startswith("cuda") or torch.cuda.is_available()) else "cpu"
    resolved_dtype = (
        dtype if isinstance(dtype, torch.dtype) else resolve_torch_dtype(dtype, device=eff_device)
    )
    if mock:
        return MockRelFoveaAdapter(model_name=model_name, device="cpu", dtype=torch.float32)

    arch = resolve_model_arch(model_name)
    if arch == "vintern":
        return VinternAdapter(
            model_name=model_name,
            dtype=resolved_dtype,
            device=eff_device,
            hf_token=hf_token,
        )
    return HFVLMAdapter(
        model_name=model_name,
        dtype=resolved_dtype,
        device=eff_device,
        hf_token=hf_token,
    )
