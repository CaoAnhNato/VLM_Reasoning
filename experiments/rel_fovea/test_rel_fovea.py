# -*- coding: utf-8 -*-
"""
Black-Box Acceptance, Numerical-Reference, AST & Anti-Cheating Test Suite
for `experiments/rel_fovea/` (SPEC.md §4).

Covers ALL 6 verification sections on CPU without loading real VLMs:
  1. Config & <=4 tunable parameter budget (`config.py`).
  2. Zero-OOM post-RoPE Rel-Att localization (`localization.py`):
     - Layer unwrapping (`InternVLChatModel`, `Qwen2_5_VL`, `Cohere2`)
     - `_attn_implementation` untouched (`"sdpa"` != `"eager"`), `output_attentions` never `True`
     - Numerical parity of post-RoPE `Q_q @ K_all^T` hook vs dense reference:
       (a) 1D RoPE + GQA (`num_kv_groups = 4`)
       (b) 3D M-RoPE (`mrope_section = [2, 1, 1]`) + GQA
     - Full-row causal softmax BEFORE visual slicing (adversarial non-visual causal logit injection)
     - Vintern trailing thumbnail exclusion & Qwen2.5-VL `image_grid_thw` 2x2 merge parsing
     - `A_gen` caching, `ReLU(A_q - A_gen)`, spatial entropy weights, `tau_sal`/`p_ctx` region extraction
  3. Isotropic GazeEarth foveation & smooth counterfactual (`foveation.py`):
     - `Phi_R` strict monotonicity, C^0 continuity, isotropic `abs(s_x - s_y) < 1e-4`, edge cases
     - `crop_native_padded`, `make_smooth_counterfactual` (100% bit-identical outside `R_1_tilde`), `build_blind_mean_rgb`
  4. Adapters & `transformers==5.24.1` compatibility (`adapters.py`):
     - `DynamicCache.layers` mock (NO `.key_cache`/`.value_cache`)
     - `Qwen2VLImageProcessor` dual cap (`max_pixels` AND `size["longest_edge"] <= 1024*28*28`)
     - Explicit 3D M-RoPE `position_ids` + `mm_token_type_ids`, `L_max==1`, `L_max>=2`, `batch_size=1` OOM fallback
     - Fail-loud `capability_report()` telemetry & error propagation
  5. Pipeline & `--mock` CLI end-to-end (`pipeline.py`, `run_benchmark.py`):
     - Non-colon prompts, exact string dedup preserving Vietnamese diacritics
     - `I_empty` grounding filter + fallback, self-diagnosing miss gate (`Delta_cf(h_0) <= 0` vs `> 0`)
     - All 3 `focus_mode` variants (`"fovea"`, `"crop_joint"`, `"fovea_crop"`) + secondary `R_2`
     - `--mock` CLI (`--tune60 --limit 5`, `--holdout140 --limit 5`, `--full`, `--multi-proc 2 --tune60 --limit 6`)
  6. AST static & protected-path immutability checks (SHA-256, `git diff`, zero `re.sub`/stopwords/GT leakage).
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import inspect
import json
import math
import os
import subprocess
import sys
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

EXP_DIR = os.path.join(ROOT, "experiments", "rel_fovea")
DATASET_PATH = os.path.join(ROOT, "results", "swintextspotter_auto_annot", "answer_bboxes_400_verified.json")
METRICS_PATH = os.path.join(ROOT, "scripts", "benchmark", "metrics.py")

EXPECTED_METRICS_SHA256 = "CD7CB384025661E2D9ABEF9311A6B1579F776DF421B15862F226A4109A5F0254"
EXPECTED_DATASET_SHA256 = "6B5854C940FD6412AEB2C837126EDD5467799637E7E3EEB86172ADC3CFD7BEE9"


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().upper()


def _import_mod(name: str):
    return importlib.import_module(f"experiments.rel_fovea.{name}")


# ==============================================================================
# SHARED TEST HELPERS & DETERMINISTIC CPU MOCKS
# ==============================================================================


class MockTokenizer:
    """Collision-free tokenizer supporting special vision/chat tokens and Vietnamese diacritics."""

    SPECIAL = {
        "<pad>": 0,
        "<unk>": 1,
        "<IMG_CONTEXT>": 2,
        "<|image_pad|>": 2,
        "<img>": 3,
        "</img>": 4,
        "<|vision_start|>": 3,
        "<|vision_end|>": 4,
        "<|im_start|>": 5,
        "<|im_end|>": 6,
    }

    def __init__(self, vocab_size: int = 512) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.unk_token_id = 1
        self.eos_token_id = 6
        self.padding_side = "left"
        self.pad_token = "<pad>"
        self.eos_token = "<|im_end|>"
        self._tok2id: Dict[str, int] = dict(self.SPECIAL)
        self._id2tok: Dict[int, str] = {}
        for tok, tid in self.SPECIAL.items():
            self._id2tok.setdefault(tid, tok)
        self._next_id = max(self.SPECIAL.values()) + 1

    def _id_for(self, piece: str) -> int:
        if piece in self._tok2id:
            return self._tok2id[piece]
        tid = self._next_id
        if tid >= self.vocab_size:
            raise RuntimeError(f"MockTokenizer vocab exhausted ({self.vocab_size})")
        self._next_id += 1
        self._tok2id[piece] = tid
        self._id2tok[tid] = piece
        return tid

    def _split(self, text: str) -> List[str]:
        if not text:
            return []
        out: List[str] = []
        i = 0
        specials = sorted(self.SPECIAL.keys(), key=len, reverse=True)
        while i < len(text):
            sp = next((s for s in specials if text.startswith(s, i)), None)
            if sp is not None:
                out.append(sp)
                i += len(sp)
                continue
            start = i
            while i < len(text) and text[i].isspace():
                i += 1
            if i < len(text):
                if text[i].isalnum():
                    while i < len(text) and text[i].isalnum():
                        i += 1
                else:
                    i += 1
            out.append(text[start:i])
        return out

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        del add_special_tokens
        return [self._id_for(p) for p in self._split(text)]

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._id_for(tok)

    def __call__(self, text, return_tensors=None, add_special_tokens=False, **kwargs):
        del kwargs
        if isinstance(text, list):
            encoded = [self.encode(t, add_special_tokens=add_special_tokens) for t in text]
            if return_tensors == "pt":
                max_l = max(len(x) for x in encoded)
                padded = [[self.pad_token_id] * (max_l - len(x)) + x for x in encoded]
                t = torch.tensor(padded, dtype=torch.long)
                return SimpleNamespace(input_ids=t, attention_mask=(t != self.pad_token_id).long())
            return {"input_ids": encoded}
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if return_tensors == "pt":
            t = torch.tensor([ids], dtype=torch.long)
            return SimpleNamespace(input_ids=t, attention_mask=torch.ones_like(t))
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        if isinstance(ids, torch.Tensor):
            id_list = [int(x) for x in ids.reshape(-1).tolist()]
        else:
            id_list = [int(x) for x in ids]
        special_ids = set(self.SPECIAL.values())
        pieces = []
        for tid in id_list:
            if skip_special_tokens and tid in special_ids:
                continue
            pieces.append(self._id2tok.get(tid, f"w{tid}"))
        return "".join(pieces)


class MockDynamicCacheV5:
    """
    Mimics transformers==5.24.1 DynamicCache:
    ONLY `.layers = [SimpleNamespace(keys=..., values=...)]`, NO `.key_cache`/`.value_cache`.
    """

    def __init__(self, layers_kv: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None) -> None:
        self.layers: List[SimpleNamespace] = []
        self.repeat_calls: List[int] = []
        self.crop_calls: List[int] = []
        if layers_kv:
            for k, v in layers_kv:
                self.layers.append(SimpleNamespace(keys=k, values=v))

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if not self.layers or layer_idx >= len(self.layers):
            return 0
        return int(self.layers[layer_idx].keys.shape[2])

    def batch_repeat_interleave(self, repeats: int) -> None:
        self.repeat_calls.append(int(repeats))
        for layer in self.layers:
            layer.keys = layer.keys.repeat_interleave(repeats, dim=0)
            layer.values = layer.values.repeat_interleave(repeats, dim=0)

    def crop(self, max_length: int) -> None:
        self.crop_calls.append(int(max_length))
        for layer in self.layers:
            layer.keys = layer.keys[:, :, :max_length, :]
            layer.values = layer.values[:, :, :max_length, :]


def _ref_rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _ref_apply_1d_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # cos, sin: [B, seq, head_dim] -> [B, 1, seq, head_dim]
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    return (x * c) + (_ref_rotate_half(x) * s)


def _ref_apply_mrope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mrope_section: Sequence[int]
) -> torch.Tensor:
    # cos, sin: [3, B, seq, head_dim]
    sec = [int(s) * 2 for s in mrope_section]
    cos_m = torch.cat([m[i % 3] for i, m in enumerate(cos.split(sec, dim=-1))], dim=-1).unsqueeze(1)
    sin_m = torch.cat([m[i % 3] for i, m in enumerate(sin.split(sec, dim=-1))], dim=-1).unsqueeze(1)
    return (x * cos_m) + (_ref_rotate_half(x) * sin_m)


class MockRotaryEmb1D(nn.Module):
    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # position_ids: [B, seq]
        pos = position_ids.float()
        freqs = torch.einsum("bs,d->bsd", pos, self.inv_freq.to(pos.device))
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


class MockMRoPE3D(nn.Module):
    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if position_ids.dim() == 2:
            # Broadcast 1D [B, seq] -> 3D [3, B, seq] with distinct offsets to exercise mrope_section slicing
            p0 = position_ids
            pos3 = torch.stack([p0, p0 + 1, p0 * 2], dim=0)
        else:
            pos3 = position_ids
        freqs = torch.einsum("tbs,d->tbsd", pos3.float(), self.inv_freq.to(pos3.device))
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


class MockSDPAAttention(nn.Module):
    """Real PyTorch SDPA attention module with GQA and RoPE; never uses eager or output_attentions=True."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rotary_emb: nn.Module,
        mrope_section: Optional[List[int]] = None,
        layer_idx: int = 0,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_key_value_heads = num_kv_heads
        self.head_dim = head_dim
        self.scaling = head_dim ** -0.5
        self.layer_idx = layer_idx
        self.rotary_emb = rotary_emb
        self.mrope_section = mrope_section
        self.config = SimpleNamespace(_attn_implementation="sdpa")
        if mrope_section is not None:
            self.config.rope_parameters = {"mrope_section": list(mrope_section)}

        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)

        self.recorded_calls: List[Dict[str, Any]] = []

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Any = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        output_attentions: bool = False,
        **kwargs,
    ) -> Tuple[torch.Tensor]:
        assert output_attentions is not True, "output_attentions=True is strictly forbidden!"
        assert self.config._attn_implementation == "sdpa", "_attn_implementation mutated away from sdpa!"
        del kwargs

        bsz, q_len, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        if position_embeddings is None:
            if position_ids is None:
                position_ids = torch.arange(q_len, device=hidden_states.device).unsqueeze(0).expand(bsz, -1)
            cos, sin = self.rotary_emb(hidden_states, position_ids)
        else:
            cos, sin = position_embeddings

        self.recorded_calls.append(
            {
                "hidden_states": hidden_states.detach().clone(),
                "position_ids": None if position_ids is None else position_ids.detach().clone(),
                "position_embeddings": (cos.detach().clone(), sin.detach().clone()),
                "attention_mask": None if attention_mask is None else attention_mask.detach().clone(),
                "use_cache": use_cache,
                "past_key_values": past_key_values,
                "output_attentions": output_attentions,
            }
        )

        if cos.dim() == 4 and self.mrope_section is not None:
            q = _ref_apply_mrope(q, cos, sin, self.mrope_section)
            k = _ref_apply_mrope(k, cos, sin, self.mrope_section)
        else:
            q = _ref_apply_1d_rope(q, cos, sin)
            k = _ref_apply_1d_rope(k, cos, sin)

        n_rep = self.num_heads // self.num_key_value_heads
        if n_rep > 1:
            k = k.repeat_interleave(n_rep, dim=1)
            v = v.repeat_interleave(n_rep, dim=1)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=(q_len > 1))
        out = out.transpose(1, 2).contiguous().view(bsz, q_len, self.num_heads * self.head_dim)
        return (self.o_proj(out),)


class MockDecoderLayer(nn.Module):
    def __init__(self, self_attn: MockSDPAAttention) -> None:
        super().__init__()
        self.self_attn = self_attn

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> Tuple[torch.Tensor]:
        attn_out = self.self_attn(hidden_states, **kwargs)[0]
        return (hidden_states + 0.05 * attn_out,)


class MockInternVLRelAttModel(nn.Module):
    """
    24-layer InternVLChatModel-compatible CPU mock with real SDPA + 1D RoPE + GQA (num_kv_groups=4).
    Supports both Rel-Att hook extraction and candidate scoring / generation.
    """

    def __init__(
        self,
        vocab_size: int = 512,
        num_layers: int = 24,
        hidden_size: int = 16,
        num_heads: int = 8,
        num_kv_heads: int = 2,
        head_dim: int = 8,
        num_image_token: int = 4,
        max_dynamic_patch: int = 6,
    ) -> None:
        super().__init__()
        torch.manual_seed(42)
        self.num_image_token = num_image_token
        self.img_context_token_id = MockTokenizer.SPECIAL["<IMG_CONTEXT>"]
        self.system_message = "Bạn là trợ lý AI."
        self.config = SimpleNamespace(
            model_type="internvl_chat",
            _attn_implementation="sdpa",
            force_image_size=448,
            max_dynamic_patch=max_dynamic_patch,
            vision_config=SimpleNamespace(image_size=448),
            llm_config=SimpleNamespace(_attn_implementation="sdpa"),
        )
        self.recorded_forward_seq_lens: List[int] = []
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.rotary_emb = MockRotaryEmb1D(head_dim=head_dim)

        layers = nn.ModuleList(
            [
                MockDecoderLayer(
                    MockSDPAAttention(
                        hidden_size=hidden_size,
                        num_heads=num_heads,
                        num_kv_heads=num_kv_heads,
                        head_dim=head_dim,
                        rotary_emb=self.rotary_emb,
                        mrope_section=None,
                        layer_idx=i,
                    )
                )
                for i in range(num_layers)
            ]
        )

        parent = self

        class _Backbone(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed_tokens = parent.embed_tokens
                self.rotary_emb = parent.rotary_emb
                self.layers = layers

            def forward(
                self,
                inputs_embeds: Optional[torch.Tensor] = None,
                input_ids: Optional[torch.Tensor] = None,
                attention_mask: Optional[torch.Tensor] = None,
                position_ids: Optional[torch.Tensor] = None,
                past_key_values: Any = None,
                use_cache: bool = False,
                output_attentions: bool = False,
                cache_position: Optional[torch.Tensor] = None,
                return_dict: bool = True,
                **kwargs,
            ):
                assert output_attentions is not True
                del return_dict, kwargs
                if inputs_embeds is None:
                    inputs_embeds = self.embed_tokens(input_ids)
                bsz, seq_len, _ = inputs_embeds.shape
                parent.recorded_forward_seq_lens.append(int(seq_len))

                if position_ids is None:
                    if cache_position is not None:
                        position_ids = cache_position.view(1, -1).expand(bsz, -1)
                    elif past_key_values is not None:
                        past_len = past_key_values.get_seq_length() if hasattr(past_key_values, "get_seq_length") else 0
                        position_ids = torch.arange(
                            past_len, past_len + seq_len, device=inputs_embeds.device
                        ).unsqueeze(0).expand(bsz, -1)
                    else:
                        position_ids = torch.arange(seq_len, device=inputs_embeds.device).unsqueeze(0).expand(bsz, -1)

                pos_emb = self.rotary_emb(inputs_embeds, position_ids)
                h = inputs_embeds
                for layer in self.layers:
                    h = layer(
                        h,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        past_key_values=past_key_values,
                        position_embeddings=pos_emb,
                        use_cache=use_cache,
                        output_attentions=output_attentions,
                    )[0]

                kv_out = None
                if use_cache:
                    if past_key_values is None:
                        kv_out = MockDynamicCacheV5(
                            [(torch.zeros(bsz, 2, seq_len, 8), torch.zeros(bsz, 2, seq_len, 8)) for _ in range(len(self.layers))]
                        )
                    else:
                        kv_out = MockDynamicCacheV5(
                            [
                                (
                                    torch.cat([past_key_values.layers[i].keys, torch.zeros(bsz, 2, seq_len, 8)], dim=2),
                                    torch.cat([past_key_values.layers[i].values, torch.zeros(bsz, 2, seq_len, 8)], dim=2),
                                )
                                for i in range(len(self.layers))
                            ]
                        )
                return SimpleNamespace(last_hidden_state=h, past_key_values=kv_out)

        class _LM(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = SimpleNamespace(
                    vocab_size=vocab_size,
                    hidden_size=hidden_size,
                    _attn_implementation="sdpa",
                )
                self.model = _Backbone()
                self.lm_head = parent.lm_head

            def get_input_embeddings(self):
                return self.model.embed_tokens

            def forward(self, **kwargs):
                out = self.model(**kwargs)
                logits = self.lm_head(out.last_hidden_state)
                return SimpleNamespace(logits=logits, past_key_values=out.past_key_values)

        self.language_model = _LM()

    def extract_feature(self, pixel_values: torch.Tensor) -> torch.Tensor:
        n_tiles = pixel_values.shape[0]
        feats = torch.zeros(n_tiles, self.num_image_token, 16, dtype=pixel_values.dtype)
        for t in range(n_tiles):
            tile_pv = pixel_values[t].float()
            # Spatial pool into (side, side) features so visual cells have rich distinct K embeddings
            side = int(math.isqrt(self.num_image_token))
            pooled = F.adaptive_avg_pool2d(tile_pv.unsqueeze(0), (side, side)).squeeze(0)  # [3, side, side]
            flat = pooled.permute(1, 2, 0).reshape(self.num_image_token, 3)
            feats[t, :, :3] = flat.to(feats.dtype)
            feats[t, :, 3] = float(t + 1) * 0.25
        return feats


class MockQwen25VLProcessor:
    """Mock Qwen2.5-VL processor exposing dual max_pixels and size['longest_edge'] + image_grid_thw."""

    def __init__(self, tok: MockTokenizer, grid_thw: Tuple[int, int, int] = (1, 4, 6)) -> None:
        self.tokenizer = tok
        self.grid_thw = grid_thw
        self.image_processor = SimpleNamespace(
            max_pixels=4096 * 28 * 28,
            min_pixels=4 * 28 * 28,
            size={"shortest_edge": 56 * 28, "longest_edge": 4096 * 28 * 28},
        )
        self.recorded_image_sizes: List[Tuple[int, int]] = []

    def _num_vis_tokens(self) -> int:
        t_g, h_raw, w_raw = self.grid_thw
        return int(t_g) * (int(h_raw) // 2) * (int(w_raw) // 2)

    def apply_chat_template(
        self,
        messages,
        add_generation_prompt: bool = True,
        tokenize: bool = True,
        return_dict: bool = True,
        return_tensors: str = "pt",
        padding: bool = False,
        **kwargs,
    ):
        del add_generation_prompt, return_dict, padding, kwargs
        msg_list = messages if (isinstance(messages, list) and messages and isinstance(messages[0], list)) else [messages]
        text_parts = []
        imgs = []
        for single_conv in msg_list:
            for msg in single_conv:
                for item in msg.get("content", []):
                    if item.get("type") == "image":
                        imgs.append(item["image"])
                    elif item.get("type") == "text":
                        text_parts.append(str(item["text"]))
        for im in imgs:
            self.recorded_image_sizes.append(im.size)

        n_vis = self._num_vis_tokens()
        vis_blk = "<|vision_start|>" + ("<|image_pad|>" * n_vis) + "<|vision_end|>"
        prompt_str = "<|im_start|>user\n" + (vis_blk * len(imgs)) + " ".join(text_parts) + "<|im_end|>\n<|im_start|>assistant\n"
        if not tokenize:
            return prompt_str if len(msg_list) == 1 else [prompt_str for _ in msg_list]
        ids = self.tokenizer.encode(prompt_str)
        t = torch.tensor([ids for _ in msg_list], dtype=torch.long)
        mm_types = (t == self.tokenizer.SPECIAL["<|image_pad|>"]).to(torch.int32)
        out: Dict[str, Any] = {
            "input_ids": t,
            "attention_mask": torch.ones_like(t),
            "mm_token_type_ids": mm_types,
        }
        if imgs:
            out["pixel_values"] = torch.tensor(
                [[float(im.size[0]) / 100.0 + float(im.getextrema()[0][1] - im.getextrema()[0][0]) / 255.0, float(im.size[1]) / 100.0] for im in imgs],
                dtype=torch.float32,
            )
            out["image_grid_thw"] = torch.tensor([list(self.grid_thw) for _ in imgs], dtype=torch.long)
        return out

    def __call__(self, text=None, images=None, return_tensors="pt", padding=False, **kwargs):
        del kwargs, return_tensors, padding
        t_list = text if isinstance(text, list) else [text or ""]
        im_list = images if isinstance(images, list) else ([images] if images is not None else [])
        for im in im_list:
            self.recorded_image_sizes.append(im.size)
        n_vis = self._num_vis_tokens()
        vis_blk = "<|vision_start|>" + ("<|image_pad|>" * n_vis) + "<|vision_end|>"
        fixed_texts = []
        for s in t_list:
            s_str = str(s)
            if im_list and "<|image_pad|>" not in s_str:
                s_str = vis_blk + s_str
            fixed_texts.append(s_str)
        encoded = [self.tokenizer.encode(s) for s in fixed_texts]
        max_l = max(len(x) for x in encoded)
        padded = [[self.tokenizer.pad_token_id] * (max_l - len(x)) + x for x in encoded]
        t = torch.tensor(padded, dtype=torch.long)
        out: Dict[str, Any] = {
            "input_ids": t,
            "attention_mask": (t != self.tokenizer.pad_token_id).long(),
            "mm_token_type_ids": (t == self.tokenizer.SPECIAL["<|image_pad|>"]).to(torch.int32),
        }
        if im_list:
            out["pixel_values"] = torch.tensor(
                [[float(im.size[0]) / 100.0 + float(im.getextrema()[0][1] - im.getextrema()[0][0]) / 255.0, float(im.size[1]) / 100.0] for im in im_list],
                dtype=torch.float32,
            )
            out["image_grid_thw"] = torch.tensor([list(self.grid_thw) for _ in im_list], dtype=torch.long)
        return out

    def batch_decode(self, seqs, skip_special_tokens: bool = True) -> List[str]:
        return [self.tokenizer.decode(row, skip_special_tokens=skip_special_tokens) for row in seqs]

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)


class MockQwen25VLRelAttModel(nn.Module):
    """
    Qwen2.5-VL CPU mock (`model.model.language_model.layers`, `mrope_section=[2, 1, 1]`, GQA)
    with transformers==5.24.1 `DynamicCache.layers`, `rope_deltas`, `mm_token_type_ids`, and `logits_to_keep`.
    """

    def __init__(
        self,
        vocab_size: int = 512,
        num_layers: int = 12,
        hidden_size: int = 16,
        num_heads: int = 4,
        num_kv_heads: int = 2,
        head_dim: int = 8,
        mrope_section: Optional[List[int]] = None,
        fail_batched_cache: bool = False,
        token_logit_fn: Optional[Callable] = None,
    ) -> None:
        super().__init__()
        torch.manual_seed(7)
        if mrope_section is None:
            mrope_section = [2, 1, 1]
        self.vocab_size = vocab_size
        self.fail_batched_cache = fail_batched_cache
        self.token_logit_fn = token_logit_fn
        self.rope_deltas: Optional[torch.Tensor] = None
        self.recorded_logits_to_keep: List[Any] = []
        self.recorded_rope_deltas_at_cont: List[Optional[float]] = []
        self.recorded_cont_pos_shapes: List[Tuple[int, ...]] = []
        self.recorded_prefill_mm_types: List[bool] = []
        self.recorded_cont_mm_types: List[bool] = []
        self.recorded_forward_seq_lens: List[int] = []

        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            model_type="qwen2_5_vl",
            _attn_implementation="sdpa",
            image_token_id=MockTokenizer.SPECIAL["<|image_pad|>"],
            vision_config=SimpleNamespace(spatial_merge_size=2),
            text_config=SimpleNamespace(
                _attn_implementation="sdpa",
                rope_scaling={"mrope_section": list(mrope_section)},
            ),
            rope_scaling={"mrope_section": list(mrope_section)},
        )

        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.rotary_emb = MockMRoPE3D(head_dim=head_dim)
        layers = nn.ModuleList(
            [
                MockDecoderLayer(
                    MockSDPAAttention(
                        hidden_size=hidden_size,
                        num_heads=num_heads,
                        num_kv_heads=num_kv_heads,
                        head_dim=head_dim,
                        rotary_emb=self.rotary_emb,
                        mrope_section=list(mrope_section),
                        layer_idx=i,
                    )
                )
                for i in range(num_layers)
            ]
        )

        parent = self

        class _LanguageModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = layers
                self.rotary_emb = parent.rotary_emb
                self.config = SimpleNamespace(_attn_implementation="sdpa")

            def forward(self, hidden_states, position_ids, attention_mask=None, past_key_values=None, use_cache=False, output_attentions=False):
                pos_emb = self.rotary_emb(hidden_states, position_ids)
                h = hidden_states
                for layer in self.layers:
                    h = layer(
                        h,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        past_key_values=past_key_values,
                        position_embeddings=pos_emb,
                        use_cache=use_cache,
                        output_attentions=output_attentions,
                    )[0]
                return h

        class _OuterModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed_tokens = parent.embed
                self.language_model = _LanguageModel()

        self.model = _OuterModel()

    def get_input_embeddings(self):
        return self.embed

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        cache_position: Optional[torch.Tensor] = None,
        mm_token_type_ids: Optional[torch.Tensor] = None,
        past_key_values: Any = None,
        use_cache: bool = True,
        logits_to_keep: int = 0,
        output_attentions: bool = False,
        **kwargs,
    ):
        assert output_attentions is not True
        del kwargs, image_grid_thw
        bsz, seq_len = input_ids.shape
        self.recorded_logits_to_keep.append(logits_to_keep)
        self.recorded_forward_seq_lens.append(int(seq_len))

        if past_key_values is not None and self.fail_batched_cache and bsz > 1:
            raise RuntimeError("CUDA out of memory simulated on batched past_key_values")

        if past_key_values is None:
            self.recorded_prefill_mm_types.append(mm_token_type_ids is not None)
            delta_val = int(round(float(pixel_values[0, 0].item()) * 10.0)) if pixel_values is not None else 0
            self.rope_deltas = torch.full((bsz, 1), delta_val, dtype=torch.long)
            if position_ids is None:
                p0 = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, -1)
                position_ids = torch.stack([p0, p0 + 1, p0 + 2], dim=0)
            h_in = self.embed(input_ids)
            h_out = self.model.language_model(
                h_in,
                position_ids=position_ids,
                attention_mask=attention_mask,
                past_key_values=None,
                use_cache=use_cache,
                output_attentions=output_attentions,
            )
            kv = (
                MockDynamicCacheV5([(torch.zeros(bsz, 2, seq_len, 8), torch.zeros(bsz, 2, seq_len, 8))])
                if use_cache
                else None
            )
        else:
            self.recorded_cont_mm_types.append(mm_token_type_ids is not None)
            if position_ids is not None:
                self.recorded_cont_pos_shapes.append(tuple(position_ids.shape))
            cur_rd = float(self.rope_deltas[0, 0].item()) if self.rope_deltas is not None else None
            self.recorded_rope_deltas_at_cont.append(cur_rd)
            if position_ids is None:
                cpos = cache_position if cache_position is not None else torch.arange(seq_len, device=input_ids.device)
                p0 = cpos.view(1, -1).expand(bsz, -1)
                position_ids = torch.stack([p0, p0, p0], dim=0)
            h_in = self.embed(input_ids)
            h_out = self.model.language_model(
                h_in,
                position_ids=position_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=use_cache,
                output_attentions=output_attentions,
            )
            k_prev = past_key_values.layers[0].keys
            v_prev = past_key_values.layers[0].values
            kv = (
                MockDynamicCacheV5(
                    [
                        (
                            torch.cat([k_prev, torch.zeros(bsz, 2, seq_len, 8)], dim=2),
                            torch.cat([v_prev, torch.zeros(bsz, 2, seq_len, 8)], dim=2),
                        )
                    ]
                )
                if use_cache
                else None
            )

        out_hidden = h_out[:, -1:, :] if logits_to_keep == 1 else h_out
        logits = self.lm_head(out_hidden)
        if self.token_logit_fn is not None:
            logits = self.token_logit_fn(input_ids, logits, past_key_values is not None)
        return SimpleNamespace(logits=logits, past_key_values=kv)


@torch.no_grad()
def _dense_reference_rel_attention(
    q_calls_per_layer: Dict[int, Dict[str, Any]],
    gen_calls_per_layer: Dict[int, Dict[str, Any]],
    layers: Sequence[nn.Module],
    q_indices: Sequence[int],
    gen_q_indices: Sequence[int],
    vis_grid_indices: Sequence[int],
    grid_shape: Tuple[int, int],
    mrope_section: Optional[List[int]] = None,
    grid_layout: Optional[Tuple[int, int, int]] = None,
) -> Tuple[torch.Tensor, float, float]:
    """Independent dense PyTorch reference for post-RoPE Rel-Att + spatial entropy fusion."""
    h_g, w_g = grid_shape
    n_v = h_g * w_g
    vis_idx_t = torch.tensor(list(vis_grid_indices), dtype=torch.long)

    def _layer_attn_map(layer_idx: int, call_rec: Dict[str, Any], q_idx_list: Sequence[int]) -> Tuple[torch.Tensor, float]:
        attn_mod = layers[layer_idx].self_attn
        hs = call_rec["hidden_states"].float()
        cos, sin = call_rec["position_embeddings"]
        cos = cos.float()
        sin = sin.float()
        bsz, seq_len, _ = hs.shape
        assert bsz == 1
        h_q = attn_mod.num_heads
        h_kv = attn_mod.num_key_value_heads
        d = attn_mod.head_dim

        q_raw = attn_mod.q_proj(hs).view(1, seq_len, h_q, d).transpose(1, 2)
        k_raw = attn_mod.k_proj(hs).view(1, seq_len, h_kv, d).transpose(1, 2)
        q_idx_t = torch.tensor(list(q_idx_list), dtype=torch.long)
        q_sub = q_raw[:, :, q_idx_t, :]

        if cos.dim() == 4 and mrope_section is not None:
            q_rot = _ref_apply_mrope(q_sub, cos[:, :, q_idx_t, :], sin[:, :, q_idx_t, :], mrope_section)
            k_rot = _ref_apply_mrope(k_raw, cos, sin, mrope_section)
        else:
            q_rot = _ref_apply_1d_rope(q_sub, cos[:, q_idx_t, :], sin[:, q_idx_t, :])
            k_rot = _ref_apply_1d_rope(k_raw, cos, sin)

        if h_q // h_kv > 1:
            k_rot = k_rot.repeat_interleave(h_q // h_kv, dim=1)

        logits = torch.matmul(q_rot, k_rot.transpose(-2, -1)) * float(attn_mod.scaling)
        for i, t_abs in enumerate(q_idx_list):
            logits[:, :, i, int(t_abs) + 1 :] = float("-inf")
        probs = F.softmax(logits, dim=-1)  # Full-row causal softmax BEFORE visual slicing!
        vis_probs = probs[0, :, :, vis_idx_t].mean(dim=1)  # [H_q, N_v]
        alpha_mass = float(vis_probs.sum(dim=-1).mean().item())
        if grid_layout is not None:
            gy, gx, side = grid_layout
            vis_grid = vis_probs.reshape(h_q, gy, gx, side, side).permute(0, 1, 3, 2, 4).reshape(h_q, h_g, w_g)
        else:
            vis_grid = vis_probs.reshape(h_q, h_g, w_g)
        return vis_grid, alpha_mass

    rel_maps: List[torch.Tensor] = []
    weights: List[float] = []
    alpha_masses: List[float] = []
    log_nv = math.log(max(1, n_v))

    for l_idx in sorted(q_calls_per_layer.keys()):
        a_q, a_mass = _layer_attn_map(l_idx, q_calls_per_layer[l_idx], q_indices)
        a_g, _ = _layer_attn_map(l_idx, gen_calls_per_layer[l_idx], gen_q_indices)
        alpha_masses.append(a_mass)
        rel = a_q / (a_g + 1e-6)
        for h_i in range(rel.shape[0]):
            r_lh = rel[h_i]
            s_lh = float(r_lh.sum().item())
            if s_lh > 1e-12:
                p_lh = r_lh / s_lh
                ent = float(-(p_lh * torch.log(torch.clamp(p_lh, min=1e-12))).sum().item())
                w_lh = max(0.0, log_nv - ent)
            else:
                p_lh = torch.zeros_like(r_lh)
                w_lh = 0.0
            rel_maps.append(p_lh)
            weights.append(w_lh)

    w_sum = sum(weights)
    kept_ratio = sum(1 for w in weights if w > 0.0) / max(1, len(weights))
    if w_sum > 1e-12:
        fused = sum(w * p for w, p in zip(weights, rel_maps)) / w_sum
    else:
        non_zero = [p for p in rel_maps if float(p.sum().item()) > 0.0]
        if non_zero:
            fused = sum(non_zero) / len(non_zero)
        else:
            fused = torch.full((h_g, w_g), 1.0 / max(1, n_v), dtype=torch.float32)
    if h_g >= 2 and w_g >= 2:
        gauss_k = (
            torch.tensor(
                [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]],
                dtype=torch.float32,
            ).view(1, 1, 3, 3)
            / 16.0
        )
        fused = F.conv2d(fused.unsqueeze(0).unsqueeze(0), gauss_k, padding=1).squeeze(0).squeeze(0)
    s_min = float(fused.min().item())
    s_max = float(fused.max().item())
    s_hat = torch.clamp((fused - s_min) / (s_max - s_min + 1e-12), 0.0, 1.0)
    return s_hat, float(sum(alpha_masses) / len(alpha_masses)), kept_ratio


# ==============================================================================
# 1. CONFIG & <= 4 TUNABLE PARAMETER BUDGET (`config.py`)
# ==============================================================================


def test_config_budget_validation_serialization_and_all_7_model_arches():
    cfg_mod = _import_mod("config")
    RelFoveaConfig = cfg_mod.RelFoveaConfig

    assert tuple(cfg_mod.TUNABLE_PARAM_NAMES) == ("tau_sal", "p_ctx", "lambda_cf", "tau_len")
    assert len(cfg_mod.TUNABLE_PARAM_NAMES) == 4
    assert cfg_mod.VALID_FOCUS_MODES == frozenset({"fovea", "crop_joint", "fovea_crop"})
    assert cfg_mod.VALID_DTYPES == frozenset({"auto", "bf16", "fp16", "fp32"})
    assert cfg_mod.VALID_SPLITS == frozenset({"tune_60", "holdout_140", "dev_200", "full"})

    c = RelFoveaConfig()
    assert c.tau_sal == 0.25
    assert c.p_ctx == 0.60
    assert c.lambda_cf == 0.35
    assert c.tau_len == 0.15
    assert c.focus_mode == "crop_joint"
    assert c.max_new_tokens == 48
    assert c.enable_cf_proof is False

    with pytest.raises(Exception):
        c.tau_sal = 0.3  # type: ignore[misc]

    # Round-trip & unknown key rejection
    assert RelFoveaConfig.from_dict(c.to_dict()) == c
    with pytest.raises(ValueError):
        RelFoveaConfig.from_dict({"unknown_param": 1.0})

    # Valid boundary corners
    assert RelFoveaConfig(tau_sal=0.01, p_ctx=0.0, lambda_cf=0.0, tau_len=0.0).p_ctx == 0.0
    assert RelFoveaConfig(tau_sal=0.99, p_ctx=1.0, lambda_cf=5.0, tau_len=2.0).tau_len == 2.0

    # Invalid bounds raise ValueError
    invalid_cases = [
        {"tau_sal": 0.0},
        {"tau_sal": 1.0},
        {"tau_sal": -0.1},
        {"tau_sal": 1.1},
        {"tau_sal": float("nan")},
        {"tau_sal": float("inf")},
        {"p_ctx": -0.01},
        {"p_ctx": 1.01},
        {"p_ctx": float("nan")},
        {"lambda_cf": -0.01},
        {"lambda_cf": 5.01},
        {"lambda_cf": float("inf")},
        {"tau_len": -0.01},
        {"tau_len": 2.01},
        {"tau_len": float("nan")},
        {"focus_mode": "invalid_mode"},
        {"dtype": "int8"},
        {"split": "train"},
        {"max_new_tokens": 0},
        {"model_name": ""},
        {"output_dir": "   "},
    ]
    for kw in invalid_cases:
        with pytest.raises(ValueError):
            RelFoveaConfig(**kw)

    expected_arch = {
        "5CD-AI/Vintern-1B-v3_5": "vintern",
        "5CD-AI/Vintern-3B-beta": "vintern",
        "erax-ai/EraX-VL-2B-V1.5": "transformers_vlm",
        "Qwen/Qwen2.5-VL-3B-Instruct": "transformers_vlm",
        "Qwen/Qwen2.5-VL-7B-Instruct": "transformers_vlm",
        "erax-ai/EraX-VL-7B-V1.5": "transformers_vlm",
        "CohereLabs/aya-vision-8b": "transformers_vlm",
    }
    for repo_id, arch in expected_arch.items():
        assert cfg_mod.resolve_model_arch(repo_id) == arch

    assert cfg_mod.resolve_torch_dtype("bf16", "cpu") == torch.bfloat16
    assert cfg_mod.resolve_torch_dtype("fp16", "cpu") == torch.float16
    assert cfg_mod.resolve_torch_dtype("fp32", "cpu") == torch.float32
    assert cfg_mod.resolve_torch_dtype("auto", "cpu") == torch.float32
    with pytest.raises(ValueError):
        cfg_mod.resolve_torch_dtype("fp8", "cpu")


# ==============================================================================
# 2. LOCALIZATION UNIT, NUMERICAL-REFERENCE & ADVERSARIAL TESTS
# ==============================================================================


def test_localization_layer_unwrapping_and_middle_band_indices():
    loc_mod = _import_mod("localization")

    assert loc_mod.get_middle_band_indices(24) == [14, 16, 18, 20]
    assert loc_mod.get_middle_band_indices(28) == [16, 19, 21, 23]
    assert loc_mod.get_middle_band_indices(36) == [21, 24, 27, 30]
    with pytest.raises(ValueError):
        loc_mod.get_middle_band_indices(0)

    m_vintern = MockInternVLRelAttModel(num_layers=24)
    dc_v = loc_mod.resolve_decoder_components(m_vintern)
    assert dc_v.arch_family == "internvl"
    assert len(dc_v.layers) == 24
    assert dc_v.rotary_emb is m_vintern.language_model.model.rotary_emb
    assert dc_v.mrope_section is None
    assert dc_v.use_interleaved_rope is False

    m_qwen = MockQwen25VLRelAttModel(num_layers=12, mrope_section=[2, 1, 1])
    dc_q = loc_mod.resolve_decoder_components(m_qwen)
    assert dc_q.arch_family == "qwen2_5_vl"
    assert len(dc_q.layers) == 12
    assert dc_q.rotary_emb is m_qwen.model.language_model.rotary_emb
    assert dc_q.mrope_section == [2, 1, 1]

    # Cohere2 interleaved RoPE detection
    cohere_attn = SimpleNamespace(config=SimpleNamespace(_attn_implementation="sdpa"))
    m_cohere = SimpleNamespace(
        config=SimpleNamespace(model_type="cohere2"),
        model=SimpleNamespace(layers=[SimpleNamespace(self_attn=cohere_attn)] * 8, rotary_emb=None),
    )
    dc_c = loc_mod.resolve_decoder_components(m_cohere)
    assert dc_c.arch_family == "cohere2"
    assert dc_c.use_interleaved_rope is True

    # Missing layers fails loudly
    with pytest.raises(RuntimeError):
        loc_mod.resolve_decoder_components(SimpleNamespace(config=SimpleNamespace(model_type="unknown")))


def test_localization_1d_rope_gqa_parity_thumbnail_exclusion_and_agen_cache():
    loc_mod = _import_mod("localization")
    adapters_mod = _import_mod("adapters")

    tok = MockTokenizer(vocab_size=512)
    model = MockInternVLRelAttModel(
        vocab_size=512, num_layers=24, hidden_size=16, num_heads=8, num_kv_heads=2, head_dim=8, num_image_token=4
    )
    adapter = adapters_mod.VinternAdapter(
        model_name="5CD-AI/Vintern-1B-v3_5", model=model, tokenizer=tok, device="cpu", dtype=torch.float32
    )

    # 896x448 -> 2:1 aspect ratio -> gx=2, gy=1 (+ 1 trailing thumbnail tile = 3 tiles, 12 <IMG_CONTEXT> tokens).
    # Excluding trailing thumbnail leaves 8 grid tokens -> grid_shape == (2, 4).
    img = Image.new("RGB", (896, 448), color=(30, 30, 30))
    arr = np.asarray(img).copy()
    arr[:224, 448:, :] = [250, 20, 20]  # strong contrast in right half
    img = Image.fromarray(arr)

    q1 = "Biển báo ghi gì"
    res1 = adapter.extract_rel_attention(img, q1, loc_mod.GENERIC_PROMPT)

    # Verify _attn_implementation stayed "sdpa", no lingering hooks, grid_shape excludes thumbnail
    assert model.config._attn_implementation == "sdpa"
    assert model.language_model.config._attn_implementation == "sdpa"
    for layer in model.language_model.model.layers:
        assert len(layer.self_attn._forward_hooks) == 0
        assert layer.self_attn.config._attn_implementation == "sdpa"
    assert res1.grid_shape == (2, 4)
    assert res1.middle_layers == [14, 16, 18, 20]
    assert tuple(res1.saliency_map.shape) == (2, 4)

    # Verify numerical parity against independent dense post-RoPE Q_q @ K_all^T reference
    mid_layers = [14, 16, 18, 20]
    q_calls = {idx: model.language_model.model.layers[idx].self_attn.recorded_calls[0] for idx in mid_layers}
    gen_calls = {idx: model.language_model.model.layers[idx].self_attn.recorded_calls[1] for idx in mid_layers}
    # Check whether generic pass ran first or second via sequence lengths / token counts
    q_toks = tok.encode(q1)
    g_toks = tok.encode(loc_mod.GENERIC_PROMPT)
    # Match call ordering cleanly by recorded sequence length
    # In case generic pass ran first or second, assign by seq_len comparison
    len_c0 = q_calls[mid_layers[0]]["hidden_states"].shape[1]
    len_c1 = gen_calls[mid_layers[0]]["hidden_states"].shape[1]
    if len_c0 != len_c1:
        # Both prompts have known lengths: generic prompt has len(g_toks), question has len(q_toks)
        if (len_c0 - len_c1) == (len(g_toks) - len(q_toks)):
            q_calls, gen_calls = gen_calls, q_calls

    # Locate exact visual grid indices (first 8 <IMG_CONTEXT> positions) and query token indices
    # Reconstruct token positions deterministically from MockTokenizer lengths
    n_vis_grid = 8
    # Find <IMG_CONTEXT> positions via the Vintern prompt layout:
    # prefix before query ends right before q1 tokens, and query tokens precede "<|im_end|>\n<|im_start|>assistant\n"
    tail_len = len(tok.encode("<|im_end|>\n<|im_start|>assistant\n"))
    q_seq_len = q_calls[mid_layers[0]]["hidden_states"].shape[1]
    g_seq_len = gen_calls[mid_layers[0]]["hidden_states"].shape[1]
    q_indices = list(range(q_seq_len - tail_len - len(q_toks), q_seq_len - tail_len))
    g_indices = list(range(g_seq_len - tail_len - len(g_toks), g_seq_len - tail_len))

    # Visual tokens start right after "<|im_start|>system\n{sys}<|im_end|>\n<|im_start|>user\n<img>"
    sys_prefix = f"<|im_start|>system\n{model.system_message}<|im_end|>\n<|im_start|>user\n<img>"
    vis_start = len(tok.encode(sys_prefix))
    vis_grid_indices = list(range(vis_start, vis_start + n_vis_grid))

    ref_saliency, ref_alpha, ref_kept = _dense_reference_rel_attention(
        q_calls_per_layer=q_calls,
        gen_calls_per_layer=gen_calls,
        layers=model.language_model.model.layers,
        q_indices=q_indices,
        gen_q_indices=g_indices,
        vis_grid_indices=vis_grid_indices,
        grid_shape=(2, 4),
        mrope_section=None,
        grid_layout=(1, 2, 2),
    )
    assert torch.allclose(res1.saliency_map, ref_saliency, atol=1e-4), (
        f"Saliency mismatch:\ngot={res1.saliency_map}\nref={ref_saliency}"
    )
    assert abs(res1.alpha_vis_mean - ref_alpha) < 1e-4
    assert abs(res1.kept_head_ratio - ref_kept) < 1e-4

    # Verify A_gen caching: second question on same image executes only ONE forward pass (no generic rerun)
    calls_before = len(model.language_model.model.layers[mid_layers[0]].self_attn.recorded_calls)
    res2 = adapter.extract_rel_attention(img, "Số điện thoại bao nhiêu", loc_mod.GENERIC_PROMPT)
    calls_after = len(model.language_model.model.layers[mid_layers[0]].self_attn.recorded_calls)
    assert calls_after - calls_before == 1, f"Expected A_gen cache hit (1 forward pass), got {calls_after - calls_before}"
    assert res2.grid_shape == (2, 4)


def test_localization_3d_mrope_gqa_and_qwen_grid_thw():
    loc_mod = _import_mod("localization")
    adapters_mod = _import_mod("adapters")

    tok = MockTokenizer(vocab_size=512)
    # Qwen2.5-VL image_grid_thw = [1, 12, 16] with spatial_merge_size=2 -> (6, 8) grid (48 visual tokens)
    proc = MockQwen25VLProcessor(tok, grid_thw=(1, 12, 16))
    model = MockQwen25VLRelAttModel(
        vocab_size=512, num_layers=12, hidden_size=16, num_heads=4, num_kv_heads=2, head_dim=8, mrope_section=[2, 1, 1]
    )
    adapter = adapters_mod.HFVLMAdapter(
        model_name="Qwen/Qwen2.5-VL-3B-Instruct", model=model, processor=proc, device="cpu", dtype=torch.float32
    )

    img = Image.new("RGB", (400, 300), color=(40, 80, 120))
    q_text = "Tên cửa hàng"
    res = adapter.extract_rel_attention(img, q_text, loc_mod.GENERIC_PROMPT)

    assert res.grid_shape == (6, 8)
    assert res.middle_layers == [7, 8, 9, 10]
    assert tuple(res.saliency_map.shape) == (6, 8)
    assert model.config._attn_implementation == "sdpa"
    for layer in model.model.language_model.layers:
        assert len(layer.self_attn._forward_hooks) == 0

    # Independent dense 3D M-RoPE reference comparison
    mid_layers = [7, 8, 9, 10]
    c0 = {idx: model.model.language_model.layers[idx].self_attn.recorded_calls[0] for idx in mid_layers}
    c1 = {idx: model.model.language_model.layers[idx].self_attn.recorded_calls[1] for idx in mid_layers}
    q_toks = tok.encode(q_text)
    g_toks = tok.encode(loc_mod.GENERIC_PROMPT)
    len0 = c0[mid_layers[0]]["hidden_states"].shape[1]
    len1 = c1[mid_layers[0]]["hidden_states"].shape[1]
    if (len0 - len1) == (len(g_toks) - len(q_toks)):
        q_calls, gen_calls = c1, c0
    else:
        q_calls, gen_calls = c0, c1

    tail_len = len(tok.encode("<|im_end|>\n<|im_start|>assistant\n"))
    q_seq_len = q_calls[mid_layers[0]]["hidden_states"].shape[1]
    g_seq_len = gen_calls[mid_layers[0]]["hidden_states"].shape[1]
    q_indices = list(range(q_seq_len - tail_len - len(q_toks), q_seq_len - tail_len))
    g_indices = list(range(g_seq_len - tail_len - len(g_toks), g_seq_len - tail_len))
    vis_start = len(tok.encode("<|im_start|>user\n<|vision_start|>"))
    vis_grid_indices = list(range(vis_start, vis_start + 48))

    ref_saliency, ref_alpha, _ = _dense_reference_rel_attention(
        q_calls_per_layer=q_calls,
        gen_calls_per_layer=gen_calls,
        layers=model.model.language_model.layers,
        q_indices=q_indices,
        gen_q_indices=g_indices,
        vis_grid_indices=vis_grid_indices,
        grid_shape=(6, 8),
        mrope_section=[2, 1, 1],
    )
    assert torch.allclose(res.saliency_map, ref_saliency, atol=1e-4)
    assert abs(res.alpha_vis_mean - ref_alpha) < 1e-4


def test_localization_full_row_causal_softmax_before_visual_slicing():
    """
    Adversarial check (SPEC.md §4.2):
    Injecting a huge logit at a non-visual causal token t' <= t MUST reduce visual attention mass
    (`alpha_vis_mean`). Would remain ~1.0 if softmax were wrongly taken over visual tokens only!
    """
    loc_mod = _import_mod("localization")
    adapters_mod = _import_mod("adapters")

    tok = MockTokenizer(vocab_size=512)
    img = Image.new("RGB", (448, 448), color=(240, 240, 240))

    def _run_with_sink(sink_scale: float) -> float:
        torch.manual_seed(0)
        model = MockInternVLRelAttModel(
            vocab_size=512, num_layers=6, hidden_size=16, num_heads=4, num_kv_heads=2, head_dim=8, num_image_token=4
        )
        # Isolate Q on channel 0 (query tokens) and K on channel 1 (visual tokens vs causal sink token)
        with torch.no_grad():
            for layer in model.language_model.model.layers:
                layer.self_attn.q_proj.weight.zero_()
                layer.self_attn.k_proj.weight.zero_()
                layer.self_attn.o_proj.weight.zero_()
                layer.self_attn.q_proj.weight[3::8, 0] = 1.0
                layer.self_attn.k_proj.weight[3::8, 1] = 1.0
            model.embed_tokens.weight.zero_()
            # "user" appears in `<|im_start|>user\n` (strictly causal t' <= t, non-visual)
            sink_id = tok.encode("user")[0]
            model.embed_tokens.weight[sink_id, 1] = sink_scale
            for qt in set(tok.encode("\nChữ gì") + tok.encode("Chữ gì")):
                model.embed_tokens.weight[qt, 0] = 5.0

        adapter = adapters_mod.VinternAdapter(
            model_name="5CD-AI/Vintern-1B-v3_5", model=model, tokenizer=tok, device="cpu", dtype=torch.float32
        )
        res = adapter.extract_rel_attention(img, "Chữ gì", loc_mod.GENERIC_PROMPT)
        return res.alpha_vis_mean

    alpha_base = _run_with_sink(0.0)
    alpha_sink = _run_with_sink(20.0)
    assert alpha_base > 0.05
    assert alpha_sink < 0.25 * alpha_base, (
        f"Expected large non-visual causal token logit to reduce visual attention mass, "
        f"got base={alpha_base:.6f}, sink={alpha_sink:.6f}"
    )


def test_localization_extract_regions_tau_sal_disjoint_r2_and_p_ctx():
    loc_mod = _import_mod("localization")

    # 8x8 saliency grid with two strong disjoint peaks (top-left and bottom-right) and one overlapping minor bump
    s_hat = torch.zeros((8, 8), dtype=torch.float32)
    s_hat[1:3, 1:3] = 1.0  # Component 1: mass = 4.0
    s_hat[5:7, 5:7] = 0.8  # Component 2: mass = 3.2 >= 0.5*4.0, IoU = 0.0 < 0.2 -> selected as R_2
    s_hat[0, 5] = 0.6      # Component 3: disjoint from [1:3, 1:3] under 8-connectivity, mass = 0.6 < 2.0 -> NOT selected

    prop = loc_mod.extract_regions(s_hat, image_w=800, image_h=800, tau_sal=0.5, p_ctx=0.25)
    assert prop.r1 == [100, 100, 300, 300]
    assert prop.r1_tilde == [50, 50, 350, 350]
    assert prop.r2 == [500, 500, 700, 700]
    assert prop.r2_tilde == [450, 450, 750, 750]
    assert abs(prop.r1_mass - 4.0) < 1e-4
    assert abs(prop.r2_mass - 3.2) < 1e-4

    # When second component has mass < 0.5 * mass(R_1), r2 must be None
    s_low_r2 = s_hat.clone()
    s_low_r2[5:7, 5:7] = 0.0
    s_low_r2[6, 6] = 0.6  # mass = 0.6 < 2.0
    prop_no_r2 = loc_mod.extract_regions(s_low_r2, image_w=800, image_h=800, tau_sal=0.5, p_ctx=0.0)
    assert prop_no_r2.r1 == [100, 100, 300, 300]
    assert prop_no_r2.r1_tilde == prop_no_r2.r1
    assert prop_no_r2.r2 is None and prop_no_r2.r2_tilde is None

    # When all cells < tau_sal, fallback to single global argmax cell and clamp p_ctx at image boundaries
    s_sub = torch.full((4, 4), 0.1, dtype=torch.float32)
    s_sub[0, 0] = 0.4
    prop_fb = loc_mod.extract_regions(s_sub, image_w=400, image_h=400, tau_sal=0.9, p_ctx=0.5)
    assert prop_fb.r1 == [0, 0, 100, 100]
    assert prop_fb.r1_tilde == [0, 0, 150, 150]


# ==============================================================================
# 3. FOVEATION & SMOOTH COUNTERFACTUAL UNIT TESTS (`foveation.py`)
# ==============================================================================


def test_foveation_isotropic_warp_continuity_monotonicity_and_edge_cases():
    fov_mod = _import_mod("foveation")

    cases = [
        (1000, 800, [200, 200, 320, 320]),  # centered box
        (1000, 800, [0, 150, 160, 290]),    # 1-edge touching left boundary
        (1000, 800, [100, 200, 500, 250]),  # extreme 8:1 strip
        (800, 600, [650, 480, 800, 600]),   # corner touching right/bottom
    ]
    for w, h, box in cases:
        knots = fov_mod.compute_isotropic_warp_knots(w, h, box, beta_max=0.65)
        # Support either tuple or dict/dataclass return from compute_isotropic_warp_knots
        if isinstance(knots, dict):
            x_out, x_in, y_out, y_in = knots["x_knots_out"], knots["x_knots_in"], knots["y_knots_out"], knots["y_knots_in"]
            s_x = float(knots.get("scale_x", knots.get("s_x")))
            s_y = float(knots.get("scale_y", knots.get("s_y")))
        elif hasattr(knots, "x_knots_out"):
            x_out, x_in, y_out, y_in = knots.x_knots_out, knots.x_knots_in, knots.y_knots_out, knots.y_knots_in
            s_x = float(getattr(knots, "scale_x", getattr(knots, "s_x", None)))
            s_y = float(getattr(knots, "scale_y", getattr(knots, "s_y", None)))
        else:
            x_out, x_in, y_out, y_in, s_x, s_y = knots[:6]

        # Strict monotonicity & C^0 boundary continuity
        assert np.all(np.diff(x_out) > 0), f"Non-increasing x_out: {x_out}"
        assert np.all(np.diff(x_in) > 0), f"Non-increasing x_in: {x_in}"
        assert np.all(np.diff(y_out) > 0), f"Non-increasing y_out: {y_out}"
        assert np.all(np.diff(y_in) > 0), f"Non-increasing y_in: {y_in}"
        assert abs(x_out[0]) < 1e-6 and abs(x_out[-1] - w) < 1e-6
        assert abs(y_out[0]) < 1e-6 and abs(y_out[-1] - h) < 1e-6
        assert abs(s_x - s_y) < 1e-4, f"Non-isotropic scaling for {box}: s_x={s_x}, s_y={s_y}"

        # Verify piecewise-linear C^0 continuity on rendered grid
        img = Image.new("RGB", (w, h), color=(120, 140, 160))
        arr = np.asarray(img).copy()
        x1, y1, x2, y2 = box
        arr[y1:y2, x1:x2] = [240, 40, 40]
        img = Image.fromarray(arr)
        warped = fov_mod.warp_fovea_isotropic(img, box)
        assert warped.size == (w, h)
        assert warped.mode == "RGB"
        w_arr = np.asarray(warped)
        assert np.isfinite(w_arr).all()
        # Focus box magnified area must be larger than original box area when s > 1.05
        if s_x > 1.05:
            red_px_orig = int(((arr[:, :, 0] > 200) & (arr[:, :, 1] < 80)).sum())
            red_px_warp = int(((w_arr[:, :, 0] > 200) & (w_arr[:, :, 1] < 80)).sum())
            assert red_px_warp > red_px_orig

    # Full-image / >= beta_max box returns exact identity copy
    full_img = Image.fromarray(np.random.default_rng(1).integers(0, 256, (300, 400, 3), dtype=np.uint8))
    full_warp = fov_mod.warp_fovea_isotropic(full_img, [0, 0, 400, 300])
    assert full_warp.size == (400, 300)
    assert np.array_equal(np.asarray(full_warp), np.asarray(full_img))


def test_foveation_crop_smooth_counterfactual_and_blind_mean():
    fov_mod = _import_mod("foveation")

    w, h = 320, 240
    rng = np.random.default_rng(123)
    arr = rng.integers(30, 220, size=(h, w, 3), dtype=np.uint8)
    # High-frequency checkerboard inside core box R_1 = [100, 80, 180, 140]
    r1 = [100, 80, 180, 140]
    r1_tilde = [80, 65, 200, 155]
    yy, xx = np.indices((h, w))
    checker = (((xx // 2) + (yy // 2)) % 2) * 255
    mask_r1 = (xx >= r1[0]) & (xx < r1[2]) & (yy >= r1[1]) & (yy < r1[3])
    arr[mask_r1] = np.stack([checker[mask_r1]] * 3, axis=-1).astype(np.uint8)
    img = Image.fromarray(arr)

    # 1. Native crop parity
    crop = fov_mod.crop_native_padded(img, r1_tilde)
    assert np.array_equal(np.asarray(crop), np.asarray(img.crop(tuple(r1_tilde))))

    # 2. Smooth counterfactual: exact (W, H), 100% bit-identical outside R_1_tilde, attenuated inside R_1
    cf = fov_mod.make_smooth_counterfactual(img, r1_tilde, core_box=r1)
    assert cf.size == (w, h)
    assert cf.mode == "RGB"
    cf_arr = np.asarray(cf)
    assert np.isfinite(cf_arr).all()

    outside_mask = np.ones((h, w), dtype=bool)
    outside_mask[r1_tilde[1] : r1_tilde[3], r1_tilde[0] : r1_tilde[2]] = False
    assert np.array_equal(cf_arr[outside_mask], arr[outside_mask]), "Pixels outside R_1_tilde must be 100% bit-identical!"

    # High-frequency contrast inside R_1 must be strongly attenuated
    std_orig = float(arr[r1[1] : r1[3], r1[0] : r1[2]].astype(np.float32).std())
    std_cf = float(cf_arr[r1[1] : r1[3], r1[0] : r1[2]].astype(np.float32).std())
    assert std_cf < 0.35 * std_orig, f"Expected strong Gaussian attenuation inside R_1, got {std_cf} vs {std_orig}"

    # 3. Blind mean RGB
    blind = fov_mod.build_blind_mean_rgb(img)
    assert blind.size == (w, h)
    assert blind.mode == "RGB"
    b_arr = np.asarray(blind)
    exp_rgb = np.round(arr.reshape(-1, 3).mean(axis=0)).astype(np.uint8)
    assert np.all(b_arr == exp_rgb)


# ==============================================================================
# 4. ADAPTERS & TRANSFORMERS==5.24.1 COMPATIBILITY TESTS (`adapters.py`)
# ==============================================================================


def test_adapters_dynamic_cache_v5_layers_replication_crop_and_key_access():
    adapters_mod = _import_mod("adapters")

    k0 = torch.randn(1, 2, 10, 8)
    v0 = torch.randn(1, 2, 10, 8)
    cache = MockDynamicCacheV5([(k0, v0)])
    assert not hasattr(cache, "key_cache")
    assert not hasattr(cache, "value_cache")

    keys_read = adapters_mod.get_kv_layer_keys(cache, 0)
    assert torch.equal(keys_read, k0)

    rep = adapters_mod._replicate_past_kv(cache, 3)
    assert rep.layers[0].keys.shape == (3, 2, 10, 8)
    assert cache.layers[0].keys.shape == (1, 2, 10, 8)

    adapters_mod._crop_past_kv(rep, 6)
    assert rep.layers[0].keys.shape == (3, 2, 6, 8)


def test_hf_vlm_adapter_dual_pixel_cap_mrope_scoring_and_oom_fallback():
    adapters_mod = _import_mod("adapters")
    HFVLMAdapter = adapters_mod.HFVLMAdapter

    tok = MockTokenizer(vocab_size=512)
    id_nha = tok.encode("Nhà")[0]
    id_thuoc = tok.encode(" thuốc")[0]
    id_eos = tok.eos_token_id

    # Controlled logits for L_max >= 2 off-by-one + EOS verification:
    # prefill -> strongly favors "Nhà"
    # continuation input containing id_nha -> next position strongly favors " thuốc" and penalizes EOS
    # continuation input at id_thuoc -> favors EOS
    def _logit_fn(input_ids, logits, is_cont):
        out = torch.full_like(logits, -6.0)
        bsz, out_len, _ = logits.shape
        if not is_cont:
            out[:, :, id_nha] = 4.0
            out[:, :, id_eos] = -2.0
        else:
            for b in range(bsz):
                for t in range(out_len):
                    tok_in = int(input_ids[b, t].item())
                    if tok_in == id_nha:
                        out[b, t, id_thuoc] = 6.0
                        out[b, t, id_eos] = -5.0
                    elif tok_in == id_thuoc:
                        out[b, t, id_eos] = 6.0
                    else:
                        out[b, t, id_eos] = 1.0
        return out

    proc = MockQwen25VLProcessor(tok, grid_thw=(1, 4, 6))
    model = MockQwen25VLRelAttModel(vocab_size=512, num_layers=12, fail_batched_cache=False, token_logit_fn=_logit_fn)
    adapter = HFVLMAdapter(
        model_name="Qwen/Qwen2.5-VL-3B-Instruct",
        model=model,
        processor=proc,
        device="cpu",
        dtype=torch.float32,
    )

    # 1. Dual Qwen2VLImageProcessor pixel cap
    assert proc.image_processor.max_pixels <= 1024 * 28 * 28
    assert proc.image_processor.size["longest_edge"] <= 1024 * 28 * 28

    # 2. Capability telemetry
    rep = adapter.capability_report()
    json.dumps(rep)  # must be JSON serializable
    for k in (
        "model_name",
        "arch",
        "attn_implementation",
        "num_layers",
        "middle_band_layers",
        "supports_mrope",
        "supports_logits_to_keep",
        "supports_multiview",
        "dynamic_cache_mode",
        "img_proc_max_pixels",
        "img_proc_longest_edge",
    ):
        assert k in rep, f"Missing capability_report key {k}"
    assert rep["attn_implementation"] == "sdpa"
    assert rep["supports_mrope"] is True
    assert rep["img_proc_max_pixels"] <= 1024 * 28 * 28
    assert rep["img_proc_longest_edge"] <= 1024 * 28 * 28

    # 3. L_max >= 2 scoring + mm_token_type_ids + 3D M-RoPE position_ids + logits_to_keep=1 on prefill
    img = Image.new("RGB", (400, 300), color=(40, 90, 140))
    img.putpixel((10, 10), (240, 220, 200))
    scores = adapter.score_candidates_single_view(img, "Cửa hàng tên gì", ["Nhà", "Nhà thuốc"])
    assert len(scores) == 2
    assert scores[1] > scores[0], f"Full span must outscore truncated span with EOS: {scores}"
    assert model.recorded_prefill_mm_types and all(model.recorded_prefill_mm_types)
    assert model.recorded_cont_mm_types and all(not x for x in model.recorded_cont_mm_types)
    assert any(len(s) == 3 and s[0] == 3 for s in model.recorded_cont_pos_shapes), (
        f"Expected 3D M-RoPE position_ids [3, B, cont_len] on continuation, got {model.recorded_cont_pos_shapes}"
    )
    assert model.recorded_logits_to_keep[0] == 1

    # 4. L_max == 1 zero-continuation early return
    fwds_before = len(model.recorded_forward_seq_lens)
    s_empty = adapter.score_candidates_single_view(img, "Cửa hàng tên gì", [""])
    fwds_after = len(model.recorded_forward_seq_lens)
    assert len(s_empty) == 1 and math.isfinite(s_empty[0])
    assert fwds_after == fwds_before, "L_max == 1 on cached prefix must perform zero continuation forwards!"

    # 5. Sequential batch_size=1 OOM fallback
    model_oom = MockQwen25VLRelAttModel(vocab_size=512, num_layers=12, fail_batched_cache=True, token_logit_fn=_logit_fn)
    adapter_oom = HFVLMAdapter(
        model_name="Qwen/Qwen2.5-VL-3B-Instruct",
        model=model_oom,
        processor=MockQwen25VLProcessor(tok, grid_thw=(1, 4, 6)),
        device="cpu",
        dtype=torch.float32,
    )
    scores_oom = adapter_oom.score_candidates_single_view(img, "Cửa hàng tên gì", ["Nhà", "Nhà thuốc"])
    assert len(scores_oom) == 2 and all(math.isfinite(x) for x in scores_oom)
    assert scores_oom[1] > scores_oom[0]


def test_adapters_fail_loud_capability_telemetry_and_mock_adapter():
    adapters_mod = _import_mod("adapters")

    # Eager mode must fail loudly
    tok = MockTokenizer(vocab_size=512)
    model_eager = MockQwen25VLRelAttModel(vocab_size=512, num_layers=8)
    model_eager.config._attn_implementation = "eager"
    model_eager.config.text_config._attn_implementation = "eager"
    with pytest.raises(RuntimeError):
        adapters_mod.HFVLMAdapter(
            model_name="Qwen/Qwen2.5-VL-3B-Instruct",
            model=model_eager,
            processor=MockQwen25VLProcessor(tok),
            device="cpu",
            dtype=torch.float32,
        )

    # Missing decoder layers must fail loudly
    model_broken = SimpleNamespace(
        config=SimpleNamespace(model_type="qwen2_5_vl", _attn_implementation="sdpa"),
    )
    with pytest.raises(RuntimeError):
        adapters_mod.HFVLMAdapter(
            model_name="Qwen/Qwen2.5-VL-3B-Instruct",
            model=model_broken,
            processor=MockQwen25VLProcessor(tok),
            device="cpu",
            dtype=torch.float32,
        )

    # MockRelFoveaAdapter protocol & deterministic outputs
    mock_ad = adapters_mod.MockRelFoveaAdapter()
    assert isinstance(mock_ad, adapters_mod.RelFoveaAdapter)
    img = Image.new("RGB", (320, 240), color=(100, 100, 100))
    att = mock_ad.extract_rel_attention(img, "Chữ gì", "Write a general description of the image.")
    assert 0.0 <= float(att.saliency_map.min()) <= float(att.saliency_map.max()) <= 1.0 + 1e-5
    rep = mock_ad.capability_report()
    json.dumps(rep)


# ==============================================================================
# 5. PIPELINE & END-TO-END `--mock` CLI TESTS
# ==============================================================================


def test_pipeline_prompts_dedup_i_empty_miss_gate_and_all_3_focus_modes():
    cfg_mod = _import_mod("config")
    loc_mod = _import_mod("localization")
    pipe_mod = _import_mod("pipeline")
    RelFoveaConfig = cfg_mod.RelFoveaConfig
    RelFoveaPipeline = pipe_mod.RelFoveaPipeline

    p_c, p_v = pipe_mod.build_prompts("Nhà thuốc tên gì?")
    assert p_c.rstrip().endswith(":")
    assert p_v.rstrip().endswith(":")
    assert "Trả lời ngắn gọn" in p_c
    assert "Nhà thuốc tên gì?" in p_c and "Nhà thuốc tên gì?" in p_v

    img_arr = np.full((400, 400, 3), 120, dtype=np.uint8)
    img_arr[40:120, 40:120] = [220, 60, 60]
    img_arr[250:360, 250:360] = [30, 200, 220]
    img = Image.fromarray(img_arr)
    s_map = torch.zeros((4, 4), dtype=torch.float32)
    s_map[1, 1] = 1.0
    att_res = loc_mod.AttentionResult(
        saliency_map=s_map, image_size=(400, 400), grid_shape=(4, 4),
        middle_layers=[4, 6, 8], alpha_vis_mean=0.25, kept_head_ratio=0.8,
    )

    # 1. Punctuation-only candidate guard
    class _PunctAdapter:
        model_name = "mock"
        device = "cpu"
        dtype = torch.float32
        scored = 0

        def capability_report(self):
            return {"model_name": "mock", "arch": "mock", "attn_implementation": "sdpa"}

        def supports_multiview(self):
            return True

        def extract_rel_attention(self, image, question, generic_prompt):
            return att_res

        def generate_view(self, image, prompt, max_new_tokens=48):
            return "... ??? ---"

        def score_candidates_single_view(self, view, prompt, candidates):
            self.scored += 1
            return [0.0 for _ in candidates]

        def score_candidates_views(self, views, prompt, candidates):
            self.scored += 1
            return [[0.0 for _ in candidates] for _ in views]

        def count_candidate_tokens(self, candidates):
            return [2 for _ in candidates]

        def clear_cache(self):
            pass

    a_punct = _PunctAdapter()
    r_punct = RelFoveaPipeline(adapter=a_punct, config=RelFoveaConfig()).run(img, "Gì?")
    assert r_punct.pred_text == ""
    assert r_punct.candidates == []
    assert r_punct.gate_active is False
    assert a_punct.scored == 0

    # 2. Exact string dedup preserving diacritics + I_empty grounding filter + self-diagnosing miss gate
    class _GatingAdapter:
        model_name = "mock"
        device = "cpu"
        dtype = torch.float32

        def __init__(self, gate_mode: str, all_ungrounded: bool = False) -> None:
            self.gate_mode = gate_mode  # "miss" (Delta_cf <= 0) or "hit" (Delta_cf > 0)
            self.all_ungrounded = all_ungrounded
            self.gen_call = 0

        def capability_report(self):
            return {"model_name": "mock", "arch": "mock", "attn_implementation": "sdpa"}

        def supports_multiview(self):
            return True

        def extract_rel_attention(self, image, question, generic_prompt):
            return att_res

        def generate_view(self, image, prompt, max_new_tokens=48):
            self.gen_call += 1
            if self.gen_call <= 2:
                # V_0 generates h_0 = "Phủ Quốc" (concise & verb)
                return "Phủ Quốc"
            if self.gen_call in (3, 4):
                # Focus view generates diacritic variant "Phú Quốc" and hallucinated "Hallucination"
                return "Phú Quốc" if self.gen_call == 3 else "Hallucination"
            return "Phú Quốc"

        def score_candidates_single_view(self, view, prompt, candidates):
            # Distinguishes I_empty (uniform mean-RGB) vs V_{0 \ R_1} (blurred inside R_1)
            arr = np.asarray(view)
            is_empty = bool(arr.std(axis=(0, 1)).max() < 1e-3)
            out = []
            for c in candidates:
                if self.all_ungrounded:
                    out.append(0.0 if is_empty else -3.0)
                elif is_empty:
                    # "Hallucination" has higher score on I_empty than on real views -> filtered out!
                    out.append(-0.5 if c == "Hallucination" else -8.0)
                else:
                    # V_{0 \ R_1} counterfactual scores:
                    if self.gate_mode == "miss":
                        # h_0 ("Phủ Quốc") does NOT drop on counterfactual -> Delta_cf(h_0) <= 0 -> gate=0
                        out.append(-0.8 if c == "Phủ Quốc" else -0.8)
                    else:
                        # h_0 drops strongly on counterfactual -> Delta_cf(h_0) > 0 -> gate=1
                        out.append(-6.0 if c in ("Phú Quốc", "Phủ Quốc") else -2.0)
            return out

        def score_candidates_views(self, views, prompt, candidates):
            out = []
            for v_idx, _ in enumerate(views):
                row = []
                for c in candidates:
                    if c == "Hallucination":
                        row.append(-1.0)  # filtered by I_empty (-1.0 - (-0.5) = -0.5 <= 0)
                    elif self.gate_mode == "miss":
                        # Under miss (gate=0), V_0 (v_idx==0) protects h_0 ("Phủ Quốc") with score -0.9 vs "Phú Quốc" -1.5,
                        # while focus views (v_idx >= 1) have -1.2 vs -1.1
                        if v_idx == 0:
                            row.append(-0.9 if c == "Phủ Quốc" else -1.5)
                        else:
                            row.append(-1.2 if c == "Phủ Quốc" else -1.1)
                    else:
                        # Under hit (gate=1), blurry V_0 favors h_0 ("Phủ Quốc"), while focused views (v_idx >= 1)
                        # resolve the diacritic and strongly favor "Phú Quốc" with gated view-prior + tanh CF lift
                        if v_idx == 0:
                            row.append(-2.2 if c == "Phủ Quốc" else -2.5)
                        else:
                            row.append(-1.8 if c == "Phú Quốc" else -2.5)
                out.append(row)
            return out

        def count_candidate_tokens(self, candidates):
            return [2 for _ in candidates]

        def clear_cache(self):
            pass

    # Gate = 0 (miss): V_0 protects h_0 ("Phủ Quốc"), diacritic variants preserved (opt-in enable_cf_proof=True)
    res_miss = RelFoveaPipeline(
        adapter=_GatingAdapter("miss"),
        config=RelFoveaConfig(lambda_cf=2.0, tau_len=0.0, enable_cf_proof=True),
    ).run(img, "Đảo nào?")
    assert res_miss.gate_active is False
    assert res_miss.delta_cf_h0 <= 0.0
    assert "Phủ Quốc" in res_miss.candidates and "Phú Quốc" in res_miss.candidates
    assert "Hallucination" not in res_miss.candidates
    assert res_miss.pred_text == "Phủ Quốc"
    assert res_miss.candidate_scores and all(s > 0.0 for s in res_miss.candidate_scores)
    vsg_miss = res_miss.diagnostics.get("view_scores_grounded", [])
    assert len(vsg_miss) == len(res_miss.diagnostics.get("view_names", []))
    assert all(len(row) == len(res_miss.candidates) for row in vsg_miss)

    # Gate = 1 (hit): counterfactual lift + gated view-prior boosts grounded "Phú Quốc" (opt-in enable_cf_proof=True)
    res_hit = RelFoveaPipeline(
        adapter=_GatingAdapter("hit"),
        config=RelFoveaConfig(lambda_cf=2.0, tau_len=0.0, enable_cf_proof=True),
    ).run(img, "Đảo nào?")
    assert res_hit.gate_active is True
    assert res_hit.delta_cf_h0 > 0.0
    assert res_hit.pred_text == "Phú Quốc"
    assert res_hit.candidate_scores and all(s > 0.0 for s in res_hit.candidate_scores)
    vsg_hit = res_hit.diagnostics.get("view_scores_grounded", [])
    assert len(vsg_hit) == len(res_hit.diagnostics.get("view_names", []))
    assert all(len(row) == len(res_hit.candidates) for row in vsg_hit)

    # I_empty fallback: when all candidates fail > 0, keep H without crashing
    res_fb = RelFoveaPipeline(
        adapter=_GatingAdapter("miss", all_ungrounded=True),
        config=RelFoveaConfig(),
    ).run(img, "Đảo nào?")
    assert len(res_fb.candidates) >= 2 and res_fb.pred_text != ""
    vsg_fb = res_fb.diagnostics.get("view_scores_grounded", [])
    assert len(vsg_fb) == len(res_fb.diagnostics.get("view_names", []))
    assert all(len(row) == len(res_fb.candidates) for row in vsg_fb)

    # 2b. dedup_norm deduplication before Softmax/MBR (keep max e_j per normalize_answer)
    class _NormDedupAdapter(_GatingAdapter):
        def generate_view(self, image, prompt, max_new_tokens=48):
            self.gen_call += 1
            return "phú quốc!" if self.gen_call <= 2 else "Phú Quốc"

        def score_candidates_single_view(self, view, prompt, candidates):
            arr = np.asarray(view)
            is_empty = bool(arr.std(axis=(0, 1)).max() < 1e-3)
            return [-8.0 if is_empty else -5.0 for _ in candidates]

        def score_candidates_views(self, views, prompt, candidates):
            return [[-1.0 if c == "Phú Quốc" else -2.5 for c in candidates] for _ in views]

    res_dd = RelFoveaPipeline(
        adapter=_NormDedupAdapter("hit"),
        config=RelFoveaConfig(lambda_cf=0.35, tau_len=0.15, enable_cf_proof=True),
    ).run(img, "Đảo nào?")
    assert res_dd.candidates == ["Phú Quốc"]
    assert res_dd.pred_text == "Phú Quốc"
    vsg_dd = res_dd.diagnostics.get("view_scores_grounded", [])
    assert len(vsg_dd) == len(res_dd.diagnostics.get("view_names", []))
    assert all(len(row) == 1 for row in vsg_dd)

    # 3. All 3 focus_mode variants + secondary region R_2
    s_two = torch.zeros((4, 4), dtype=torch.float32)
    s_two[0, 0] = 1.0
    s_two[3, 3] = 0.85
    att_two = loc_mod.AttentionResult(
        saliency_map=s_two, image_size=(400, 400), grid_shape=(4, 4),
        middle_layers=[4, 6, 8], alpha_vis_mean=0.25, kept_head_ratio=0.8,
    )

    class _ModeSpyAdapter:
        model_name = "mock"
        device = "cpu"
        dtype = torch.float32

        def __init__(self) -> None:
            self.last_view_shapes: List[Any] = []

        def capability_report(self):
            return {"model_name": "mock", "arch": "mock", "attn_implementation": "sdpa"}

        def supports_multiview(self):
            return True

        def extract_rel_attention(self, image, question, generic_prompt):
            return att_two

        def generate_view(self, image, prompt, max_new_tokens=48):
            return "Đáp án"

        def score_candidates_single_view(self, view, prompt, candidates):
            return [-1.0 for _ in candidates]

        def score_candidates_views(self, views, prompt, candidates):
            self.last_view_shapes = [
                "multiview" if isinstance(v, (list, tuple)) else v.size for v in views
            ]
            return [[-0.5 if i == len(views) - 1 else -2.0 for _ in candidates] for i in range(len(views))]

        def count_candidate_tokens(self, candidates):
            return [2 for _ in candidates]

        def clear_cache(self):
            pass

    for fmode, expected_len in (("fovea", 3), ("crop_joint", 4), ("fovea_crop", 4)):
        spy = _ModeSpyAdapter()
        res_m = RelFoveaPipeline(adapter=spy, config=RelFoveaConfig(focus_mode=fmode)).run(img, "Hỏi?")
        assert len(spy.last_view_shapes) == expected_len, (
            f"focus_mode={fmode} expected {expected_len} views (with R_2), got {spy.last_view_shapes}"
        )
        assert res_m.secondary_bbox is not None
        assert res_m.candidate_scores and all(s > 0.0 for s in res_m.candidate_scores)
        view_names = res_m.diagnostics.get("view_names", [])
        if fmode == "crop_joint":
            assert "V_0+V_crop" in view_names and "V_0+V_crop_2" in view_names
            assert sum(1 for s in spy.last_view_shapes if s == "multiview") == 2
        elif fmode == "fovea_crop":
            assert view_names == ["V_0", "V_0+V_fov", "V_0+V_crop", "V_0+V_crop_2"]
            assert sum(1 for s in spy.last_view_shapes if s == "multiview") == 3
        vsg_m = res_m.diagnostics.get("view_scores_grounded", [])
        assert len(vsg_m) == len(view_names)
        assert all(len(row) == len(res_m.candidates) for row in vsg_m)


def test_pipeline_v14_default_skips_counterfactual_and_logs_view_scores():
    cfg_mod = _import_mod("config")
    loc_mod = _import_mod("localization")
    pipe_mod = _import_mod("pipeline")
    cfg = cfg_mod.RelFoveaConfig()
    assert cfg.enable_cf_proof is False

    img_arr = np.full((400, 400, 3), 120, dtype=np.uint8)
    img_arr[40:160, 40:160] = [220, 60, 60]
    img = Image.fromarray(img_arr)
    s_map = torch.zeros((4, 4), dtype=torch.float32)
    s_map[1, 1] = 1.0
    att_res = loc_mod.AttentionResult(
        saliency_map=s_map, image_size=(400, 400), grid_shape=(4, 4),
        middle_layers=[4, 6, 8], alpha_vis_mean=0.25, kept_head_ratio=0.8,
    )

    class _V14SpyAdapter:
        model_name = "mock"
        device = "cpu"
        dtype = torch.float32

        def __init__(self) -> None:
            self.single_view_calls: List[bool] = []
            self.gen_call = 0

        def capability_report(self):
            return {"model_name": "mock", "arch": "mock", "attn_implementation": "sdpa"}

        def supports_multiview(self):
            return True

        def extract_rel_attention(self, image, question, generic_prompt):
            return att_res

        def generate_view(self, image, prompt, max_new_tokens=48):
            self.gen_call += 1
            return "Phủ Quốc" if self.gen_call <= 2 else "Phú Quốc"

        def score_candidates_single_view(self, view, prompt, candidates):
            arr = np.asarray(view)
            is_empty = bool(arr.std(axis=(0, 1)).max() < 1e-3)
            self.single_view_calls.append(is_empty)
            if not is_empty:
                raise AssertionError("v14 default must NOT score any counterfactual blurred ROI image!")
            return [-8.0 for _ in candidates]

        def score_candidates_views(self, views, prompt, candidates):
            return [[-2.0 if v_idx == 0 else (-1.2 if c == "Phú Quốc" else -2.2) for c in candidates] for v_idx, _ in enumerate(views)]

        def count_candidate_tokens(self, candidates):
            return [2 for _ in candidates]

        def clear_cache(self):
            pass

    spy = _V14SpyAdapter()
    res = pipe_mod.RelFoveaPipeline(adapter=spy, config=cfg).run(img, "Đảo nào?")
    assert spy.single_view_calls == [True], f"Expected only i_empty single-view call, got {spy.single_view_calls}"
    assert res.gate_active is False
    assert res.delta_cf_h0 == 0.0
    assert res.pred_text == "Phú Quốc"
    vsg = res.diagnostics.get("view_scores_grounded", [])
    assert len(vsg) == len(res.diagnostics.get("view_names", []))
    assert all(len(row) == len(res.candidates) for row in vsg)


@pytest.mark.parametrize(
    "extra_args,expected_min",
    [
        (["--tune60", "--limit", "5"], 5),
        (["--holdout140", "--limit", "5"], 5),
        (["--full"], 1222),
        (["--multi-proc", "2", "--tune60", "--limit", "6"], 6),
        (["--multi-proc", "2", "--tune60", "--limit", "4", "--enable-cf-proof"], 4),
    ],
)
def test_run_benchmark_mock_cli_splits_sharding_and_unseen_340(tmp_path, extra_args, expected_min):
    tag = "_".join(a.strip("-") for a in extra_args)
    out_dir = str(tmp_path / f"run_{tag}")
    env = dict(os.environ)
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    cmd = [
        sys.executable,
        "-m",
        "experiments.rel_fovea.run_benchmark",
        "--mock",
        *extra_args,
        "--output-dir",
        out_dir,
    ]
    res = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"CLI failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    for fname in ("predictions.jsonl", "summary_metrics.json", "config_used.json", "sha256sum.txt"):
        assert os.path.isfile(os.path.join(out_dir, fname)), f"Missing {fname} in {out_dir}"

    with open(os.path.join(out_dir, "summary_metrics.json"), "r", encoding="utf-8") as f:
        summary = json.load(f)
    with open(os.path.join(out_dir, "config_used.json"), "r", encoding="utf-8") as f:
        cfg_used = json.load(f)

    assert summary["total_evaluated_samples"] == expected_min
    assert "composite_pct" in summary or "composite_pct" in summary.get("stage2", {})
    assert "gate_active_rate_pct" in summary
    assert "secondary_region_rate_pct" in summary
    assert "capability_telemetry" in summary
    assert "capability_telemetry" in cfg_used
    assert len(cfg_used.get("tunable_params", {})) == 4
    assert set(cfg_used["tunable_params"].keys()) == {"tau_sal", "p_ctx", "lambda_cf", "tau_len"}
    assert cfg_used["config"]["enable_cf_proof"] is ("--enable-cf-proof" in extra_args)

    if "--full" in extra_args:
        assert "unseen_340_images" in summary, "Full run summary must report unseen_340_images"
        unseen = summary["unseen_340_images"]
        assert unseen.get("total_evaluated_samples", 0) > 1000


# ==============================================================================
# 6. AST STATIC & PROTECTED-PATH IMMUTABILITY CHECKS
# ==============================================================================


def test_ast_anti_cheating_zero_eager_zero_gt_leakage_and_protected_paths_intact():
    assert _sha256_file(METRICS_PATH) == EXPECTED_METRICS_SHA256
    assert _sha256_file(DATASET_PATH) == EXPECTED_DATASET_SHA256

    git_res = subprocess.run(
        [
            "git",
            "-C",
            ROOT,
            "diff",
            "--name-only",
            "--",
            "src/nevfe",
            "experiments/bpe_denoised_foveation",
            "experiments/deep_foveation_r2r",
            "experiments/pcv_mbr",
            "scripts/benchmark/metrics.py",
            "results/swintextspotter_auto_annot/answer_bboxes_400_verified.json",
            "PROJECT.md",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert git_res.stdout.strip() == "", f"Protected paths modified: {git_res.stdout}"

    gt_tokens = {
        "gt_answers",
        "verified_all_answers",
        "added_gt_answers",
        "answer_region_bbox",
        "sub_bboxes",
        "gt_answer_union_bbox",
        "gt_context_line_bbox",
    }
    stopword_names = {"stopwords", "stop_words", "stopword_set", "vi_stopwords"}
    module_files = ("__init__.py", "config.py", "foveation.py", "localization.py", "adapters.py", "pipeline.py", "run_benchmark.py")

    for fname in module_files:
        fpath = os.path.join(EXP_DIR, fname)
        assert os.path.isfile(fpath), f"Missing {fpath}"
        with open(fpath, "r", encoding="utf-8") as f:
            src = f.read()
        tree = ast.parse(src, filename=fpath)

        for node in ast.walk(tree):
            # 1. Zero re.sub calls
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if (
                    node.func.attr == "sub"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "re"
                ):
                    raise AssertionError(f"Forbidden re.sub call in {fname}")
                if node.func.attr == "enable_grad":
                    raise AssertionError(f"Forbidden enable_grad call in {fname}")
                if node.func.attr == "requires_grad_":
                    if not (
                        len(node.args) == 1
                        and isinstance(node.args[0], ast.Constant)
                        and node.args[0].value is False
                    ):
                        raise AssertionError(f"Forbidden requires_grad_(True) call in {fname}")
                if node.func.attr == "set_grad_enabled":
                    if not (
                        len(node.args) == 1
                        and isinstance(node.args[0], ast.Constant)
                        and node.args[0].value is False
                    ):
                        raise AssertionError(f"Forbidden set_grad_enabled(True) in {fname}")
                if node.func.attr == "register_forward_hook" and fname != "localization.py":
                    raise AssertionError(f"register_forward_hook only allowed in localization.py, found in {fname}")

            # 2. Zero autograd module / attribute access
            if isinstance(node, ast.Name) and node.id == "autograd":
                raise AssertionError(f"Forbidden autograd reference in {fname}")
            if isinstance(node, ast.Attribute) and node.attr == "autograd":
                raise AssertionError(f"Forbidden torch.autograd reference in {fname}")

            # 3. Zero stopword sets
            if isinstance(node, ast.Name) and node.id.lower() in stopword_names:
                raise AssertionError(f"Forbidden stopword variable {node.id!r} in {fname}")

            # 4. Zero output_attentions=True
            if isinstance(node, ast.keyword) and node.arg == "output_attentions":
                if isinstance(node.value, ast.Constant) and node.value.value is True:
                    raise AssertionError(f"Forbidden output_attentions=True in {fname}")

            # 5. Zero "eager" mode overrides (allows fail-loud guard `== "eager"`, forbids setting `"eager"`)
            if isinstance(node, ast.keyword) and node.arg in ("attn_implementation", "_attn_implementation"):
                if isinstance(node.value, ast.Constant) and node.value.value == "eager":
                    raise AssertionError(f"Forbidden {node.arg}='eager' override in {fname}")
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Attribute) and tgt.attr in ("attn_implementation", "_attn_implementation"):
                        if isinstance(node.value, ast.Constant) and node.value.value == "eager":
                            raise AssertionError(f"Forbidden {tgt.attr}='eager' assignment in {fname}")

            # 6. Zero GT field references outside run_benchmark.py
            if fname != "run_benchmark.py":
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    for tok in gt_tokens:
                        assert tok not in node.value, f"GT token {tok!r} in {fname}"
                elif isinstance(node, ast.Attribute) and node.attr in gt_tokens:
                    raise AssertionError(f"GT attribute {node.attr!r} in {fname}")
