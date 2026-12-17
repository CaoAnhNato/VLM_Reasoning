# -*- coding: utf-8 -*-
"""
Configuration & model-architecture registry for R-FOVEA (`experiments/rel_fovea/`).

Enforces strictly <= 4 tunable method hyperparameters:
  1. tau_sal   : (0.0, 1.0) Min-max normalized saliency threshold for R_1, R_2
  2. p_ctx     : [0.0, 1.0] Context padding ratio around R_k -> R_tilde_k
  3. lambda_cf : [0.0, 5.0] Visual-CD decoding & static focus-view prior exp(lambda_cf) (and opt-in CF lift)
  4. tau_len   : [0.0, 2.0] Token-length normalization exponent |h|^{-tau_len}
"""

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, Mapping, Tuple

import torch

TUNABLE_PARAM_NAMES: Tuple[str, ...] = ("tau_sal", "p_ctx", "lambda_cf", "tau_len")

VALID_FOCUS_MODES = frozenset({"fovea", "crop_joint", "fovea_crop"})
VALID_DTYPES = frozenset({"auto", "bf16", "fp16", "fp32"})
VALID_SPLITS = frozenset({"tune_60", "holdout_140", "dev_200", "full"})


@dataclass(frozen=True)
class RelFoveaConfig:
    """Frozen R-FOVEA configuration with strictly 4 tunable method hyperparameters."""

    # === Strictly 4 Tunable Method Hyperparameters ===
    tau_sal: float = 0.25     # (0.0, 1.0) Min-max normalized saliency threshold for R_1, R_2
    p_ctx: float = 0.60       # [0.0, 1.0] Context padding ratio around R_k -> R_tilde_k
    lambda_cf: float = 0.35   # [0.0, 5.0] Visual-CD weight & static focus-view prior exp(lambda_cf)
    tau_len: float = 0.15     # [0.0, 2.0] Token-length normalization exponent |h|^{-tau_len}

    # === Non-Tunable Runtime / Architecture / Ablation Options ===
    focus_mode: str = "crop_joint"        # {"fovea", "crop_joint", "fovea_crop"}
    model_name: str = "5CD-AI/Vintern-1B-v3_5"
    dtype: str = "bf16"                   # {"auto", "bf16", "fp16", "fp32"}
    split: str = "holdout_140"            # {"tune_60", "holdout_140", "dev_200", "full"}
    output_dir: str = "results/rel_fovea"
    max_new_tokens: int = 48              # Fixed decoding cap (>= 1)
    enable_rel_attention: bool = True     # Stage 1: A_q / (A_gen + 1e-6) vs raw A_q
    enable_secondary_region: bool = True  # Stage 1-2: disjoint secondary region R_2
    enable_joint_multiview: bool = True   # Stage 2: [V_0 + V_crop] joint multiview
    enable_visual_cd: bool = True         # Stage 2: Mean-RGB Visual-CD on concise
    enable_cf_proof: bool = False         # Stage 3 (v14 default False): opt-in blurred-ROI CF gate & lift

    def __post_init__(self) -> None:
        if isinstance(self.tau_sal, bool):
            raise ValueError(f"tau_sal must be a float in (0.0, 1.0), got {self.tau_sal!r}")
        tau_s = float(self.tau_sal)
        if not math.isfinite(tau_s) or not (0.0 < tau_s < 1.0):
            raise ValueError(f"tau_sal must be finite in (0.0, 1.0), got {self.tau_sal!r}")

        if isinstance(self.p_ctx, bool):
            raise ValueError(f"p_ctx must be a float in [0.0, 1.0], got {self.p_ctx!r}")
        p_c = float(self.p_ctx)
        if not math.isfinite(p_c) or not (0.0 <= p_c <= 1.0):
            raise ValueError(f"p_ctx must be finite in [0.0, 1.0], got {self.p_ctx!r}")

        if isinstance(self.lambda_cf, bool):
            raise ValueError(f"lambda_cf must be a float in [0.0, 5.0], got {self.lambda_cf!r}")
        lam = float(self.lambda_cf)
        if not math.isfinite(lam) or not (0.0 <= lam <= 5.0):
            raise ValueError(f"lambda_cf must be finite in [0.0, 5.0], got {self.lambda_cf!r}")

        if isinstance(self.tau_len, bool):
            raise ValueError(f"tau_len must be a float in [0.0, 2.0], got {self.tau_len!r}")
        tau_l = float(self.tau_len)
        if not math.isfinite(tau_l) or not (0.0 <= tau_l <= 2.0):
            raise ValueError(f"tau_len must be finite in [0.0, 2.0], got {self.tau_len!r}")

        if self.focus_mode not in VALID_FOCUS_MODES:
            raise ValueError(
                f"focus_mode must be one of {sorted(VALID_FOCUS_MODES)}, got {self.focus_mode!r}"
            )
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError(f"model_name must be a non-empty string, got {self.model_name!r}")
        if self.dtype not in VALID_DTYPES:
            raise ValueError(f"dtype must be one of {sorted(VALID_DTYPES)}, got {self.dtype!r}")
        if self.split not in VALID_SPLITS:
            raise ValueError(f"split must be one of {sorted(VALID_SPLITS)}, got {self.split!r}")
        if not isinstance(self.output_dir, str) or not self.output_dir.strip():
            raise ValueError(f"output_dir must be a non-empty string, got {self.output_dir!r}")

        if isinstance(self.max_new_tokens, (bool, float)):
            raise ValueError(f"max_new_tokens must be an integer >= 1, got {self.max_new_tokens!r}")
        max_tok = int(self.max_new_tokens)
        if max_tok < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {max_tok}")

        for flag_name in (
            "enable_rel_attention",
            "enable_secondary_region",
            "enable_joint_multiview",
            "enable_visual_cd",
            "enable_cf_proof",
        ):
            flag_val = getattr(self, flag_name)
            if not isinstance(flag_val, bool):
                raise ValueError(f"{flag_name} must be a bool, got {flag_val!r}")

        object.__setattr__(self, "tau_sal", tau_s)
        object.__setattr__(self, "p_ctx", p_c)
        object.__setattr__(self, "lambda_cf", lam)
        object.__setattr__(self, "tau_len", tau_l)
        object.__setattr__(self, "model_name", self.model_name.strip())
        object.__setattr__(self, "output_dir", self.output_dir.strip())
        object.__setattr__(self, "max_new_tokens", max_tok)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RelFoveaConfig":
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected Mapping for RelFoveaConfig.from_dict, got {type(data).__name__}")
        valid_fields = set(cls.__dataclass_fields__.keys())
        unknown = sorted(set(data.keys()) - valid_fields)
        if unknown:
            raise ValueError(f"Unknown RelFoveaConfig field(s): {unknown}")
        return cls(**dict(data))


def resolve_model_arch(model_name: str) -> str:
    """Resolve official repo ID to backend adapter family: 'vintern' vs 'transformers_vlm'."""
    return "vintern" if "vintern" in str(model_name).lower() else "transformers_vlm"


def resolve_torch_dtype(dtype_name: str, device: str = "cuda") -> torch.dtype:
    """Resolve config dtype string ('auto', 'bf16', 'fp16', 'fp32') to torch.dtype."""
    name = str(dtype_name).lower().strip()
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    if name == "fp32":
        return torch.float32
    if name == "auto":
        if str(device).startswith("cuda") and torch.cuda.is_available():
            major, _ = torch.cuda.get_device_capability()
            return torch.bfloat16 if major >= 8 else torch.float16
        return torch.float32
    raise ValueError(f"Unsupported dtype {dtype_name!r}; expected one of {sorted(VALID_DTYPES)}")
