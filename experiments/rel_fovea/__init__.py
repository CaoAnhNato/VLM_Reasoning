# -*- coding: utf-8 -*-
"""
R-FOVEA: Relative-Attention Foveated Focus & Matched-Geometry Counterfactual Verification
(`experiments/rel_fovea/`).

Uses PEP 562 `__getattr__` lazy imports for M2/M3 modules (`localization`, `adapters`,
`pipeline`) so M1 (`config`, `foveation`) imports cleanly before later milestones exist.
"""

import importlib

from experiments.rel_fovea.config import (
    TUNABLE_PARAM_NAMES,
    VALID_DTYPES,
    VALID_FOCUS_MODES,
    VALID_SPLITS,
    RelFoveaConfig,
    resolve_model_arch,
    resolve_torch_dtype,
)
from experiments.rel_fovea.foveation import (
    IsotropicWarpKnots,
    build_blind_mean_rgb,
    compute_isotropic_warp_knots,
    crop_native_padded,
    make_smooth_counterfactual,
    warp_fovea_isotropic,
)

_LAZY_SUBMODULES = frozenset({"localization", "adapters", "pipeline"})

_LAZY_SYMBOLS = {
    # localization (M2)
    "GENERIC_PROMPT": ("experiments.rel_fovea.localization", "GENERIC_PROMPT"),
    "AttentionResult": ("experiments.rel_fovea.localization", "AttentionResult"),
    "DecoderComponents": ("experiments.rel_fovea.localization", "DecoderComponents"),
    "RegionProposal": ("experiments.rel_fovea.localization", "RegionProposal"),
    "extract_regions": ("experiments.rel_fovea.localization", "extract_regions"),
    "get_middle_band_indices": ("experiments.rel_fovea.localization", "get_middle_band_indices"),
    "resolve_decoder_components": ("experiments.rel_fovea.localization", "resolve_decoder_components"),
    # adapters (M2)
    "RelFoveaAdapter": ("experiments.rel_fovea.adapters", "RelFoveaAdapter"),
    "VinternAdapter": ("experiments.rel_fovea.adapters", "VinternAdapter"),
    "HFVLMAdapter": ("experiments.rel_fovea.adapters", "HFVLMAdapter"),
    "MockRelFoveaAdapter": ("experiments.rel_fovea.adapters", "MockRelFoveaAdapter"),
    "build_adapter": ("experiments.rel_fovea.adapters", "build_adapter"),
    "get_kv_layer_keys": ("experiments.rel_fovea.adapters", "get_kv_layer_keys"),
    # pipeline (M3)
    "RelFoveaPipeline": ("experiments.rel_fovea.pipeline", "RelFoveaPipeline"),
    "RelFoveaResult": ("experiments.rel_fovea.pipeline", "RelFoveaResult"),
    "build_prompts": ("experiments.rel_fovea.pipeline", "build_prompts"),
}

__all__ = [
    # config (M1)
    "RelFoveaConfig",
    "TUNABLE_PARAM_NAMES",
    "VALID_FOCUS_MODES",
    "VALID_DTYPES",
    "VALID_SPLITS",
    "resolve_model_arch",
    "resolve_torch_dtype",
    # foveation (M1)
    "IsotropicWarpKnots",
    "compute_isotropic_warp_knots",
    "warp_fovea_isotropic",
    "crop_native_padded",
    "make_smooth_counterfactual",
    "build_blind_mean_rgb",
    # localization (M2, lazy)
    "GENERIC_PROMPT",
    "AttentionResult",
    "DecoderComponents",
    "RegionProposal",
    "extract_regions",
    "get_middle_band_indices",
    "resolve_decoder_components",
    # adapters (M2, lazy)
    "RelFoveaAdapter",
    "VinternAdapter",
    "HFVLMAdapter",
    "MockRelFoveaAdapter",
    "build_adapter",
    "get_kv_layer_keys",
    # pipeline (M3, lazy)
    "RelFoveaPipeline",
    "RelFoveaResult",
    "build_prompts",
]


def __getattr__(name: str):
    if name in _LAZY_SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    if name in _LAZY_SYMBOLS:
        module_path, attr_name = _LAZY_SYMBOLS[name]
        module = importlib.import_module(module_path)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals().keys()) | set(__all__) | set(_LAZY_SUBMODULES))
