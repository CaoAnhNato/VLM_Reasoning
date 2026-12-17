# -*- coding: utf-8 -*-
"""
Core FoveaProof v14 Inference Pipeline (`experiments/rel_fovea/pipeline.py`).

Implements the 5-step training-free FoveaProof v14 method:
  1. Zero-OOM middle-band post-RoPE Rel-Att localization & region extraction (R_1, R_1_tilde, R_2_tilde).
  2. Focused view assembly across `focus_mode` in {"fovea", "crop_joint", "fovea_crop"}.
  3. Hybrid Visual-CD (`concise`) + greedy (`verb`) candidate generation, exact dedup, and question-echo hygiene.
  4. Blind mean-RGB `I_empty` visual-grounding filter (with opt-in `enable_cf_proof` blurred-ROI miss gate).
  5. Clean Bayesian Stage-3 selection: Mean-token Visual-PMI + static focus-view prior exp(lambda_cf)
     + unweighted consensus `vote_w` + `dedup_norm` before Softmax/MBR.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
import time
from typing import Any, Dict, List, Optional, Tuple, Union

from PIL import Image
import torch

from experiments.rel_fovea.adapters import RelFoveaAdapter
from experiments.rel_fovea.config import RelFoveaConfig
from experiments.rel_fovea.foveation import (
    build_blind_mean_rgb,
    crop_native_padded,
    make_smooth_counterfactual,
    warp_fovea_isotropic,
)
from experiments.rel_fovea.localization import GENERIC_PROMPT, extract_regions
from scripts.benchmark.metrics import _normalized_edit_similarity, normalize_answer


@dataclass
class RelFoveaResult:
    """Structured end-to-end output of `RelFoveaPipeline.run`."""

    pred_text: str
    stage1_bbox: List[int]
    secondary_bbox: Optional[List[int]]
    best_view_name: str
    gate_active: bool
    delta_cf_h0: float
    candidates: List[str]
    candidate_scores: List[float]
    timing: Dict[str, float]
    diagnostics: Dict[str, Any] = field(default_factory=dict)


_CONCISE_INSTR = "Trả lời ngắn gọn (chỉ nêu cụm từ hoặc số đáp án)"
_VERB_INSTR = "Trả lời ngắn gọn (chỉ chép nguyên văn chữ hoặc số đáp án trong ảnh)"


def build_prompts(question: str) -> Tuple[str, str]:
    """Build colon-terminated question-first recency `(p_concise, p_verb)` prompts."""
    q_clean = str(question or "").strip()
    p_concise = f"{q_clean}\n{_CONCISE_INSTR}: "
    p_verb = f"{q_clean}\n{_VERB_INSTR}: "
    return p_concise, p_verb


def _strip_self_instruction_prefix(text: str) -> str:
    """Strip exact self-instruction prefix `<instr>:` when followed by non-empty text."""
    s = str(text or "").strip()
    for instr in (_CONCISE_INSTR, _VERB_INSTR):
        prefix = f"{instr}:"
        if s.startswith(prefix):
            rest = s[len(prefix) :].strip()
            if rest:
                return rest
    return s


def _sym_token_f1(a: str, b: str) -> float:
    """Symmetric multiset token F1 in [0, 1] using official `normalize_answer`."""
    if a == b:
        return 1.0
    ta = normalize_answer(a).split()
    tb = normalize_answer(b).split()
    if not ta or not tb:
        return 0.0
    ca = Counter(ta)
    cb = Counter(tb)
    overlap = sum((ca & cb).values())
    if overlap == 0:
        return 0.0
    return (2.0 * float(overlap)) / float(len(ta) + len(tb))


class RelFoveaPipeline:
    """Training-free R-FOVEA inference pipeline operating on a `RelFoveaAdapter`."""

    def __init__(
        self,
        adapter: RelFoveaAdapter,
        config: Optional[RelFoveaConfig] = None,
    ) -> None:
        self.adapter = adapter
        self.config = config or RelFoveaConfig()

    def __call__(self, image: Image.Image, question: str) -> RelFoveaResult:
        return self.run(image, question)

    def _assemble_focus_views(
        self,
        rgb_img: Image.Image,
        r1_tilde: List[int],
        r2_tilde: Optional[List[int]],
        focus_mode: str,
        enable_joint_multiview: bool = True,
    ) -> List[Tuple[str, Union[Image.Image, List[Image.Image]]]]:
        focus_views: List[Tuple[str, Union[Image.Image, List[Image.Image]]]] = []
        supports_mv = bool(self.adapter.supports_multiview()) and bool(enable_joint_multiview)

        if focus_mode == "fovea":
            v_fov = warp_fovea_isotropic(rgb_img, r1_tilde)
            focus_views.append(("V_fov", v_fov))
            if r2_tilde is not None:
                focus_views.append(("V_fov_2", warp_fovea_isotropic(rgb_img, r2_tilde)))
            return focus_views

        if focus_mode == "crop_joint":
            v_crop = crop_native_padded(rgb_img, r1_tilde)
            focus_views.append(("V_crop", v_crop))
            if supports_mv:
                focus_views.append(("V_0+V_crop", [rgb_img, v_crop]))
            if r2_tilde is not None:
                v_crop2 = crop_native_padded(rgb_img, r2_tilde)
                if supports_mv:
                    focus_views.append(("V_0+V_crop_2", [rgb_img, v_crop2]))
                else:
                    focus_views.append(("V_crop_2", v_crop2))
            return focus_views

        if focus_mode == "fovea_crop":
            v_fov = warp_fovea_isotropic(rgb_img, r1_tilde)
            v_crop = crop_native_padded(rgb_img, r1_tilde)
            if supports_mv:
                focus_views.append(("V_0+V_fov", [rgb_img, v_fov]))
                focus_views.append(("V_0+V_crop", [rgb_img, v_crop]))
            else:
                focus_views.append(("V_fov", v_fov))
                focus_views.append(("V_crop", v_crop))
            if r2_tilde is not None:
                v_crop2 = crop_native_padded(rgb_img, r2_tilde)
                if supports_mv:
                    focus_views.append(("V_0+V_crop_2", [rgb_img, v_crop2]))
                else:
                    focus_views.append(("V_crop_2", v_crop2))
            return focus_views

        raise ValueError(f"Unsupported focus_mode: {focus_mode!r}")

    def run(self, image: Image.Image, question: str) -> RelFoveaResult:
        """Execute the 5-step R-FOVEA pipeline inside `torch.inference_mode()`."""
        t_start = time.perf_counter()
        cfg = self.config
        rgb_img = image.convert("RGB") if image.mode != "RGB" else image
        img_w, img_h = rgb_img.size

        p_concise, p_verb = build_prompts(question)
        p_score = p_concise

        with torch.inference_mode():
            # Step 1: Zero-OOM middle-band Rel-Att localization & region extraction
            t1 = time.perf_counter()
            if cfg.enable_rel_attention:
                loc = self.adapter.extract_rel_attention(rgb_img, question, GENERIC_PROMPT)
            else:
                loc = self.adapter.extract_rel_attention(
                    rgb_img, question, GENERIC_PROMPT, use_relative_attention=False
                )
            regions = extract_regions(
                loc.saliency_map,
                img_w,
                img_h,
                tau_sal=cfg.tau_sal,
                p_ctx=cfg.p_ctx,
            )
            r1 = list(regions.r1)
            r1_tilde = list(regions.r1_tilde)
            r2_tilde = (
                list(regions.r2_tilde)
                if (cfg.enable_secondary_region and regions.r2_tilde is not None)
                else None
            )
            t_loc_s = time.perf_counter() - t1

            # Step 2: Focused view assembly (V_0 always participates)
            t2 = time.perf_counter()
            focus_views = self._assemble_focus_views(
                rgb_img=rgb_img,
                r1_tilde=r1_tilde,
                r2_tilde=r2_tilde,
                focus_mode=cfg.focus_mode,
                enable_joint_multiview=cfg.enable_joint_multiview,
            )
            all_views: List[Tuple[str, Union[Image.Image, List[Image.Image]]]] = [
                ("V_0", rgb_img)
            ] + focus_views
            t_views_s = time.perf_counter() - t2

            # Step 3: Hybrid Visual-CD (concise) + greedy (verb) generation & exact dedup
            t3 = time.perf_counter()
            i_empty = build_blind_mean_rgb(rgb_img)
            vcd_attr = getattr(self.adapter, "supports_visual_cd", False)
            has_visual_cd = bool(vcd_attr() if callable(vcd_attr) else vcd_attr)
            use_visual_cd = has_visual_cd and bool(cfg.enable_visual_cd) and float(cfg.lambda_cf) > 0.0

            raw_hyps: List[str] = []
            rollout_entries: List[Tuple[int, str]] = []
            per_view_hyps: Dict[str, Dict[str, str]] = {}
            h0_concise = ""
            h0_verb = ""
            for view_idx, (view_name, view_obj) in enumerate(all_views):
                if use_visual_cd:
                    c_txt = str(
                        self.adapter.generate_view(
                            view_obj,
                            p_concise,
                            max_new_tokens=cfg.max_new_tokens,
                            blind_image=i_empty,
                            lambda_cd=float(cfg.lambda_cf),
                        )
                        or ""
                    ).strip()
                else:
                    c_txt = str(
                        self.adapter.generate_view(
                            view_obj, p_concise, max_new_tokens=cfg.max_new_tokens
                        )
                        or ""
                    ).strip()
                v_txt = str(
                    self.adapter.generate_view(
                        view_obj, p_verb, max_new_tokens=cfg.max_new_tokens
                    )
                    or ""
                ).strip()
                per_view_hyps[view_name] = {"concise": c_txt, "verb": v_txt}
                c_clean = _strip_self_instruction_prefix(c_txt)
                v_clean = _strip_self_instruction_prefix(v_txt)
                if view_name == "V_0":
                    h0_concise = c_clean
                    h0_verb = v_clean
                raw_hyps.append(c_clean)
                raw_hyps.append(v_clean)
                rollout_entries.append((view_idx, c_clean))
                rollout_entries.append((view_idx, v_clean))

            if normalize_answer(h0_concise) != "":
                h_0 = h0_concise
            elif normalize_answer(h0_verb) != "":
                h_0 = h0_verb
            else:
                h_0 = ""

            pool_h = list(
                dict.fromkeys(
                    cand.strip()
                    for cand in raw_hyps
                    if normalize_answer(cand.strip()) != ""
                )
            )
            q_norm = normalize_answer(question)
            echo_norms = {
                n
                for n in (
                    q_norm,
                    normalize_answer(p_concise),
                    normalize_answer(p_verb),
                    normalize_answer(_CONCISE_INSTR),
                    normalize_answer(_VERB_INSTR),
                )
                if n
            }
            if echo_norms:
                non_echo = [c for c in pool_h if normalize_answer(c) not in echo_norms]
                if non_echo:
                    pool_h = non_echo
            t_gen_s = time.perf_counter() - t3

            base_diag: Dict[str, Any] = {
                "r1": r1,
                "r1_tilde": r1_tilde,
                "r2": list(regions.r2) if regions.r2 is not None else None,
                "r2_tilde": r2_tilde,
                "r1_mass": float(regions.r1_mass),
                "r2_mass": float(regions.r2_mass),
                "alpha_vis_mean": float(loc.alpha_vis_mean),
                "kept_head_ratio": float(loc.kept_head_ratio),
                "middle_layers": list(loc.middle_layers),
                "grid_shape": [int(loc.grid_shape[0]), int(loc.grid_shape[1])],
                "focus_mode": cfg.focus_mode,
                "view_names": [vname for vname, _ in all_views],
                "h_0": h_0,
                "h_0_concise": h0_concise,
                "h_0_verb": h0_verb,
                "per_view_hyps": per_view_hyps,
                "raw_pool_size": len(raw_hyps),
                "dedup_pool_size": len(pool_h),
                "ablation_flags": {
                    "enable_rel_attention": bool(cfg.enable_rel_attention),
                    "enable_secondary_region": bool(cfg.enable_secondary_region),
                    "enable_joint_multiview": bool(cfg.enable_joint_multiview),
                    "enable_visual_cd": bool(cfg.enable_visual_cd),
                    "enable_cf_proof": bool(cfg.enable_cf_proof),
                },
            }

            if not pool_h:
                t_total = time.perf_counter() - t_start
                base_diag["empty_pool"] = True
                base_diag["grounded_pool_size"] = 0
                base_diag["grounding_fallback_used"] = False
                return RelFoveaResult(
                    pred_text="",
                    stage1_bbox=r1_tilde,
                    secondary_bbox=r2_tilde,
                    best_view_name="V_0",
                    gate_active=False,
                    delta_cf_h0=0.0,
                    candidates=[],
                    candidate_scores=[],
                    timing={
                        "loc_s": t_loc_s,
                        "views_s": t_views_s,
                        "gen_s": t_gen_s,
                        "score_s": 0.0,
                        "select_s": 0.0,
                        "total_s": t_total,
                    },
                    diagnostics=base_diag,
                )

            # Step 4: I_empty visual-grounding filter (plus opt-in counterfactual miss gate when enable_cf_proof=True)
            t4 = time.perf_counter()
            eval_views: List[Union[Image.Image, List[Image.Image]]] = [
                v_obj for _, v_obj in all_views
            ]
            view_scores = self.adapter.score_candidates_views(eval_views, p_score, pool_h)
            i_empty_scores = self.adapter.score_candidates_single_view(i_empty, p_score, pool_h)
            n_views = len(all_views)
            v0_scores = view_scores[0]

            grounded_indices: List[int] = []
            vis_margins: List[float] = []
            for m in range(len(pool_h)):
                max_v_logp = max(float(view_scores[k][m]) for k in range(n_views))
                margin = max_v_logp - float(i_empty_scores[m])
                vis_margins.append(margin)
                if margin > 0.0:
                    grounded_indices.append(m)

            grounding_fallback_used = False
            if not grounded_indices:
                grounded_indices = list(range(len(pool_h)))
                grounding_fallback_used = True

            h_grounded = [pool_h[m] for m in grounded_indices]

            if cfg.enable_cf_proof:
                if h_0 != "":
                    v_cf = make_smooth_counterfactual(rgb_img, r1_tilde, core_box=r1)
                    s_cf_h0 = float(
                        self.adapter.score_candidates_single_view(v_cf, p_score, [h_0])[0]
                    )
                    if h_0 in pool_h:
                        s_v0_h0 = float(v0_scores[pool_h.index(h_0)])
                    else:
                        s_v0_h0 = float(
                            self.adapter.score_candidates_single_view(rgb_img, p_score, [h_0])[0]
                        )
                    delta_cf_h0 = s_v0_h0 - s_cf_h0
                    gate = 1 if delta_cf_h0 > 0.0 else 0
                else:
                    r1_valid = (
                        len(r1_tilde) == 4
                        and r1_tilde[2] > r1_tilde[0]
                        and r1_tilde[3] > r1_tilde[1]
                    )
                    delta_cf_h0 = 0.0
                    gate = 1 if r1_valid else 0
            else:
                delta_cf_h0 = 0.0
                gate = 0
            t_score_s = time.perf_counter() - t4

            # Step 5: Clean Bayesian Visual-PMI + View-Prior Consensus + dedup_norm + Hybrid MBR (v14)
            t5 = time.perf_counter()
            token_lengths = self.adapter.count_candidate_tokens(h_grounded)
            best_view_per_cand: List[str] = []
            cf_lifts: List[float] = []
            log_evs: List[float] = []
            pmi_toks: List[float] = []
            vote_weights: List[float] = []
            e_vals: List[float] = []

            lam_val = float(cfg.lambda_cf)
            if n_views > 1:
                mv_supported = bool(self.adapter.supports_multiview()) and bool(cfg.enable_joint_multiview)
                if cfg.enable_cf_proof:
                    n_focus = n_views - 1
                    w_v0 = (float(n_focus) if (gate == 0 and lam_val > 0.0) else 1.0) * math.exp(
                        lam_val * (1.0 - float(gate))
                    )
                    w_focus = math.exp(lam_val * float(gate))
                else:
                    # FoveaProof v14 default: static focus-view prior exp(lambda_cf) without V_cf gate overhead
                    w_v0 = 1.0
                    w_focus = math.exp(lam_val)
                weights_v = [w_v0] + [
                    (0.2 * w_focus)
                    if (mv_supported and vname in ("V_crop", "V_crop_2"))
                    else ((2.0 * w_focus) if (mv_supported and "+" in vname) else w_focus)
                    for vname, _ in all_views[1:]
                ]
                sum_wv = sum(weights_v)
                log_pi_norm = [math.log(wv / sum_wv) for wv in weights_v]
            else:
                log_pi_norm = [0.0]

            rollout_norms_clean = [
                normalize_answer(raw_txt)
                for _, raw_txt in rollout_entries
                if normalize_answer(raw_txt) != ""
            ]
            n_roll = max(1, len(rollout_norms_clean))
            norm_grounded = [normalize_answer(c) for c in h_grounded]

            for j, m in enumerate(grounded_indices):
                tok_len_j = float(max(1, int(token_lengths[j])))
                mean_v_m = [float(view_scores[k][m]) / tok_len_j for k in range(n_views)]
                mean_empty_m = float(i_empty_scores[m]) / tok_len_j

                best_k = max(
                    range(n_views),
                    key=lambda k: mean_v_m[k] + float(log_pi_norm[k]),
                )
                v_weighted = torch.tensor(
                    [mean_v_m[k] + float(log_pi_norm[k]) for k in range(n_views)],
                    dtype=torch.float64,
                )
                log_ev_tok = float(torch.logsumexp(v_weighted, dim=0).item())
                pmi_tok = log_ev_tok - mean_empty_m
                cf_lift = 0.0

                cand_norm = norm_grounded[j]
                vote_w = max(
                    1e-6,
                    sum(1 for r_norm in rollout_norms_clean if r_norm == cand_norm) / float(n_roll),
                )
                pmi_clamped = max(-20.0, min(20.0, pmi_tok))
                bayes_sum = tok_len_j * (log_ev_tok - math.log1p(math.exp(-pmi_clamped)))
                score_norm = bayes_sum / (tok_len_j ** float(cfg.tau_len))
                e_j = score_norm + math.log(max(1e-6, vote_w))
                best_view_per_cand.append(all_views[best_k][0])
                cf_lifts.append(float(cf_lift))
                log_evs.append(log_ev_tok)
                pmi_toks.append(float(pmi_tok))
                vote_weights.append(float(vote_w))
                e_vals.append(float(e_j))

            best_idx_by_norm: Dict[str, int] = {}
            for j, nk in enumerate(norm_grounded):
                if nk not in best_idx_by_norm or e_vals[j] > e_vals[best_idx_by_norm[nk]]:
                    best_idx_by_norm[nk] = j
            kept_indices = list(best_idx_by_norm.values())
            h_grounded = [h_grounded[j] for j in kept_indices]
            norm_grounded = [norm_grounded[j] for j in kept_indices]
            grounded_indices = [grounded_indices[j] for j in kept_indices]
            e_vals = [e_vals[j] for j in kept_indices]
            best_view_per_cand = [best_view_per_cand[j] for j in kept_indices]
            cf_lifts = [cf_lifts[j] for j in kept_indices]
            log_evs = [log_evs[j] for j in kept_indices]
            pmi_toks = [pmi_toks[j] for j in kept_indices]
            vote_weights = [vote_weights[j] for j in kept_indices]
            token_lengths = [token_lengths[j] for j in kept_indices]

            max_e = max(e_vals)
            exps = [math.exp(max(-60.0, e - max_e)) for e in e_vals]
            z = sum(exps)
            w = [val / z for val in exps]

            n_grounded = len(h_grounded)
            u_vals: List[float] = []
            candidate_scores: List[float] = []
            for j in range(n_grounded):
                u_j = sum(
                    w[b]
                    * (
                        0.5 * _sym_token_f1(h_grounded[j], h_grounded[b])
                        + 0.5 * _normalized_edit_similarity(norm_grounded[j], norm_grounded[b])
                    )
                    for b in range(n_grounded)
                )
                u_vals.append(float(u_j))
                candidate_scores.append(float(u_j))

            best_j = max(
                range(n_grounded),
                key=lambda j: (round(candidate_scores[j], 12), e_vals[j]),
            )
            pred_text = h_grounded[best_j]
            best_view_name = best_view_per_cand[best_j]
            t_select_s = time.perf_counter() - t5

        t_total = time.perf_counter() - t_start
        base_diag.update(
            {
                "empty_pool": False,
                "grounded_pool_size": len(h_grounded),
                "grounding_fallback_used": grounding_fallback_used,
                "vis_margins_all": vis_margins,
                "view_scores_grounded": [
                    [float(view_scores[k][m]) for m in grounded_indices] for k in range(n_views)
                ],
                "i_empty_scores_grounded": [float(i_empty_scores[m]) for m in grounded_indices],
                "token_lengths": [int(t) for t in token_lengths],
                "cf_lifts_grounded": cf_lifts,
                "log_ev_grounded": log_evs,
                "pmi_tok_grounded": pmi_toks,
                "vote_weights_grounded": vote_weights,
                "evidence_scores": e_vals,
                "posterior_weights": w,
                "mbr_utilities": u_vals,
                "best_view_per_cand": best_view_per_cand,
            }
        )

        return RelFoveaResult(
            pred_text=pred_text,
            stage1_bbox=r1_tilde,
            secondary_bbox=r2_tilde,
            best_view_name=best_view_name,
            gate_active=bool(gate == 1),
            delta_cf_h0=float(delta_cf_h0),
            candidates=list(h_grounded),
            candidate_scores=list(candidate_scores),
            timing={
                "loc_s": t_loc_s,
                "views_s": t_views_s,
                "gen_s": t_gen_s,
                "score_s": t_score_s,
                "select_s": t_select_s,
                "total_s": t_total,
            },
            diagnostics=base_diag,
        )
