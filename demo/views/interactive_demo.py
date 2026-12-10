"""Page 1: Interactive 3-Stage FoveaProof Demo & 1,222-Sample Explorer."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from data_loader import (
    CURATED_PRESETS,
    PRESET_DESCRIPTIONS,
    build_view_hypotheses_table,
    load_predictions,
    load_sample_image,
)
from visuals import (
    COLOR_R1_TILDE,
    COLOR_R2,
    compute_stage2_debias_data,
    draw_stage1_overlay,
    make_consensus_chart,
    make_counterfactual_mask,
    make_foveated_crop,
    make_mean_image_swatch,
    make_visual_cd_chart,
    make_zoom_confidence_chart,
)


def _sync_preset_selection() -> None:
    choice = st.session_state.get("preset_pill")
    if choice in CURATED_PRESETS:
        st.session_state["selected_sample_key"] = CURATED_PRESETS[choice]


def _render_showcase_selector(df: pd.DataFrame) -> str:
    """Render quick curated presets and expandable 1,222-sample explorer."""
    preset_labels = list(CURATED_PRESETS.keys())
    if "selected_sample_key" not in st.session_state:
        st.session_state["selected_sample_key"] = CURATED_PRESETS[preset_labels[0]]
    if "preset_pill" not in st.session_state:
        st.session_state["preset_pill"] = preset_labels[0]

    with st.container(border=True):
        st.markdown("**Chọn mẫu trình diễn tiêu biểu (`Showcase Presets`)**")
        st.pills(
            "Showcase presets",
            options=preset_labels,
            selection_mode="single",
            key="preset_pill",
            on_change=_sync_preset_selection,
            label_visibility="collapsed",
        )
        cur_key = st.session_state["selected_sample_key"]
        if cur_key in PRESET_DESCRIPTIONS:
            st.caption(f"💡 {PRESET_DESCRIPTIONS[cur_key]}")

        with st.expander("Khám phá toàn bộ 1,222 mẫu kiểm chứng (Full 1,222-Sample Explorer)", expanded=False):
            c_filter, c_search, c_pick = st.columns([1.2, 1.3, 2.0])
            with c_filter:
                category = st.selectbox(
                    "Lọc nhóm mẫu",
                    options=[
                        "Tất cả (1,222)",
                        "FoveaProof sửa đúng V₀",
                        "Kích hoạt vùng phụ R̃₂",
                        "Cổng tắt zoom (Gate = 0)",
                        "Đạt Exact Match 100%",
                    ],
                )
            with c_search:
                query_text = st.text_input("Tìm từ khóa (ảnh / câu hỏi / đáp án)", value="", placeholder="Ví dụ: Đà Nẵng, 2709, karaoke...")

            filtered = df.copy()
            if category == "FoveaProof sửa đúng V₀":
                filtered = filtered[filtered["improved_over_h0"]]
            elif category == "Kích hoạt vùng phụ R̃₂":
                filtered = filtered[filtered["has_secondary"]]
            elif category == "Cổng tắt zoom (Gate = 0)":
                filtered = filtered[~filtered["gate_active"]]
            elif category == "Đạt Exact Match 100%":
                filtered = filtered[filtered["em_verified"] >= 0.999]

            if query_text.strip():
                q_low = query_text.strip().lower()
                mask = (
                    filtered["sample_key"].str.lower().str.contains(q_low, regex=False)
                    | filtered["question"].str.lower().str.contains(q_low, regex=False)
                    | filtered["pred_answer"].str.lower().str.contains(q_low, regex=False)
                    | filtered["h0_answer"].str.lower().str.contains(q_low, regex=False)
                )
                filtered = filtered[mask]

            with c_pick:
                if filtered.empty:
                    st.warning("Không tìm thấy mẫu phù hợp bộ lọc hiện tại.")
                else:
                    options = filtered["sample_key"].tolist()
                    label_map = {
                        row["sample_key"]: (
                            f"{row['sample_key']} | {row['pred_answer'][:32]} "
                            f"({'EM=1' if row['em_verified'] >= 0.999 else f'F1={row['f1_verified']*100:.0f}%'})"
                        )
                        for _, row in filtered.iterrows()
                    }
                    default_idx = options.index(cur_key) if cur_key in options else 0
                    chosen_key = st.selectbox(
                        f"Chọn từ {len(options)} mẫu phù hợp",
                        options=options,
                        index=default_idx,
                        format_func=lambda k: label_map.get(k, k),
                    )
                    if chosen_key != cur_key:
                        st.session_state["selected_sample_key"] = chosen_key
                        reverse_preset = {v: k for k, v in CURATED_PRESETS.items()}
                        st.session_state["preset_pill"] = reverse_preset.get(chosen_key)
                        st.rerun()

    return st.session_state["selected_sample_key"]


def _render_answer_banner(rec: dict) -> None:
    """Display 3-column comparison of Baseline V0 draft h0, FoveaProof output, and Ground Truth."""
    diag = rec.get("diagnostics") or {}
    s1 = rec.get("stage1_metrics") or {}
    s2 = rec.get("stage2_metrics") or {}

    question = html.escape(str(rec.get("question", "")))
    h0 = html.escape(str(diag.get("h_0", "—")))
    pred = html.escape(str(rec.get("pred_answer", "")))
    gt_list = rec.get("verified_all_answers") or rec.get("gt_answers") or []
    gt_str = html.escape(", ".join(str(x) for x in gt_list[:3]) if gt_list else "—")

    em = float(s2.get("em_verified", 0.0))
    f1 = float(s2.get("f1_verified", 0.0)) * 100.0
    anls = float(s2.get("anls_verified", 0.0)) * 100.0
    recall = float(s1.get("recall", 0.0)) * 100.0
    gate_active = bool(rec.get("gate_active", False))
    delta_cf = float(rec.get("delta_cf_h0", 0.0))
    best_view = html.escape(str(rec.get("best_view_name", "V_0")))

    c1, c2, c3 = st.columns([1.15, 1.15, 1.0])
    with c1:
        with st.container(border=True):
            st.caption(f"CÂU HỎI & BASELINE V₀ (`{html.escape(rec['sample_key'])}`)")
            st.markdown(f"**❓ {question}**")
            st.markdown(
                f"<div class='fp-badge-box fp-box-neutral'>"
                f"<span class='fp-label'>Nháp ảnh toàn cục V₀ (h₀):</span><br>"
                f"<span class='fp-ans-v0'>{h0}</span></div>",
                unsafe_allow_html=True,
            )

    with c2:
        with st.container(border=True):
            status_cls = "fp-box-win" if em >= 0.999 else "fp-box-blue"
            gate_badge = (
                f"<span class='fp-pill fp-pill-green'>✓ Keep Zoom · Δ_CF = {delta_cf:+.2f}</span>"
                if gate_active
                else f"<span class='fp-pill fp-pill-amber'>✗ Remove Zoom · Δ_CF = {delta_cf:+.2f}</span>"
            )
            st.caption("KẾT QUẢ FOVEAPROOF (ĐỀ XUẤT)")
            st.markdown(
                f"<div class='fp-badge-box {status_cls}'>"
                f"<span class='fp-label'>Đáp án chốt cuối cùng:</span><br>"
                f"<span class='fp-ans-fp'>{pred}</span></div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"<div style='margin-top:8px;'>"
                f"<span class='fp-pill fp-pill-blue'>★ View: {best_view}</span> "
                f"{gate_badge}</div>",
                unsafe_allow_html=True,
            )

    with c3:
        with st.container(border=True):
            st.caption("CHUẨN KIỂM CHỨNG & THƯỚC ĐO")
            st.markdown(f"**Ground Truth:** `{gt_str}`")
            m1, m2 = st.columns(2)
            m1.metric("Token F1", f"{f1:.1f}%")
            m2.metric("Exact Match", f"{em*100:.0f}%")
            m3, m4 = st.columns(2)
            m3.metric("ANLS", f"{anls:.1f}%")
            m4.metric("ROI Recall", f"{recall:.0f}%")


def render_stage1_panel(rec: dict, img, key_prefix: str = "s1", show_eval_metrics: bool = True) -> None:
    """Stage 1: Rel-Att Focus Map Localization (shared between presets & live GPU run)."""
    diag = rec.get("diagnostics") or {}
    s1 = rec.get("stage1_metrics") or {}
    r1 = diag.get("r1")
    r1_tilde = diag.get("r1_tilde") or rec.get("pred_bbox")
    r2_tilde = diag.get("r2_tilde") or rec.get("secondary_bbox")
    gt_bbox = rec.get("gt_bbox")

    with st.container(border=True):
        st.subheader("Stage 1 · Rel-Att Focus Map Localization")
        st.caption(
            "Trích attention post-RoPE các tầng giữa của LLM, chuẩn hóa tương đối `A_q ÷ A_gen` để khử attention sink và khóa hộp ROI ngữ cảnh `R̃₁`."
        )

        col_img, col_ctrl = st.columns([1.45, 1.0])
        with col_ctrl:
            st.markdown("**Lớp phủ trực quan trên V₀**")
            t1, t2 = st.columns(2)
            sample_id = rec.get("sample_key", "sample")
            show_r1 = t1.checkbox("R₁ (Tight Focus)", value=True, key=f"{key_prefix}_r1_{sample_id}")
            show_r1_tilde = t2.checkbox("R̃₁ (+60% Ctx)", value=True, key=f"{key_prefix}_r1t_{sample_id}")
            show_r2 = t1.checkbox("R̃₂ (Secondary)", value=r2_tilde is not None, disabled=r2_tilde is None, key=f"{key_prefix}_r2_{sample_id}")
            show_gt = t2.checkbox("GT BBox", value=False, disabled=gt_bbox is None, key=f"{key_prefix}_gt_{sample_id}")

            layers = diag.get("middle_layers") or [14, 16, 18, 20]
            grid = diag.get("grid_shape") or [32, 16]
            c_a, c_b = st.columns(2)
            c_a.metric("R₁ Saliency Mass", f"{float(diag.get('r1_mass', 0.0)):.2f}", border=True)
            c_b.metric("Mean α_vis", f"{float(diag.get('alpha_vis_mean', 0.0)):.3f}", border=True)
            c_c, c_d = st.columns(2)
            if show_eval_metrics and s1:
                c_c.metric("Hit@0.5 Recall", "Đạt" if float(s1.get("hit_recall_05", 0.0)) >= 0.5 else "Chưa", border=True)
            else:
                c_c.metric("Grid Patch", f"{grid[0]}×{grid[1]}", border=True)
            c_d.metric("Multi-Box R̃₂", "Bật" if r2_tilde is not None else "Không", border=True)

            st.caption(
                f"📐 Middle layers `{layers}` · Head keep ratio `{float(diag.get('kept_head_ratio', 1.0)):.2f}`"
            )
            st.caption(f"📦 `R₁ = {r1}` · `R̃₁ = {r1_tilde}`" + (f" · `R̃₂ = {r2_tilde}`" if r2_tilde else ""))

        with col_img:
            overlay_img = draw_stage1_overlay(
                img,
                r1=r1,
                r1_tilde=r1_tilde,
                r2_tilde=r2_tilde,
                gt_bbox=gt_bbox,
                show_r1=show_r1,
                show_r1_tilde=show_r1_tilde,
                show_r2=show_r2,
                show_gt=show_gt,
            )
            st.image(overlay_img, caption=f"Ảnh toàn cục V₀ ({img.size[0]}×{img.size[1]} px) với định vị Focus Map", width="stretch")


def render_stage2_panel(rec: dict, img) -> None:
    """Stage 2: Foveated Crop + Mean Image Visual-CD Debiasing (Raw Prob − Mean Image = Surviving Answer/Tokens)."""
    diag = rec.get("diagnostics") or {}
    r1_tilde = diag.get("r1_tilde") or rec.get("pred_bbox")
    r2_tilde = diag.get("r2_tilde") or rec.get("secondary_bbox")
    mean_swatch, _ = make_mean_image_swatch(img)

    with st.container(border=True):
        st.subheader("Stage 2 · Foveated Views & Visual-CD Debiasing")
        st.caption(
            "Ghép `V₀ + V_crop` (giữ cả ngữ cảnh lẫn nét chữ nhỏ) rồi lấy **Xác suất từ ảnh (`Raw Hypotheses`)** trừ đối chứng **`Mean Image (I_∅)`** để xem đáp án/token nào thực sự bám ảnh và được giữ lại."
        )

        # Visual input comparison: Foveated Crop vs Mean Image I_empty
        if r2_tilde is not None:
            v1, v2, v3 = st.columns(3)
            crop1 = make_foveated_crop(img, r1_tilde, border_color=COLOR_R1_TILDE)
            crop2 = make_foveated_crop(img, r2_tilde, border_color=COLOR_R2)
            v1.image(crop1, caption=f"V_crop chính R̃₁ ({crop1.size[0]-8}×{crop1.size[1]-8})", width="stretch")
            v2.image(crop2, caption=f"V_crop₂ phụ R̃₂ ({crop2.size[0]-8}×{crop2.size[1]-8})", width="stretch")
            v3.image(mean_swatch, caption="Đối chứng mù Mean Image (I_∅)", width="stretch")
        else:
            v1, v2 = st.columns([1.25, 1.0])
            crop1 = make_foveated_crop(img, r1_tilde, border_color=COLOR_R1_TILDE)
            v1.image(crop1, caption=f"Vùng cắt foveated V_crop R̃₁ ({crop1.size[0]-8}×{crop1.size[1]-8} px)", width="stretch")
            v2.image(mean_swatch, caption="Đối chứng mù Mean Image (I_∅)", width="stretch")

        df_cd = compute_stage2_debias_data(rec)
        if not df_cd.empty:
            st.plotly_chart(make_visual_cd_chart(df_cd), width="stretch", config={"displayModeBar": False})

            # Concise surviving vs suppressed token/candidate summary
            surviving = df_cd[df_cd["is_winner"] | (df_cd["deb_pct"] >= 25.0)].sort_values(by="deb_pct", ascending=False)
            suppressed = df_cd[~df_cd.index.isin(surviving.index)].sort_values(by="deb_pct", ascending=False)

            surv_pills = " ".join(
                f"<span class='fp-pill fp-pill-green'>✓ {html.escape(r['cand'])} ({r['deb_pct']:.1f}%)</span>"
                for _, r in surviving.iterrows()
            )
            supp_pills = " ".join(
                f"<span class='fp-pill fp-pill-red'>✗ {html.escape(r['cand'])} ({r['deb_pct']:.1f}%)</span>"
                for _, r in suppressed.iterrows()
            )
            summary_html = f"<div style='margin:6px 0 8px 0;'><b>Giữ lại sau khử:</b> {surv_pills}"
            if supp_pills:
                summary_html += f" &nbsp;&nbsp;|&nbsp;&nbsp; <b>Bị triệt tiêu thiên kiến:</b> {supp_pills}"
            summary_html += "</div>"
            st.markdown(summary_html, unsafe_allow_html=True)
        else:
            st.info("Không có ứng viên trong pool ở bước này.")

        with st.expander("Xem chi tiết các giả thuyết thô từng góc nhìn (V₀ / V_crop / V₀+V_crop)", expanded=False):
            df_hyps = build_view_hypotheses_table(rec)
            if not df_hyps.empty:
                st.dataframe(df_hyps, width="stretch", hide_index=True)


def render_stage3_panel(rec: dict, img) -> None:
    """Stage 3: Zoom Confidence Check (Keep/Remove Zoom) → Final Output Consensus."""
    diag = rec.get("diagnostics") or {}
    r1_tilde = diag.get("r1_tilde") or rec.get("pred_bbox")
    gate_active = bool(rec.get("gate_active", False))
    delta_cf = float(rec.get("delta_cf_h0", 0.0))
    cands = list(rec.get("candidates") or [])
    mbr = list(diag.get("mbr_utilities") or rec.get("candidate_scores") or [1.0] * len(cands))
    pred = str(rec.get("pred_answer", ""))
    best_view = html.escape(str(rec.get("best_view_name", "V_0")))
    tok_lens = diag.get("token_lengths") or [5]
    h0_tok_len = int(tok_lens[0]) if tok_lens else 5

    with st.container(border=True):
        st.subheader("Stage 3 · Zoom Confidence Check & Output Consensus")
        st.caption(
            "Che vùng cắt `R̃₁` (`V₀ \\ R̃₁`) để kiểm tra xem độ tự tin của nháp `h₀` có sụt không (`Keep Zoom` hay `Remove Zoom`), sau đó chốt đáp án đồng thuận cuối cùng."
        )

        col_zoom, col_cons = st.columns([1.08, 1.0])

        with col_zoom:
            st.markdown("**1. Zoom Confidence Check (`Keep` / `Remove Zoom`)**")
            img_a, img_b = st.columns(2)
            img_a.image(img, caption="Ảnh gốc V₀", width="stretch")
            img_b.image(make_counterfactual_mask(img, r1_tilde), caption="Che ROI (V₀ \\ R̃₁)", width="stretch")

            st.plotly_chart(
                make_zoom_confidence_chart(delta_cf, gate_active, h0_tok_len=h0_tok_len),
                width="stretch",
                config={"displayModeBar": False},
            )

            if gate_active:
                st.success(
                    f"**✓ KEEP ZOOM (`Δ_CF = {delta_cf:+.2f} > 0`)** — Che vùng khoanh làm độ tự tin sụt rõ rệt. "
                    f"Vùng `R̃₁` chứa bằng chứng thật nên giữ nhánh ảnh phóng to!"
                )
            else:
                st.warning(
                    f"**✗ REMOVE ZOOM (`Δ_CF = {delta_cf:+.2f} ≤ 0`)** — Che vùng `R̃₁` không làm sụt tự tin. "
                    f"Tắt ảnh zoom và quay về dự đoán của ảnh toàn cục `V₀`."
                )

        with col_cons:
            st.markdown("**2. Output Consensus → Model trả lời gì?**")
            if cands:
                st.plotly_chart(
                    make_consensus_chart(cands, mbr, pred),
                    width="stretch",
                    config={"displayModeBar": False},
                )

            pred_esc = html.escape(pred if pred else "—")
            win_score = max(mbr) if mbr else 1.0
            for c_val, s_val in zip(cands, mbr):
                if c_val.strip().lower() == pred.strip().lower():
                    win_score = float(s_val)
                    break

            st.markdown(
                f"<div class='fp-badge-box fp-box-win' style='margin-top:8px;'>"
                f"<span class='fp-label'>🤖 Output Consensus · Model trả lời cuối cùng:</span><br>"
                f"<span class='fp-ans-fp' style='font-size:1.45rem;'>{pred_esc}</span>"
                f"<div style='margin-top:8px;'>"
                f"<span class='fp-pill fp-pill-green'>Điểm đồng thuận: {win_score:.2f}</span> "
                f"<span class='fp-pill fp-pill-blue'>Góc nhìn thắng: {best_view}</span>"
                f"</div></div>",
                unsafe_allow_html=True,
            )


def render_interactive_demo() -> None:
    """Entry function for Interactive Demo page."""
    st.title("FoveaProof — Interactive 3-Stage Demo")
    st.markdown(
        "Minh họa trực quan 3 bước suy luận (**Focus Map → Visual-CD Debiasing với Mean Image → Zoom Confidence Check & Output Consensus**) trên **ViTextVQA**."
    )

    by_key, df = load_predictions()
    if not by_key or df.empty:
        st.error("Không tìm thấy tệp dự đoán `predictions.jsonl`. Hãy kiểm tra biến môi trường `FOVEAPROOF_PREDICTIONS`.")
        return

    sample_key = _render_showcase_selector(df)
    rec = by_key.get(sample_key) or next(iter(by_key.values()))
    img, img_ok = load_sample_image(rec["image_name"])
    if not img_ok:
        st.warning(f"Không tìm thấy tệp ảnh `{rec['image_name']}` trong thư mục dữ liệu; đang hiển thị khung giữ chỗ.")

    _render_answer_banner(rec)
    render_stage1_panel(rec, img, key_prefix="s1", show_eval_metrics=True)
    render_stage2_panel(rec, img)
    render_stage3_panel(rec, img)
