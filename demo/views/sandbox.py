"""Page 4: Live GPU Inference Demo & Interactive ROI / Mask Sandbox."""

from __future__ import annotations

import html
import streamlit as st
from PIL import Image

from data_loader import load_sample_image
from model_runtime import get_preloaded_runtime, run_live_foveaproof
from views.interactive_demo import (
    render_stage1_panel,
    render_stage2_panel,
    render_stage3_panel,
)
from visuals import (
    COLOR_R1_TILDE,
    compute_padded_box_from_pct,
    draw_stage1_overlay,
    make_counterfactual_mask,
    make_foveated_crop,
)


def render_sandbox_page() -> None:
    """Run live FoveaProof on any uploaded photo using the pre-loaded GPU model, or preview ROI/masking."""
    st.title("FoveaProof — Live GPU Demo & Sandbox")
    st.markdown(
        "Chạy trực tiếp pipeline **FoveaProof** trên GPU (`Vintern-1B-v3_5` đã nạp sẵn khi khởi động) với bất kỳ ảnh & câu hỏi tiếng Việt nào, "
        "hoặc thử kéo tọa độ ROI để xem cơ chế `V_crop` + `Mean RGB`."
    )

    runtime = get_preloaded_runtime()
    if runtime.get("ready"):
        st.success(
            f"**🟢 GPU Pre-loaded & Warmed Up:** `{runtime['device_name']}` · "
            f"`{runtime['model_name']}` (`{runtime['dtype']}`, `{runtime['attn_impl'].upper()}`) · "
            f"VRAM đang giữ: **{runtime['vram_gb']:.2f} GB**"
        )
    else:
        st.warning(
            f"**🟠 GPU chưa sẵn sàng ({runtime.get('error', 'CPU fallback')})** — "
            f"Bạn vẫn có thể xem trước mô phỏng cắt ROI `V_crop` và che phản thực `V₀ \\ R̃₁`."
        )

    col_cfg, col_vis = st.columns([1.0, 1.85])
    with col_cfg:
        with st.container(border=True):
            st.subheader("Đầu vào thử nghiệm")
            uploaded = st.file_uploader("Tải ảnh cảnh đường phố / biển hiệu (JPG, PNG, WEBP)", type=["jpg", "jpeg", "png", "webp"])
            question = st.text_input(
                "Câu hỏi tiếng Việt",
                value="bên trái tiệm karaoke là nơi tên là gì ?",
            )
            run_disabled = not bool(runtime.get("ready"))
            run_clicked = st.button(
                "🚀 Chạy FoveaProof trực tiếp trên GPU",
                type="primary",
                disabled=run_disabled,
                width="stretch",
            )

            with st.expander("Thử kéo tọa độ ROI thủ công (Preview `p_ctx`)", expanded=False):
                x_range = st.slider("Phạm vi ngang X₁ → X₂ (%)", min_value=0, max_value=100, value=(24, 62), step=1)
                y_range = st.slider("Phạm vi dọc Y₁ → Y₂ (%)", min_value=0, max_value=100, value=(28, 56), step=1)
                p_ctx = st.slider("Hệ số đệm ngữ cảnh p_ctx", min_value=0.0, max_value=1.2, value=0.60, step=0.05)

    if uploaded is not None:
        img = Image.open(uploaded).convert("RGB")
        source_name = uploaded.name
    else:
        img, _ = load_sample_image("3628.jpg")
        source_name = "Mẫu mặc định: 3628.jpg (Bánh đa cá rô đồng)"

    w, h = img.size
    r1, r1_tilde = compute_padded_box_from_pct(w, h, x_range[0], y_range[0], x_range[1], y_range[1], p_ctx)

    with col_vis:
        with st.container(border=True):
            st.markdown(f"**Câu hỏi:** `{question}` · **Ảnh:** `{source_name}` (`{w}×{h} px`)")
            v1, v2, v3 = st.columns(3)
            with v1:
                st.image(draw_stage1_overlay(img, r1=r1, r1_tilde=r1_tilde, show_r1=True, show_r1_tilde=True, show_r2=False), caption="1. Preview V₀ + R₁ / R̃₁", width="stretch")
            with v2:
                crop = make_foveated_crop(img, r1_tilde, border_color=COLOR_R1_TILDE)
                st.image(crop, caption=f"2. Preview V_crop ({crop.size[0]-8}×{crop.size[1]-8})", width="stretch")
            with v3:
                st.image(make_counterfactual_mask(img, r1_tilde), caption="3. Preview che ROI (Mean RGB)", width="stretch")

    if run_clicked:
        with st.spinner("Đang chạy FoveaProof trên GPU (Focus Map → Visual-CD → Zoom Check)..."):
            live_rec = run_live_foveaproof(runtime, img, question)
            st.session_state["live_gpu_result"] = (live_rec, img, source_name)

    live_bundle = st.session_state.get("live_gpu_result")
    if live_bundle is not None:
        live_rec, live_img, live_src = live_bundle
        diag = live_rec.get("diagnostics") or {}
        h0 = html.escape(str(diag.get("h_0", "—")))
        pred = html.escape(str(live_rec.get("pred_answer", "")))
        t_tot = float((live_rec.get("timing") or {}).get("total_s", 0.0))

        with st.container(border=True):
            st.markdown(f"### Kết quả chạy thực tế trên GPU (`{html.escape(live_src)}` · {t_tot:.2f}s)")
            a1, a2 = st.columns(2)
            a1.markdown(
                f"<div class='fp-badge-box fp-box-neutral'><span class='fp-label'>Nháp V₀ (h₀):</span><br><span class='fp-ans-v0'>{h0}</span></div>",
                unsafe_allow_html=True,
            )
            a2.markdown(
                f"<div class='fp-badge-box fp-box-win'><span class='fp-label'>FoveaProof trả lời:</span><br><span class='fp-ans-fp'>{pred}</span></div>",
                unsafe_allow_html=True,
            )

        render_stage1_panel(live_rec, live_img, key_prefix="live", show_eval_metrics=False)
        render_stage2_panel(live_rec, live_img)
        render_stage3_panel(live_rec, live_img)
