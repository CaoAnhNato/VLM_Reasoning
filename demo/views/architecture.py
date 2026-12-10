"""Page 2: FoveaProof Method Architecture & Hyperparameters."""

from __future__ import annotations

import streamlit as st

from data_loader import FIGURES_DIR, LOCKED_HYPERPARAMS


def render_architecture_page() -> None:
    """Display CVPR overview architecture diagram, KV-Cache counterfactual scoring figure, and locked params."""
    st.title("FoveaProof — Method Architecture")
    st.markdown(
        "Tổng quan kiến trúc 3 giai đoạn chuẩn **CVPR / Tufte Visual Overview** và cơ chế chấm điểm phản thực **1-Pass KV-Cache + Teacher-Forcing**."
    )

    arch_path = FIGURES_DIR / "fig2_foveaproof_architecture.png"
    with st.container(border=True):
        st.subheader("1. Kiến trúc Tổng quan 3 Giai đoạn (`FoveaProof`)")
        if arch_path.exists():
            st.image(
                str(arch_path),
                caption="Hình 2: Quy trình FoveaProof gồm (a) Định vị Focus Map bảo toàn SDPA/FA2, (b) Cắt & ghép góc nhìn đa tỷ lệ khử thiên kiến Mean Image, (c) Kiểm chứng nhân quả & đồng thuận MBR.",
                width="stretch",
            )
        else:
            st.warning(f"Không tìm thấy ảnh kiến trúc tại `{arch_path}`.")

        s1, s2, s3 = st.columns(3)
        with s1:
            with st.container(border=True):
                st.markdown("**(a) Rel-Att Localization**")
                st.markdown(
                    "Hook vector `Q, K` sau RoPE ở 4 tầng giữa `[14, 16, 18, 20]`, lấy tỷ số tương đối `A_q ÷ A_gen` và làm mượt Gaussian `3×3` để triệt attention sink."
                )
        with s2:
            with st.container(border=True):
                st.markdown("**(b) Foveated Views & Visual-CD**")
                st.markdown(
                    "Mở rộng `R₁` thêm `60%` ngữ cảnh thành `R̃₁`, ghép đa góc nhìn `{V₀, V_crop, V₀+V_crop}` và trừ đối chứng `Mean Image` (`I_∅`) để khử đoán mò."
                )
        with s3:
            with st.container(border=True):
                st.markdown("**(c) Counterfactual Proof & MBR**")
                st.markdown(
                    "Che `R̃₁` thành `V₀ \\ R̃₁` để kiểm chứng sụt giảm tự tin qua `Zoom Confidence Check`, rồi tái xếp hạng đồng thuận bằng **Hybrid MBR**."
                )

    kv_path = FIGURES_DIR / "fig3_kv_cache_counterfactual_scoring.png"
    with st.container(border=True):
        st.subheader("2. Cơ chế Chấm điểm Phản thực 1 Lượt Forward (`KV-Cache + Teacher-Forcing`)")
        if kv_path.exists():
            st.image(
                str(kv_path),
                caption="Hình 3: Prefill một lần thu `Prefix KV-Cache` và `log P(tok₀)`, sau đó chấm song song toàn bộ chuỗi đích trong đúng 1 lượt forward thay vì giải mã lặp từng token.",
                width="stretch",
            )
        else:
            st.warning(f"Không tìm thấy ảnh KV-Cache tại `{kv_path}`.")

    with st.container(border=True):
        st.subheader("3. Bộ 4 Siêu tham số Khóa (Training-Free Generalization)")
        st.caption("Giữ cố định trên toàn bộ 1,222 câu hỏi ViTextVQA mà không tinh chỉnh theo tập kiểm thử.")
        cols = st.columns(4)
        for col, (val, title, desc) in zip(cols, LOCKED_HYPERPARAMS):
            with col:
                st.metric(title, val, border=True)
                st.caption(desc)
