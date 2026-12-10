"""Page 3: Benchmark Analytics on ViTextVQA (FULL_1222)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from data_loader import BENCHMARK_TABLE, SPLIT_TABLE, load_predictions
from visuals import make_benchmark_plotly


def render_analytics_page() -> None:
    """Display verified 14-row comparison, split consistency, and live diagnostics from predictions.jsonl."""
    st.title("FoveaProof — Benchmark Analytics (ViTextVQA)")
    st.markdown(
        "Đánh giá chuẩn hóa trên toàn bộ **400 ảnh / 1,222 câu hỏi** ViTextVQA với thước đo **`verified_all_answers`** (Colab L4 `bf16`, VRAM đỉnh **2.37–2.68 GB**)."
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Token F1 (FULL_1222)", "73.50%", delta="+3.31% vs V₀", border=True)
    k2.metric("Exact Match", "51.64%", delta="+4.17% vs V₀", border=True)
    k3.metric("ANLS", "68.12%", delta="+2.13% vs V₀", border=True)
    k4.metric("Peak VRAM (L4 bf16)", "2.37–2.68 GB", delta="Training-Free 1B", delta_color="off", border=True)

    with st.container(border=True):
        hdr_l, hdr_r = st.columns([2.2, 1.0])
        with hdr_l:
            st.subheader("1. So sánh với 7 Mô hình (1B–8B) & 6 Mốc Cùng nền Vintern-1B-v3_5")
        with hdr_r:
            metric_mode = st.segmented_control(
                "Cặp thước đo",
                options=["F1 & Composite", "EM & ANLS"],
                default="F1 & Composite",
                label_visibility="collapsed",
            )
        fig_bench = make_benchmark_plotly(BENCHMARK_TABLE, mode=metric_mode or "F1 & Composite")
        st.plotly_chart(fig_bench, width="stretch", config={"displayModeBar": False})

        with st.expander("Xem bảng số liệu chi tiết 14 mô hình / phương pháp", expanded=False):
            df_b = pd.DataFrame(BENCHMARK_TABLE).rename(
                columns={
                    "method": "Mô hình / Phương pháp",
                    "group": "Nhóm",
                    "f1": "Token F1 (%)",
                    "sub": "Substring (%)",
                    "comp": "Composite (%)",
                    "em": "Exact Match (%)",
                    "anls": "ANLS (%)",
                    "vqa": "VQA Acc (%)",
                }
            )
            st.dataframe(df_b, width="stretch", hide_index=True)

    col_split, col_diag = st.columns([1.35, 1.0])
    with col_split:
        with st.container(border=True):
            st.subheader("2. Độ ổn định theo Phân tập & Trần 1B `Pool Oracle`")
            df_split = pd.DataFrame(SPLIT_TABLE).rename(
                columns={
                    "split": "Phân tập đánh giá",
                    "n": "N",
                    "v0_f1": "V₀ F1 (%)",
                    "v0_sub": "V₀ Sub (%)",
                    "fp_f1": "FoveaProof F1 (%)",
                    "fp_sub": "FoveaProof Sub (%)",
                    "fp_em": "FoveaProof EM (%)",
                    "fp_anls": "FoveaProof ANLS (%)",
                    "oracle_f1": "Oracle F1 (%)",
                    "oracle_sub": "Oracle Sub (%)",
                }
            )
            st.dataframe(df_split, width="stretch", hide_index=True)
            st.caption(
                "Tập `UNSEEN_340` (1,026 câu ngoài tune) giữ vững **72.90% F1 / 51.27% EM**, sát sao phân tập tổng hợp và không có dấu hiệu quá khớp."
            )

    with col_diag:
        with st.container(border=True):
            st.subheader("3. Chẩn đoán Trực tiếp từ `predictions.jsonl`")
            _, df_live = load_predictions()
            if not df_live.empty:
                n_total = len(df_live)
                gate_pct = df_live["gate_active"].mean() * 100.0
                sec_pct = df_live["has_secondary"].mean() * 100.0
                mean_rec = df_live["recall"].mean() * 100.0
                hit05 = (df_live["recall"] >= 0.5).mean() * 100.0
                mean_lat = df_live["total_s"].mean()
                fix_cnt = int(df_live["improved_over_h0"].sum())

                d1, d2 = st.columns(2)
                d1.metric("Gate Active (`Gate = 1`)", f"{gate_pct:.2f}%", delta=f"{int(df_live['gate_active'].sum())}/{n_total} câu", border=True)
                d2.metric("Secondary Region (`R̃₂`)", f"{sec_pct:.2f}%", delta=f"{int(df_live['has_secondary'].sum())}/{n_total} câu", border=True)
                d3, d4 = st.columns(2)
                d3.metric("Mean ROI Recall", f"{mean_rec:.2f}%", delta=f"Hit@0.5: {hit05:.2f}%", border=True)
                d4.metric("FoveaProof sửa đúng h₀", f"{fix_cnt} câu", delta=f"Latency TB: {mean_lat:.2f}s/câu", delta_color="off", border=True)

                view_counts = df_live["best_view_name"].value_counts().rename_axis("Góc nhìn thắng").reset_index(name="Số câu")
                st.dataframe(view_counts, width="stretch", hide_index=True)
            else:
                st.info("Chưa nạp được dữ liệu live `predictions.jsonl`.")
