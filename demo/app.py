"""Main entry point for the FoveaProof Interactive Streamlit Demo."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

DEMO_DIR = Path(__file__).resolve().parent
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

from model_runtime import get_preloaded_runtime
from views.analytics import render_analytics_page
from views.architecture import render_architecture_page
from views.interactive_demo import render_interactive_demo
from views.sandbox import render_sandbox_page

st.set_page_config(
    page_title="FoveaProof · ViTextVQA Demo",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.block-container {
    padding-top: 1.35rem;
    padding-bottom: 2.2rem;
}
.fp-badge-box {
    border-radius: 10px;
    padding: 12px 14px;
    border: 1px solid #CBD5E1;
    line-height: 1.45;
}
.fp-box-neutral {
    background-color: #F8FAFC;
    border-left: 4px solid #64748B;
}
.fp-box-win {
    background-color: #ECFDF5;
    border: 1px solid #A7F3D0;
    border-left: 5px solid #267358;
}
.fp-box-blue {
    background-color: #EFF6FF;
    border: 1px solid #BFDBFE;
    border-left: 5px solid #2E6295;
}
.fp-label {
    font-size: 0.78rem;
    font-weight: 600;
    color: #475569;
    text-transform: uppercase;
    letter-spacing: 0.03em;
}
.fp-ans-v0 {
    font-size: 1.15rem;
    font-weight: 600;
    color: #334155;
}
.fp-ans-fp {
    font-size: 1.28rem;
    font-weight: 700;
    color: #0F172A;
}
.fp-pill {
    display: inline-block;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
}
.fp-pill-blue {
    background-color: #E0EFFE;
    color: #1E4E79;
}
.fp-pill-green {
    background-color: #D1FAE5;
    color: #1B5E47;
}
.fp-pill-amber {
    background-color: #FEF3C7;
    color: #92400E;
}
.fp-pill-red {
    background-color: #FEE2E2;
    color: #991B1B;
}
.fp-gpu-card {
    background-color: #ECFDF5;
    border: 1px solid #A7F3D0;
    border-radius: 8px;
    padding: 10px 12px;
    font-size: 0.83rem;
    color: #064E3B;
}
.fp-gpu-warn {
    background-color: #FEF3C7;
    border: 1px solid #FDE68A;
    border-radius: 8px;
    padding: 10px 12px;
    font-size: 0.83rem;
    color: #78350F;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Pre-load & warm up Vintern-1B-v3_5 onto the local GPU on app startup
runtime = get_preloaded_runtime()

pages = [
    st.Page(render_interactive_demo, title="Interactive Demo", icon=":material/biotech:", url_path="interactive-demo", default=True),
    st.Page(render_architecture_page, title="Method Architecture", icon=":material/account_tree:", url_path="method-architecture"),
    st.Page(render_analytics_page, title="Benchmark Analytics", icon=":material/bar_chart:", url_path="benchmark-analytics"),
    st.Page(render_sandbox_page, title="Live GPU Demo & Sandbox", icon=":material/bolt:", url_path="custom-sandbox"),
]

nav = st.navigation(pages, position="sidebar", expanded=True)

with st.sidebar:
    st.markdown("---")
    st.markdown("**Trạng thái GPU Runtime**")
    if runtime.get("ready"):
        st.markdown(
            f"<div class='fp-gpu-card'>"
            f"<strong>🟢 GPU Ready (Pre-loaded)</strong><br>"
            f"{runtime['device_name']}<br>"
            f"Model: <code>Vintern-1B-v3_5</code> ({runtime['dtype']})<br>"
            f"VRAM: <b>{runtime['vram_gb']:.2f} GB</b> · {runtime['attn_impl'].upper()}<br>"
            f"Load {runtime['load_s']:.1f}s · Warm-up {runtime['warmup_s']:.1f}s"
            f"</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"<div class='fp-gpu-warn'>"
            f"<strong>🟠 Chế độ xem mẫu tĩnh</strong><br>"
            f"{runtime.get('error', 'Chưa nạp model lên GPU.')}"
            f"</div>",
            unsafe_allow_html=True,
        )
    st.markdown("---")
    st.markdown("**FoveaProof · ViTextVQA**")
    st.caption("Kết quả `FULL_1222`: **73.50% F1** · **51.64% EM**")

nav.run()
