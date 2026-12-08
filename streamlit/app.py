"""Entry point for multipage Streamlit application."""

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


from __future__ import annotations

import streamlit as st

from src.config import PROJECT_TITLE
from src.pages_ui import (
    inject_dark_css,
    render_demo_page,
    render_error_gallery_page,
    render_evaluation_page,
    render_overview_page,
)

st.set_page_config(
    page_title=PROJECT_TITLE,
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_dark_css()

pages = [
    st.Page(render_overview_page, title="Ikhtisar", url_path="ikhtisar", default=True),
    st.Page(render_evaluation_page, title="Evaluasi", url_path="evaluasi"),
    st.Page(render_demo_page, title="Demo", url_path="demo"),
    st.Page(render_error_gallery_page, title="Galeri Kesalahan", url_path="galeri-kesalahan"),
]

nav = st.navigation(pages)

with st.sidebar:
    st.markdown("### BANKING77 SSL")
    st.caption("Encoder beku `all-MiniLM-L6-v2` + Pseudo-Labeling Iteratif (5 & 10 label/intent)")

nav.run()
