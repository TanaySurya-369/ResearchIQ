"""
ResearchIQ - UI Rendering & Component Helpers

Fixes raw HTML display issues in Streamlit by stripping line-level code block indentation
and providing clean, pre-styled, visual UI components.
"""

import html as html_lib
import re
import textwrap
from typing import Dict, List, Optional
import streamlit as st


def clean_html_string(content: str) -> str:
    """
    Remove all leading and trailing whitespace from each line in an HTML string.
    This guarantees that CommonMark/Streamlit will NEVER parse indented HTML lines
    as Markdown code blocks (which require 4+ leading spaces).
    """
    if not isinstance(content, str):
        return ""

    lines = content.splitlines()
    clean_lines = [line.strip() for line in lines if line.strip()]
    return "\n".join(clean_lines)


def render_html(content: str) -> None:
    """
    Render intended UI HTML visually.
    Strips leading line indentation to guarantee HTML source code is never displayed as text.
    """
    if not content:
        return

    cleaned = clean_html_string(content)
    if not cleaned:
        return

    # Strip triple backtick fences if accidentally passed
    if cleaned.startswith("```") and cleaned.endswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 3:
            cleaned = "\n".join(lines[1:-1]).strip()
            cleaned = clean_html_string(cleaned)

    st.markdown(cleaned, unsafe_allow_html=True)


def render_markdown_text(content: str) -> None:
    """
    Render AI-generated markdown safely without letting raw HTML escape into the UI.
    """
    if content is None:
        return

    text = str(content).strip()
    if not text:
        return

    # Strip accidental wrapping backticks
    if text.startswith("```") and text.endswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3:
            text = "\n".join(lines[1:-1]).strip()

    # Escape raw HTML tags in generated content if they are not intentional code snippets
    forbidden_html = re.compile(
        r"</?(?:div|span|style|script|html|body|head|svg|canvas|iframe|button)\b",
        flags=re.IGNORECASE,
    )

    if forbidden_html.search(text):
        text = html_lib.escape(text)

    st.markdown(text, unsafe_allow_html=False)


def inject_custom_css() -> None:
    """
    Inject global glassmorphic dark-mode CSS stylesheet for ResearchIQ.
    """
    css = """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 15% 10%, rgba(99, 102, 241, 0.12), transparent 30%),
            radial-gradient(circle at 85% 20%, rgba(14, 165, 233, 0.10), transparent 25%),
            #090b10;
        color: #f8fafc;
    }

    header[data-testid="stHeader"] {
        background: transparent !important;
    }

    .main {
        padding-top: 1rem;
    }

    /* Hero header */
    .rq-hero {
        padding: 1rem 0 1.5rem 0;
        border-bottom: 1px solid rgba(148, 163, 184, 0.1);
        margin-bottom: 1.5rem;
    }

    .rq-brand-row {
        display: flex;
        align-items: center;
        gap: 16px;
    }

    .rq-brand-icon {
        width: 54px;
        height: 54px;
        border-radius: 16px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 28px;
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.95), rgba(14, 165, 233, 0.95));
        box-shadow: 0 10px 30px rgba(79, 70, 229, 0.3);
    }

    .rq-brand-title {
        font-size: 2.4rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0;
        background: linear-gradient(135deg, #ffffff 40%, #cbd5e1 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .rq-brand-subtitle {
        margin-top: 2px;
        color: #94a3b8;
        font-size: 0.95rem;
        font-weight: 500;
    }

    /* Status Pills */
    .rq-status-row {
        display: flex;
        flex-wrap: wrap;
        gap: 12px;
        margin-bottom: 1.5rem;
    }

    .rq-status-pill {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 6px 14px;
        border-radius: 999px;
        background: rgba(34, 197, 94, 0.1);
        border: 1px solid rgba(34, 197, 94, 0.25);
        color: #86efac;
        font-size: 0.82rem;
        font-weight: 600;
    }

    .rq-status-pill-info {
        background: rgba(59, 130, 246, 0.1);
        border: 1px solid rgba(59, 130, 246, 0.25);
        color: #93c5fd;
    }

    .rq-status-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #22c55e;
        box-shadow: 0 0 8px rgba(34, 197, 94, 0.6);
    }

    .rq-status-dot-blue {
        background: #3b82f6;
        box-shadow: 0 0 8px rgba(59, 130, 246, 0.6);
    }

    /* Glass Cards */
    .rq-card {
        border: 1px solid rgba(148, 163, 184, 0.12);
        background: rgba(15, 23, 42, 0.75);
        border-radius: 18px;
        padding: 1.25rem;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
        backdrop-filter: blur(16px);
        margin-bottom: 1.2rem;
    }

    .rq-card-title {
        color: #f8fafc;
        font-size: 1.1rem;
        font-weight: 700;
        margin-bottom: 6px;
    }

    .rq-card-subtitle {
        color: #94a3b8;
        font-size: 0.88rem;
        line-height: 1.5;
    }

    /* Metric Cards */
    .rq-metric-card {
        padding: 1rem;
        border-radius: 14px;
        background: rgba(15, 23, 42, 0.6);
        border: 1px solid rgba(148, 163, 184, 0.12);
        text-align: center;
    }

    .rq-metric-val {
        font-size: 1.6rem;
        font-weight: 800;
        color: #38bdf8;
    }

    .rq-metric-lbl {
        margin-top: 4px;
        color: #94a3b8;
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    /* Evidence & Source Badges */
    .rq-source-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 8px 14px;
        border-radius: 10px;
        background: rgba(30, 41, 59, 0.8);
        border: 1px solid rgba(148, 163, 184, 0.15);
        color: #cbd5e1;
        font-size: 0.85rem;
        font-weight: 500;
        margin-right: 8px;
        margin-bottom: 8px;
    }

    /* Pipeline Step */
    .rq-pipeline-step {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 8px 0;
        color: #cbd5e1;
        font-size: 0.86rem;
    }

    .rq-pipeline-check {
        width: 20px;
        height: 20px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        background: rgba(34, 197, 94, 0.15);
        border: 1px solid rgba(34, 197, 94, 0.3);
        color: #4ade80;
        font-size: 11px;
        font-weight: bold;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background: #0b0e14 !important;
        border-right: 1px solid rgba(148, 163, 184, 0.08);
    }

    hr {
        border-color: rgba(148, 163, 184, 0.12) !important;
    }
    </style>
    """
    render_html(css)


def render_hero(title: str, subtitle: str, icon: str = "🔬") -> None:
    """Render application hero banner."""
    html_str = f"""
    <div class="rq-hero">
        <div class="rq-brand-row">
            <div class="rq-brand-icon">{icon}</div>
            <div>
                <div class="rq-brand-title">{html_lib.escape(title)}</div>
                <div class="rq-brand-subtitle">{html_lib.escape(subtitle)}</div>
            </div>
        </div>
    </div>
    """
    render_html(html_str)


def render_landing_banner() -> None:
    """Render Empty / Upload-First Landing Page card."""
    html_str = """
    <div class="rq-card" style="text-align: center; padding: 2.5rem 1.5rem; margin-bottom: 2rem;">
        <div style="font-size: 3.5rem; margin-bottom: 12px;">🔬</div>
        <div class="rq-card-title" style="font-size: 1.8rem; margin-bottom: 8px;">
            Welcome to ResearchIQ
        </div>
        <div class="rq-card-subtitle" style="font-size: 1.05rem; max-width: 680px; margin: 0 auto 1.5rem auto;">
            Transform research papers into an intelligent, searchable knowledge base.
            Upload your paper below or select from your Research Library to interrogate it using grounded AI and semantic retrieval.
        </div>
        <div style="display: flex; flex-wrap: wrap; justify-content: center; gap: 20px; color: #94a3b8; font-size: 0.88rem; font-weight: 500;">
            <div>🔐 Local Vector Storage</div>
            <div>🧠 Gemini-Powered Intelligence</div>
            <div>🔎 Evidence-Grounded Answers</div>
        </div>
    </div>
    """
    render_html(html_str)


def render_status_bar(
    gemini_connected: bool,
    active_doc_name: Optional[str],
    chunk_count: int,
) -> None:
    """Render top status indicator bar."""
    gemini_status = '<span class="rq-status-pill"><span class="rq-status-dot"></span>Gemini AI Connected</span>' if gemini_connected else '<span class="rq-status-pill" style="color:#f87171; border-color:#f87171;"><span class="rq-status-dot" style="background:#ef4444;"></span>API Key Missing</span>'

    if active_doc_name:
        doc_status = f'<span class="rq-status-pill rq-status-pill-info"><span class="rq-status-dot rq-status-dot-blue"></span>Active: {html_lib.escape(active_doc_name)} ({chunk_count} Chunks)</span>'
    else:
        doc_status = '<span class="rq-status-pill rq-status-pill-info"><span class="rq-status-dot rq-status-dot-blue"></span>No Document Active</span>'

    html_str = f"""
    <div class="rq-status-row">
        {gemini_status}
        {doc_status}
    </div>
    """
    render_html(html_str)


def render_metric_cards(
    page_count: int,
    chunk_count: int,
    dimensions: int,
    model_name: str,
) -> None:
    """Render 4-column metric grid."""
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        render_html(f"""
        <div class="rq-metric-card">
            <div class="rq-metric-val">{page_count}</div>
            <div class="rq-metric-lbl">Total Pages</div>
        </div>
        """)

    with col2:
        render_html(f"""
        <div class="rq-metric-card">
            <div class="rq-metric-val">{chunk_count}</div>
            <div class="rq-metric-lbl">Vector Chunks</div>
        </div>
        """)

    with col3:
        render_html(f"""
        <div class="rq-metric-card">
            <div class="rq-metric-val">{dimensions or "—"}</div>
            <div class="rq-metric-lbl">Vector Dimensions</div>
        </div>
        """)

    with col4:
        render_html(f"""
        <div class="rq-metric-card">
            <div class="rq-metric-val" style="font-size:1.1rem; padding-top:6px;">{html_lib.escape(model_name)}</div>
            <div class="rq-metric-lbl">AI Reasoning</div>
        </div>
        """)


def render_section_header(title: str, subtitle: str, icon: str = "💡") -> None:
    """Render styled section header card."""
    html_str = f"""
    <div style="display: flex; align-items: center; gap: 12px; margin-top: 1rem; margin-bottom: 0.8rem;">
        <div style="width: 40px; height: 40px; border-radius: 12px; background: rgba(99, 102, 241, 0.15); border: 1px solid rgba(99, 102, 241, 0.25); display: flex; align-items: center; justify-content: center; font-size: 20px;">
            {icon}
        </div>
        <div>
            <div class="rq-card-title" style="margin-bottom:0;">{html_lib.escape(title)}</div>
            <div class="rq-card-subtitle">{html_lib.escape(subtitle)}</div>
        </div>
    </div>
    """
    render_html(html_str)


def render_source_badge(doc_name: str, page_number: int) -> None:
    """Render individual source page badge."""
    html_str = f"""
    <div class="rq-source-badge">
        📄 {html_lib.escape(doc_name)} &nbsp;•&nbsp; Page {page_number}
    </div>
    """
    render_html(html_str)
