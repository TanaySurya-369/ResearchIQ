"""
Unit tests for UI rendering and HTML sanitization helpers in src/utils/ui.py
"""

from src.utils.ui import clean_html_string


def test_clean_html_string_strips_indentation():
    """Verify that clean_html_string removes 4+ leading spaces from every line."""
    raw_html = """
        <div class="brand-row">
            <div class="brand-icon">
                🔬
            </div>
            <div>
                <div class="brand-title">ResearchIQ</div>
            </div>
        </div>
    """
    cleaned = clean_html_string(raw_html)

    for line in cleaned.splitlines():
        assert not line.startswith("    "), f"Line retains 4-space code-block indentation: '{line}'"
        assert not line.startswith("\t"), f"Line retains tab code-block indentation: '{line}'"

    assert "<div class=\"brand-row\">" in cleaned
    assert "🔬" in cleaned
    assert "<div class=\"brand-title\">ResearchIQ</div>" in cleaned


def test_clean_html_string_empty():
    """Verify clean_html_string handles empty inputs safely."""
    assert clean_html_string("") == ""
    assert clean_html_string(None) == ""
    assert clean_html_string("   \n   \n") == ""
