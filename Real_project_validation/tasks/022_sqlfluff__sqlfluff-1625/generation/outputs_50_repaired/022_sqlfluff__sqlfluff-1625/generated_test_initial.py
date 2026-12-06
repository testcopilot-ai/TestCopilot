"""Tests for the _extract_whats_changed_section utility function."""

from sqlfluff.util import _extract_whats_changed_section


class TestExtractWhatsChangedSection:
    """Test the _extract_whats_changed_section function."""

    def test_standard_apostrophe(self):
        """Test with standard apostrophe heading."""
        body = "## Highlights\nSome highlights\n## What's Changed\nSome changes"
        result = _extract_whats_changed_section(body)
        assert result == "## What's Changed\nSome changes"

    def test_curly_apostrophe(self):
        """Test with curly apostrophe heading."""
        body = "## Highlights\nSome highlights\n## What\u2019s Changed\nSome changes"
        result = _extract_whats_changed_section(body)
        assert result == "## What\u2019s Changed\nSome changes"

    def test_no_matching_heading(self):
        """Test when no matching heading is present."""
        body = "## Highlights\nSome highlights\n## Other Section\nSome content"
        result = _extract_whats_changed_section(body)
        assert result == body

    def test_heading_at_start(self):
        """Test when heading is at the beginning of the string."""
        body = "## What's Changed\nSome changes"
        result = _extract_whats_changed_section(body)
        assert result == body

    def test_multiple_headings(self):
        """Test when heading appears multiple times."""
        body = "## What's Changed\nFirst section\n## What's Changed\nSecond section"
        result = _extract_whats_changed_section(body)
        assert result == "## What's Changed\nFirst section\n## What's Changed\nSecond section"

    def test_heading_after_initial_text(self):
        """Test when heading appears after some initial text."""
        body = "Some intro text\n## What's Changed\nActual changes"
        result = _extract_whats_changed_section(body)
        assert result == "## What's Changed\nActual changes"

    def test_empty_string(self):
        """Test with empty string input."""
        result = _extract_whats_changed_section("")
        assert result == ""

    def test_case_sensitive(self):
        """Test that the function is case-sensitive."""
        body = "## what's changed\nSome changes"
        result = _extract_whats_changed_section(body)
        assert result == body