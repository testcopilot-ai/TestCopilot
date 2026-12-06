"""Tests for _extract_whats_changed_section utility function."""

import unittest
from sqlfluff.util import _extract_whats_changed_section


class TestExtractWhatsChangedSection(unittest.TestCase):
    """Test the _extract_whats_changed_section function."""

    def test_standard_apostrophe(self):
        """Test with standard apostrophe in heading."""
        body = "## What's Changed\nSome content here"
        result = _extract_whats_changed_section(body)
        self.assertEqual(result, "## What's Changed\nSome content here")

    def test_curly_apostrophe(self):
        """Test with curly/right single quotation mark apostrophe."""
        body = "## What\u2019s Changed\nSome content here"
        result = _extract_whats_changed_section(body)
        self.assertEqual(result, "## What\u2019s Changed\nSome content here")

    def test_modifier_letter_apostrophe(self):
        """Test with modifier letter apostrophe (U+02BC) which should be matched."""
        body = "## What\u02bcs Changed\nSome content here"
        result = _extract_whats_changed_section(body)
        self.assertEqual(result, "## What\u02bcs Changed\nSome content here")

    def test_no_heading(self):
        """Test when no heading is present."""
        body = "Some random content without heading"
        result = _extract_whats_changed_section(body)
        self.assertEqual(result, body)

    def test_extra_whitespace(self):
        """Test with extra whitespace in heading."""
        body = "##  What's Changed\nSome content here"
        result = _extract_whats_changed_section(body)
        # Should not match and return entire body
        self.assertEqual(result, body)

    def test_heading_at_start(self):
        """Test when heading is at the very beginning."""
        body = "## What's Changed\nSome content here"
        result = _extract_whats_changed_section(body)
        self.assertEqual(result, body)

    def test_multiple_headings(self):
        """Test with multiple occurrences of the heading."""
        body = "## What's Changed\nFirst section\n## What's Changed\nSecond section"
        result = _extract_whats_changed_section(body)
        # Should return from the first occurrence
        self.assertEqual(result, body)

    def test_heading_with_content_before(self):
        """Test when there is content before the heading."""
        body = "Some intro\n## What's Changed\nMain content"
        result = _extract_whats_changed_section(body)
        self.assertEqual(result, "## What's Changed\nMain content")

    def test_empty_body(self):
        """Test with empty body."""
        body = ""
        result = _extract_whats_changed_section(body)
        self.assertEqual(result, "")

    def test_heading_with_newlines(self):
        """Test heading with multiple newlines."""
        body = "\n\n## What's Changed\n\nContent"
        result = _extract_whats_changed_section(body)
        self.assertEqual(result, "## What's Changed\n\nContent")