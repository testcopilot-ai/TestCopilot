"""Tests for convert_pep440_to_semver function."""

import re
from unittest import TestCase


class TestConvertPep440ToSemver(TestCase):
    """Test the convert_pep440_to_semver function."""

    def setUp(self):
        """Set up the function to test."""
        from util import convert_pep440_to_semver
        self.convert = convert_pep440_to_semver

    def test_dev_suffix_returns_unchanged(self):
        """Test that 'dev' suffix is returned unchanged."""
        result = self.convert("4.0.0.dev1")
        self.assertEqual(result, "4.0.0.dev1")

    def test_post_release_suffix_returns_unchanged(self):
        """Test that post-release suffix is returned unchanged."""
        result = self.convert("4.0.0.post1")
        self.assertEqual(result, "4.0.0.post1")

    def test_local_version_segment_returns_unchanged(self):
        """Test that local version segment is returned unchanged."""
        result = self.convert("4.0.0+local.1")
        self.assertEqual(result, "4.0.0+local.1")

    def test_dev_and_pre_release_combined_returns_unchanged(self):
        """Test that combined dev and pre-release format is returned unchanged."""
        result = self.convert("4.0.0.dev2a1")
        self.assertEqual(result, "4.0.0.dev2a1")

    def test_uppercase_pre_release_returns_unchanged(self):
        """Test that uppercase pre-release identifier is returned unchanged."""
        result = self.convert("4.0.0A1")
        self.assertEqual(result, "4.0.0A1")

    def test_multi_digit_pre_release_converts_correctly(self):
        """Test that multi-digit pre-release number is converted correctly."""
        result = self.convert("4.0.0rc10")
        self.assertEqual(result, "4.0.0-rc.10")

    def test_semver_format_returns_unchanged(self):
        """Test that already SemVer format is returned unchanged."""
        result = self.convert("4.0.0-alpha.1")
        self.assertEqual(result, "4.0.0-alpha.1")