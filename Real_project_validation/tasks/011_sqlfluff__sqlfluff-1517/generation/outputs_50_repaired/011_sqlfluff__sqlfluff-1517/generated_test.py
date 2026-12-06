"""Tests for convert_pep440_to_semver function."""

import re
from unittest import TestCase


class TestConvertPep440ToSemver(TestCase):
    """Test the convert_pep440_to_semver function."""

    def setUp(self):
        """Set up the function to test."""
        from sqlfluff.core.util import convert_pep440_to_semver
        self.convert = convert_pep440_to_semver

    def test_release_candidate(self):
        """Test conversion of release candidate version."""
        result = self.convert("4.0.0rc3")
        self.assertEqual(result, "4.0.0-rc.3")

    def test_alpha_release(self):
        """Test conversion of alpha version."""
        result = self.convert("4.0.0a1")
        self.assertEqual(result, "4.0.0-alpha.1")

    def test_beta_release(self):
        """Test conversion of beta version."""
        result = self.convert("4.0.0b2")
        self.assertEqual(result, "4.0.0-beta.2")

    def test_stable_version(self):
        """Test that stable versions pass through unchanged."""
        result = self.convert("4.0.0")
        self.assertEqual(result, "4.0.0")

    def test_invalid_version(self):
        """Test that invalid version strings pass through unchanged."""
        result = self.convert("invalid_version")
        self.assertEqual(result, "invalid_version")

    def test_short_version(self):
        """Test that short version strings pass through unchanged."""
        result = self.convert("1.0")
        self.assertEqual(result, "1.0")

    def test_unknown_prerelease_identifier(self):
        """Test conversion with unknown pre-release identifier."""
        result = self.convert("4.0.0dev1")
        self.assertEqual(result, "4.0.0-dev.1")

    def test_multi_digit_prerelease_number(self):
        """Test conversion with multi-digit pre-release number."""
        result = self.convert("4.0.0rc10")
        self.assertEqual(result, "4.0.0-rc.10")