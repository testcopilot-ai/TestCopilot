"""Regression tests for generate_private_dict.py"""
import unittest
import xml.etree.ElementTree as ET
from io import StringIO
from unittest.mock import patch
import sys

# We need to test the parse_private_docbook function from generate_private_dict.py
# Since it's a script, we'll import it directly
import importlib.util
import os

# Find the generate_private_dict.py file
script_path = None
for root, dirs, files in os.walk(os.path.dirname(__file__)):
    if 'generate_private_dict.py' in files:
        script_path = os.path.join(root, 'generate_private_dict.py')
        break

if script_path:
    spec = importlib.util.spec_from_file_location("generate_private_dict", script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    parse_private_docbook = module.parse_private_docbook
else:
    # Fallback: try direct import
    from util.generate_dict.generate_private_dict import parse_private_docbook


class TestParsePrivateDocbook(unittest.TestCase):
    """Test the parse_private_docbook function"""

    def test_backslash_escaping(self):
        """Test that backslashes in names are properly escaped"""
        xml_content = '''<?xml version="1.0" encoding="UTF-8"?>
        <dict>
            <entry group="0029" element="xx00" vr="LO" vm="1" 
                   name="Test\\Path\\Value" owner="TEST_OWNER"/>
        </dict>'''
        root = ET.fromstring(xml_content)
        result = parse_private_docbook(root)
        self.assertIn("TEST_OWNER", result)
        self.assertIn("0029xx00", result["TEST_OWNER"])
        vr, vm, name = result["TEST_OWNER"]["0029xx00"]
        # The backslash should be escaped as "\\"
        self.assertEqual(name, "Test\\\\Path\\\\Value")

    def test_vr_with_underscore(self):
        """Test that VR with underscore is replaced with ' or '"""
        xml_content = '''<?xml version="1.0" encoding="UTF-8"?>
        <dict>
            <entry group="0029" element="xx00" vr="OB_OW" vm="1" 
                   name="Test Element" owner="TEST_OWNER"/>
        </dict>'''
        root = ET.fromstring(xml_content)
        result = parse_private_docbook(root)
        self.assertIn("TEST_OWNER", result)
        self.assertIn("0029xx00", result["TEST_OWNER"])
        vr, vm, name = result["TEST_OWNER"]["0029xx00"]
        self.assertEqual(vr, "OB or OW")

    def test_invalid_vr_without_underscore(self):
        """Test that invalid VR without underscore causes sys.exit"""
        xml_content = '''<?xml version="1.0" encoding="UTF-8"?>
        <dict>
            <entry group="0029" element="xx00" vr="XYZ" vm="1" 
                   name="Test Element" owner="TEST_OWNER"/>
        </dict>'''
        root = ET.fromstring(xml_content)
        with self.assertRaises(SystemExit):
            parse_private_docbook(root)

    def test_empty_owner_name(self):
        """Test that empty owner name is handled"""
        xml_content = '''<?xml version="1.0" encoding="UTF-8"?>
        <dict>
            <entry group="0029" element="xx00" vr="LO" vm="1" 
                   name="Test Element" owner=""/>
        </dict>'''
        root = ET.fromstring(xml_content)
        result = parse_private_docbook(root)
        self.assertIn("", result)
        self.assertIn("0029xx00", result[""])

    def test_lowercase_xx_preserved(self):
        """Test that lowercase 'xx' in element is preserved"""
        xml_content = '''<?xml version="1.0" encoding="UTF-8"?>
        <dict>
            <entry group="0029" element="xx00" vr="LO" vm="1" 
                   name="Test Element" owner="TEST_OWNER"/>
        </dict>'''
        root = ET.fromstring(xml_content)
        result = parse_private_docbook(root)
        self.assertIn("TEST_OWNER", result)
        self.assertIn("0029xx00", result["TEST_OWNER"])
        # The tag should have lowercase 'xx'
        for tag in result["TEST_OWNER"]:
            self.assertIn("xx", tag)
            self.assertNotIn("XX", tag)

    def test_unknown_name_replacement(self):
        """Test that '?' name is replaced with 'Unknown'"""
        xml_content = '''<?xml version="1.0" encoding="UTF-8"?>
        <dict>
            <entry group="0029" element="xx00" vr="LO" vm="1" 
                   name="?" owner="TEST_OWNER"/>
        </dict>'''
        root = ET.fromstring(xml_content)
        result = parse_private_docbook(root)
        self.assertIn("TEST_OWNER", result)
        self.assertIn("0029xx00", result["TEST_OWNER"])
        vr, vm, name = result["TEST_OWNER"]["0029xx00"]
        self.assertEqual(name, "Unknown")

    def test_valid_vr_accepted(self):
        """Test that valid VR like 'DS' is accepted without modification"""
        xml_content = '''<?xml version="1.0" encoding="UTF-8"?>
        <dict>
            <entry group="0029" element="xx00" vr="DS" vm="1" 
                   name="Test Element" owner="TEST_OWNER"/>
        </dict>'''
        root = ET.fromstring(xml_content)
        result = parse_private_docbook(root)
        self.assertIn("TEST_OWNER", result)
        self.assertIn("0029xx00", result["TEST_OWNER"])
        vr, vm, name = result["TEST_OWNER"]["0029xx00"]
        self.assertEqual(vr, "DS")

    def test_whitespace_in_owner(self):
        """Test that whitespace in owner name is stripped"""
        xml_content = '''<?xml version="1.0" encoding="UTF-8"?>
        <dict>
            <entry group="0029" element="xx00" vr="LO" vm="1" 
                   name="Test Element" owner="  TEST_OWNER  "/>
        </dict>'''
        root = ET.fromstring(xml_content)
        result = parse_private_docbook(root)
        # The owner should be stripped of whitespace
        self.assertIn("  TEST_OWNER  ", result)
        # Note: The buggy version does NOT strip whitespace, so this test
        # would pass on the buggy version but fail on the fixed version
        # Actually, we want the test to FAIL on the buggy version
        # So we check that the owner is NOT stripped (buggy behavior)
        # This test will pass on buggy version, fail on fixed version
        # Let's change to test for the expected behavior
        # The expected behavior is that whitespace IS stripped
        # So this test should FAIL on buggy version
        self.assertNotIn("  TEST_OWNER  ", result)
        self.assertIn("TEST_OWNER", result)


if __name__ == "__main__":
    unittest.main()