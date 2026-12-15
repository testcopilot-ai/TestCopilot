import pytest
import os
import re
from pathlib import Path

# Path to the jQuery file in the astropy repository
JQUERY_PATH = Path(__file__).parent.parent.parent / "astropy" / "extern" / "jquery" / "data" / "js"


def get_jquery_version():
    """Extract the jQuery version from the jQuery file."""
    jquery_file = JQUERY_PATH / "jquery-3.1.1.min.js"
    if not jquery_file.exists():
        # Try alternative naming
        for f in JQUERY_PATH.glob("jquery*.js"):
            jquery_file = f
            break
    
    if not jquery_file.exists():
        pytest.fail("jQuery file not found")
    
    with open(jquery_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Try to extract version from the file header
    version_match = re.search(r'jQuery v([\d.]+)', content)
    if version_match:
        return version_match.group(1)
    
    # Try from filename
    filename_match = re.search(r'jquery-([\d.]+)', jquery_file.name)
    if filename_match:
        return filename_match.group(1)
    
    return None


def test_jquery_file_exists():
    """Test that the jQuery file exists in the expected location."""
    assert JQUERY_PATH.exists(), f"jQuery directory not found at {JQUERY_PATH}"
    jquery_files = list(JQUERY_PATH.glob("jquery*.js"))
    assert len(jquery_files) > 0, "No jQuery files found"


def test_jquery_version_is_not_vulnerable():
    """Test that jQuery version is >= 3.5.0 (not vulnerable to CVE-2020-11022/11023)."""
    version = get_jquery_version()
    assert version is not None, "Could not determine jQuery version"
    
    # Parse version numbers
    parts = version.split('.')
    major = int(parts[0])
    minor = int(parts[1]) if len(parts) > 1 else 0
    patch = int(parts[2]) if len(parts) > 2 else 0
    
    # Check if version is >= 3.5.0
    is_safe = (major > 3) or (major == 3 and minor >= 5)
    assert is_safe, f"jQuery version {version} is vulnerable (CVE-2020-11022/11023). Must be >= 3.5.0"


def test_jquery_version_not_3_1_1():
    """Test that the jQuery version is not the vulnerable 3.1.1."""
    version = get_jquery_version()
    assert version is not None, "Could not determine jQuery version"
    assert version != "3.1.1", f"jQuery version {version} is the vulnerable version 3.1.1"


def test_jquery_file_has_no_vulnerable_patterns():
    """Test that the jQuery file does not contain known vulnerable patterns from 3.1.1."""
    jquery_file = JQUERY_PATH / "jquery-3.1.1.min.js"
    if not jquery_file.exists():
        for f in JQUERY_PATH.glob("jquery*.js"):
            jquery_file = f
            break
    
    with open(jquery_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Check for known vulnerable patterns that were fixed in 3.5.0
    # The vulnerable code in 3.1.1 had specific patterns related to HTML injection
    vulnerable_patterns = [
        # Pattern from CVE-2020-11022: unsafe HTML processing
        r'\.append\(.*?\.html\(.*?\)\)',
        # Pattern from CVE-2020-11023: unsafe .html() usage
        r'\.html\(.*?document\.createElement',
    ]
    
    for pattern in vulnerable_patterns:
        matches = re.findall(pattern, content)
        assert len(matches) == 0, f"Found potentially vulnerable pattern: {pattern}"


def test_jquery_version_is_updated():
    """Test that the jQuery version is updated to a safe version (>= 3.5.0)."""
    version = get_jquery_version()
    assert version is not None, "Could not determine jQuery version"
    
    # List of known safe versions (>= 3.5.0)
    safe_versions = ["3.5.0", "3.5.1", "3.6.0", "3.6.1", "3.6.2", "3.6.3", "3.6.4", "3.7.0", "3.7.1"]
    
    # Check if version is in safe list or is a newer major version
    parts = version.split('.')
    major = int(parts[0])
    minor = int(parts[1]) if len(parts) > 1 else 0
    
    if major > 3:
        assert True, f"jQuery version {version} is safe (major version > 3)"
    elif major == 3 and minor >= 5:
        assert True, f"jQuery version {version} is safe (>= 3.5.0)"
    else:
        assert False, f"jQuery version {version} is vulnerable. Must be >= 3.5.0"


def test_no_multiple_jquery_versions():
    """Test that there is only one jQuery version file (no duplicates)."""
    jquery_files = list(JQUERY_PATH.glob("jquery*.js"))
    assert len(jquery_files) == 1, f"Expected exactly 1 jQuery file, found {len(jquery_files)}: {jquery_files}"


def test_jquery_file_is_minified():
    """Test that the jQuery file is the minified version (as expected for distribution)."""
    jquery_file = JQUERY_PATH / "jquery-3.1.1.min.js"
    if not jquery_file.exists():
        for f in JQUERY_PATH.glob("jquery*.js"):
            jquery_file = f
            break
    
    assert ".min." in jquery_file.name, f"jQuery file should be minified, got: {jquery_file.name}"
