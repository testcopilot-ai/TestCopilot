import requests
import urllib3
import idna
import chardet

def test_can_access_urllib3_attribute():
    """Test that requests.packages.urllib3 exists and is the same module as top-level urllib3."""
    assert hasattr(requests.packages, 'urllib3'), "requests.packages.urllib3 should exist"
    assert requests.packages.urllib3 is urllib3, "requests.packages.urllib3 should be the same object as urllib3"

def test_can_access_idna_attribute():
    """Test that requests.packages.idna exists and is the same module as top-level idna."""
    assert hasattr(requests.packages, 'idna'), "requests.packages.idna should exist"
    assert requests.packages.idna is idna, "requests.packages.idna should be the same object as idna"

def test_can_access_chardet_attribute():
    """Test that requests.packages.chardet exists and is the same module as top-level chardet."""
    assert hasattr(requests.packages, 'chardet'), "requests.packages.chardet should exist"
    assert requests.packages.chardet is chardet, "requests.packages.chardet should be the same object as chardet"

def test_packages_attributes_in_dir():
    """Test that dir(requests.packages) includes urllib3, idna, and chardet."""
    attrs = dir(requests.packages)
    assert 'urllib3' in attrs, "urllib3 should be in dir(requests.packages)"
    assert 'idna' in attrs, "idna should be in dir(requests.packages)"
    assert 'chardet' in attrs, "chardet should be in dir(requests.packages)"

def test_can_access_urllib3_submodule():
    """Test that requests.packages.urllib3.request is accessible."""
    assert hasattr(requests.packages.urllib3, 'request'), "requests.packages.urllib3.request should be accessible"