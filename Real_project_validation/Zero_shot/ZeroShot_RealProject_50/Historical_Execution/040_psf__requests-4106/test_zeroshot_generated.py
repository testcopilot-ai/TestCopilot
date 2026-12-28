import requests

def test_urllib3_accessible_via_packages():
    """Test that urllib3 is accessible as requests.packages.urllib3"""
    assert hasattr(requests.packages, 'urllib3'), "requests.packages should have urllib3 attribute"
    # Also verify it's the actual urllib3 module
    import urllib3
    assert requests.packages.urllib3 is urllib3

def test_idna_accessible_via_packages():
    """Test that idna is accessible as requests.packages.idna"""
    assert hasattr(requests.packages, 'idna'), "requests.packages should have idna attribute"
    import idna
    assert requests.packages.idna is idna

def test_chardet_accessible_via_packages():
    """Test that chardet is accessible as requests.packages.chardet"""
    assert hasattr(requests.packages, 'chardet'), "requests.packages should have chardet attribute"
    import chardet
    assert requests.packages.chardet is chardet

def test_packages_attributes_not_empty():
    """Test that accessing the attributes doesn't raise AttributeError"""
    # This directly tests the reported bug
    try:
        _ = requests.packages.urllib3
        _ = requests.packages.idna
        _ = requests.packages.chardet
    except AttributeError as e:
        pytest.fail(f"AttributeError raised: {e}")