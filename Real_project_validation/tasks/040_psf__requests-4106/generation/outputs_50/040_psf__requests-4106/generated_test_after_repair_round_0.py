import requests
import urllib3
import idna
import chardet


def test_can_access_urllib3_attribute():
    requests.packages.urllib3


def test_can_access_idna_attribute():
    requests.packages.idna


def test_can_access_chardet_attribute():
    requests.packages.chardet


def test_urllib3_identity_with_top_level_import():
    assert requests.packages.urllib3 is urllib3


def test_idna_identity_with_top_level_import():
    assert requests.packages.idna is idna


def test_chardet_identity_with_top_level_import():
    assert requests.packages.chardet is chardet


def test_hasattr_urllib3():
    assert hasattr(requests.packages, 'urllib3')


def test_hasattr_idna():
    assert hasattr(requests.packages, 'idna')


def test_hasattr_chardet():
    assert hasattr(requests.packages, 'chardet')


def test_urllib3_is_module():
    import types
    assert isinstance(requests.packages.urllib3, types.ModuleType)


def test_idna_is_module():
    import types
    assert isinstance(requests.packages.idna, types.ModuleType)


def test_chardet_is_module():
    import types
    assert isinstance(requests.packages.chardet, types.ModuleType)