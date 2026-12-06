import requests
import urllib3
import idna
import chardet


def test_can_access_urllib3_attribute():
    assert requests.packages.urllib3 is urllib3


def test_can_access_idna_attribute():
    assert requests.packages.idna is idna


def test_can_access_chardet_attribute():
    assert requests.packages.chardet is chardet