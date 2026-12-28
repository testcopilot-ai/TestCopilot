import os
import tempfile
from pathlib import Path

import pytest

from astropy.extern import jquery
from astropy.table.jsviewer import JSViewer, conf
from astropy.utils.misc import _NOT_OVERWRITING_MSG_MATCH


EXTERN_DIR = os.path.abspath(os.path.join(os.path.dirname(jquery.__file__), 'data'))


def test_jquery_version_in_jsviewer_default():
    """Test that the default jquery URL uses version 3.6.0 (not 3.1.1)."""
    viewer = JSViewer()
    # Check the default URL from configuration
    assert conf.jquery_url == 'https://code.jquery.com/jquery-3.6.0.min.js', \
        "Default jquery URL should be version 3.6.0"


def test_jquery_version_in_jsviewer_local():
    """Test that local jquery file path uses version 3.6.0 (not 3.1.1)."""
    viewer = JSViewer(use_local_files=True)
    urls = viewer.jquery_urls
    # First URL should be the local jquery file
    expected_local_path = 'file://' + os.path.join(EXTERN_DIR, 'js', 'jquery-3.6.0.min.js')
    assert urls[0] == expected_local_path, \
        f"Local jquery URL should point to jquery-3.6.0.min.js, got {urls[0]}"


def test_jquery_version_in_generated_html(tmpdir):
    """Test that generated HTML contains the correct jquery version."""
    import numpy as np
    from astropy.table import Table

    # Create a simple table
    t = Table({'a': [1, 2, 3], 'b': [4.0, 5.0, 6.0]})

    # Write to HTML with jsviewer
    output_file = str(tmpdir.join('test.html'))
    t.write(output_file, format='jsviewer')

    # Read the generated HTML
    with open(output_file, 'r') as f:
        html_content = f.read()

    # Check that the HTML references jquery-3.6.0.min.js
    assert 'jquery-3.6.0.min.js' in html_content, \
        "Generated HTML should reference jquery-3.6.0.min.js"
    assert 'jquery-3.1.1.min.js' not in html_content, \
        "Generated HTML should NOT reference jquery-3.1.1.min.js"


def test_jquery_version_in_generated_html_local(tmpdir):
    """Test that generated HTML with local files contains correct jquery version."""
    import numpy as np
    from astropy.table import Table

    # Create a simple table
    t = Table({'a': [1, 2, 3], 'b': [4.0, 5.0, 6.0]})

    # Write to HTML with jsviewer using local files
    output_file = str(tmpdir.join('test_local.html'))
    t.write(output_file, format='jsviewer', use_local_files=True)

    # Read the generated HTML
    with open(output_file, 'r') as f:
        html_content = f.read()

    # Check that the HTML references jquery-3.6.0.min.js
    assert 'jquery-3.6.0.min.js' in html_content, \
        "Generated HTML (local) should reference jquery-3.6.0.min.js"
    assert 'jquery-3.1.1.min.js' not in html_content, \
        "Generated HTML (local) should NOT reference jquery-3.1.1.min.js"


def test_jquery_version_in_jsviewer_urls_property():
    """Test the jquery_urls property returns correct version."""
    # Test with default (remote)
    viewer_remote = JSViewer(use_local_files=False)
    remote_urls = viewer_remote.jquery_urls
    assert 'jquery-3.6.0.min.js' in remote_urls[0], \
        f"Remote jquery URL should contain jquery-3.6.0.min.js, got {remote_urls[0]}"

    # Test with local files
    viewer_local = JSViewer(use_local_files=True)
    local_urls = viewer_local.jquery_urls
    assert 'jquery-3.6.0.min.js' in local_urls[0], \
        f"Local jquery URL should contain jquery-3.6.0.min.js, got {local_urls[0]}"


def test_jquery_version_in_config():
    """Test that the configuration item has the correct default."""
    # Check the default value of the configuration item
    assert conf.jquery_url.default == 'https://code.jquery.com/jquery-3.6.0.min.js', \
        "Default config value should be jquery-3.6.0.min.js"