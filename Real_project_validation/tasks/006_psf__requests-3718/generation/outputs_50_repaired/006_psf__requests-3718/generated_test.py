# -*- coding: utf-8 -*-
import unittest
import io
from requests.models import Response

class TestResponseContentWithNoneRaw(unittest.TestCase):
    """Regression tests for AttributeError when Response.raw is None."""

    def test_content_with_raw_none_and_status_200(self):
        """Scenario 1: raw=None, status_code=200 -> content should be None, no AttributeError."""
        r = Response()
        r.raw = None
        r.status_code = 200
        # This should not raise AttributeError
        result = r.content
        self.assertIsNone(result)

    def test_content_with_raw_none_and_status_0(self):
        """Scenario 2: raw=None, status_code=0 -> content should be None (existing behavior)."""
        r = Response()
        r.raw = None
        r.status_code = 0
        result = r.content
        self.assertIsNone(result)

    def test_content_with_raw_valid_and_status_0(self):
        """Scenario 3: raw=BytesIO, status_code=0 -> content should be None, raw not read."""
        r = Response()
        r.raw = io.BytesIO(b'test')
        r.status_code = 0
        result = r.content
        self.assertIsNone(result)
        # Ensure raw was not consumed
        self.assertEqual(r.raw.read(), b'test')

    def test_content_with_raw_none_and_status_301(self):
        """Scenario 4: raw=None, status_code=301 -> content should be None, no AttributeError."""
        r = Response()
        r.raw = None
        r.status_code = 301
        result = r.content
        self.assertIsNone(result)

    def test_content_with_raw_none_and_status_500(self):
        """Scenario 5: raw=None, status_code=500 -> content should be None, no AttributeError."""
        r = Response()
        r.raw = None
        r.status_code = 500
        result = r.content
        self.assertIsNone(result)

    def test_content_with_raw_valid_and_status_200(self):
        """Scenario 6: raw=BytesIO, status_code=200 -> content should be read from raw."""
        r = Response()
        r.raw = io.BytesIO(b'response data')
        r.status_code = 200
        result = r.content
        self.assertEqual(result, b'response data')

    def test_content_consumed_with_raw_none_and_status_0(self):
        """Scenario 7: raw=None, status_code=0, content consumed -> second access raises RuntimeError."""
        r = Response()
        r.raw = None
        r.status_code = 0
        # First access should set _content to None
        first_result = r.content
        self.assertIsNone(first_result)
        # Mark as consumed
        r._content_consumed = True
        with self.assertRaises(RuntimeError) as cm:
            r.content
        self.assertIn('already consumed', str(cm.exception))

if __name__ == '__main__':
    unittest.main()