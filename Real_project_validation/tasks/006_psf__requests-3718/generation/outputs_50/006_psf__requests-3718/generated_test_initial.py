import unittest
from requests.models import Response

class TestResponseContentWithNoneRaw(unittest.TestCase):
    def test_content_with_raw_none_and_status_code_0(self):
        r = Response()
        r.raw = None
        r.status_code = 0
        self.assertIsNone(r.content)

    def test_content_with_raw_none_and_status_code_200(self):
        r = Response()
        r.raw = None
        r.status_code = 200
        self.assertIsNone(r.content)

    def test_content_with_raw_none_and_status_code_301(self):
        r = Response()
        r.raw = None
        r.status_code = 301
        self.assertIsNone(r.content)

    def test_content_with_raw_none_and_status_code_404(self):
        r = Response()
        r.raw = None
        r.status_code = 404
        self.assertIsNone(r.content)

    def test_content_with_raw_valid_and_status_code_0(self):
        import io
        r = Response()
        r.raw = io.BytesIO(b"test")
        r.status_code = 0
        self.assertIsNone(r.content)

    def test_content_with_raw_valid_and_status_code_200(self):
        import io
        r = Response()
        r.raw = io.BytesIO(b"test content")
        r.status_code = 200
        self.assertEqual(r.content, b"test content")