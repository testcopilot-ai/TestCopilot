import unittest
from unittest import mock

from django.db import NotSupportedError, connection
from django.db.models import F, Window
from django.db.models.functions.window import RowNumber
from django.test import SimpleTestCase


class NonQueryWindowTests(SimpleTestCase):
    def test_unsupported_backend(self):
        msg = 'This backend does not support window expressions.'
        with mock.patch.object(connection.features, 'supports_over_clause', False):
            with self.assertRaisesMessage(NotSupportedError, msg):
                Window(expression=RowNumber(), order_by=[F('pk')]).as_sql(
                    compiler=None, connection=connection
                )