import datetime
from unittest import mock, skipIf

from django.db import NotSupportedError, connection
from django.db.models import F, Window
from django.db.models.functions.window import RowNumber
from django.test import SimpleTestCase, TestCase


class NonQueryWindowTests(SimpleTestCase):
    def test_unsupported_backend(self):
        msg = 'This backend does not support window expressions.'
        with mock.patch.object(connection.features, 'supports_over_clause', False):
            with self.assertRaisesMessage(NotSupportedError, msg):
                Window(expression=RowNumber()).as_sql(
                    compiler=None, connection=connection
                )


class WindowFunctionTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        from django.contrib.auth.models import User
        cls.users = User.objects.bulk_create([
            User(username='user1'),
            User(username='user2'),
            User(username='user3'),
        ])

    def test_window_on_supported_backend(self):
        qs = User.objects.annotate(
            rn=Window(expression=RowNumber(), order_by=[F('pk')])
        )
        results = list(qs)
        self.assertEqual(len(results), 3)

    def test_window_on_unsupported_backend(self):
        msg = 'This backend does not support window expressions.'
        with mock.patch.object(connection.features, 'supports_over_clause', False):
            with self.assertRaisesMessage(NotSupportedError, msg):
                list(User.objects.annotate(
                    rn=Window(expression=RowNumber(), order_by=[F('pk')])
                ))

    @skipIf(
        connection.vendor == 'sqlite' and connection.Database.sqlite_version_info < (3, 25),
        'SQLite < 3.25 does not support window functions.'
    )
    def test_window_on_sqlite_3_25_or_newer(self):
        qs = User.objects.annotate(
            rn=Window(expression=RowNumber(), order_by=[F('pk')])
        )
        results = list(qs)
        self.assertEqual(len(results), 3)

    @skipIf(
        connection.vendor != 'sqlite' or connection.Database.sqlite_version_info >= (3, 25),
        'Test only applicable to SQLite < 3.25.'
    )
    def test_window_on_sqlite_older_than_3_25(self):
        msg = 'This backend does not support window expressions.'
        with self.assertRaisesMessage(NotSupportedError, msg):
            list(User.objects.annotate(
                rn=Window(expression=RowNumber(), order_by=[F('pk')])
            ))