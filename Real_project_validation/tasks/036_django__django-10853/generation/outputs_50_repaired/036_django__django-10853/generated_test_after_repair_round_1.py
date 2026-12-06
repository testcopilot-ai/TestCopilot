import datetime
from unittest import mock

from django.db import NotSupportedError, connection
from django.db.models import F, Window
from django.db.models.functions.window import RowNumber
from django.test import SimpleTestCase, TestCase


class NonQueryWindowTests(SimpleTestCase):
    def test_unsupported_backend(self):
        msg = 'This backend does not support window expressions.'
        with mock.patch.object(connection.features, 'supports_over_clause', False):
            with self.assertRaisesMessage(NotSupportedError, msg):
                Employee.objects.annotate(
                    dense_rank=Window(expression=RowNumber())
                ).get()


class WindowFunctionTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.employees = Employee.objects.bulk_create([
            Employee(name='Adams', salary=50000, department='IT', hire_date=datetime.date(2010, 1, 1)),
            Employee(name='Brown', salary=53000, department='Sales', hire_date=datetime.date(2009, 9, 1)),
            Employee(name='Clark', salary=45000, department='IT', hire_date=datetime.date(2011, 3, 1)),
        ])

    def test_window_on_supported_backend(self):
        qs = Employee.objects.annotate(
            rn=Window(expression=RowNumber(), order_by=[F('pk')])
        )
        results = list(qs)
        self.assertEqual(len(results), 3)

    def test_window_on_unsupported_backend(self):
        msg = 'This backend does not support window expressions.'
        with mock.patch.object(connection.features, 'supports_over_clause', False):
            with self.assertRaisesMessage(NotSupportedError, msg):
                list(Employee.objects.annotate(
                    rn=Window(expression=RowNumber(), order_by=[F('pk')])
                ))

    def test_window_on_sqlite_3_25_or_newer(self):
        if connection.vendor == 'sqlite' and connection.Database.sqlite_version_info < (3, 25):
            self.skipTest('SQLite < 3.25 does not support window functions.')
        qs = Employee.objects.annotate(
            rn=Window(expression=RowNumber(), order_by=[F('pk')])
        )
        results = list(qs)
        self.assertEqual(len(results), 3)

    def test_window_on_sqlite_older_than_3_25(self):
        if connection.vendor != 'sqlite' or connection.Database.sqlite_version_info >= (3, 25):
            self.skipTest('Test only applicable to SQLite < 3.25.')
        msg = 'This backend does not support window expressions.'
        with self.assertRaisesMessage(NotSupportedError, msg):
            list(Employee.objects.annotate(
                rn=Window(expression=RowNumber(), order_by=[F('pk')])
            ))