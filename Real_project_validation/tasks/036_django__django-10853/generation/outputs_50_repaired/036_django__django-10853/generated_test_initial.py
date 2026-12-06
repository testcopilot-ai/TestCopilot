import datetime
from unittest import mock, skipIf, skipUnless

from django.db import NotSupportedError, connection
from django.db.models import F, Window
from django.db.models.functions.window import RowNumber
from django.test import SimpleTestCase, TestCase, skipUnlessDBFeature

from .models import Employee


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
        # This test should pass on backends that support window functions
        # (e.g., PostgreSQL, SQLite >= 3.25.0)
        qs = Employee.objects.annotate(
            rn=Window(expression=RowNumber(), order_by=[F('pk')])
        )
        # Should not raise NotSupportedError
        results = list(qs)
        self.assertEqual(len(results), 3)

    def test_window_on_unsupported_backend(self):
        # Simulate an unsupported backend by mocking supports_over_clause
        msg = 'This backend does not support window expressions.'
        with mock.patch.object(connection.features, 'supports_over_clause', False):
            with self.assertRaisesMessage(NotSupportedError, msg):
                list(Employee.objects.annotate(
                    rn=Window(expression=RowNumber(), order_by=[F('pk')])
                ))

    @skipUnlessDBFeature('supports_over_clause')
    def test_window_with_frame_on_supported_backend(self):
        # This test should pass on backends that support window functions
        # and frame clauses (e.g., PostgreSQL, SQLite >= 3.27.0)
        qs = Employee.objects.annotate(
            sum=Window(
                expression=RowNumber(),
                order_by=[F('salary')],
                frame=Value(5),
            )
        )
        results = list(qs)
        self.assertEqual(len(results), 3)

    @skipIf(
        connection.vendor == 'sqlite' and connection.Database.sqlite_version_info < (3, 25),
        'SQLite < 3.25 does not support window functions.'
    )
    def test_window_on_sqlite_3_25_or_newer(self):
        # This test should pass on SQLite >= 3.25.0
        qs = Employee.objects.annotate(
            rn=Window(expression=RowNumber(), order_by=[F('pk')])
        )
        results = list(qs)
        self.assertEqual(len(results), 3)

    @skipIf(
        connection.vendor == 'sqlite' and connection.Database.sqlite_version_info >= (3, 25),
        'SQLite >= 3.25 supports window functions.'
    )
    def test_window_on_sqlite_older_than_3_25(self):
        # This test should fail on SQLite < 3.25.0 because the backend
        # does not support window functions
        msg = 'This backend does not support window expressions.'
        with self.assertRaisesMessage(NotSupportedError, msg):
            list(Employee.objects.annotate(
                rn=Window(expression=RowNumber(), order_by=[F('pk')])
            ))

    @skipUnlessDBFeature('supports_frame_range_fixed_distance')
    def test_window_frame_fixed_distance_on_supported_backend(self):
        # This test should pass on backends that support fixed-distance frames
        qs = Employee.objects.annotate(
            sum=Window(
                expression=RowNumber(),
                order_by=[F('salary')],
                frame=Value(5),
            )
        )
        results = list(qs)
        self.assertEqual(len(results), 3)

    @skipIf(
        connection.vendor == 'sqlite' and connection.Database.sqlite_version_info < (3, 27),
        'SQLite < 3.27 does not support fixed-distance frames.'
    )
    def test_window_frame_fixed_distance_on_sqlite_3_27_or_newer(self):
        # This test should pass on SQLite >= 3.27.0
        qs = Employee.objects.annotate(
            sum=Window(
                expression=RowNumber(),
                order_by=[F('salary')],
                frame=Value(5),
            )
        )
        results = list(qs)
        self.assertEqual(len(results), 3)

    @skipIf(
        connection.vendor == 'sqlite' and connection.Database.sqlite_version_info >= (3, 27),
        'SQLite >= 3.27 supports fixed-distance frames.'
    )
    def test_window_frame_fixed_distance_on_sqlite_older_than_3_27(self):
        # This test should fail on SQLite < 3.27.0 because the backend
        # does not support fixed-distance frames
        msg = 'This backend does not support window expressions.'
        with self.assertRaisesMessage(NotSupportedError, msg):
            list(Employee.objects.annotate(
                sum=Window(
                    expression=RowNumber(),
                    order_by=[F('salary')],
                    frame=Value(5),
                )
            ))