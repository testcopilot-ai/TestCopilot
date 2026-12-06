import datetime
from unittest import mock, skipIf, skipUnless

from django.core.exceptions import FieldError
from django.db import NotSupportedError, connection
from django.db.models import F, Sum, Window
from django.db.models.functions import DenseRank, Lag, Lead, RowNumber
from django.test import SimpleTestCase, TestCase, skipUnlessDBFeature

from .models import Employee


class NonQueryWindowTests(SimpleTestCase):
    def test_unsupported_backend(self):
        msg = 'This backend does not support window expressions.'
        with mock.patch.object(connection.features, 'supports_over_clause', False):
            with self.assertRaisesMessage(NotSupportedError, msg):
                Employee.objects.annotate(dense_rank=Window(expression=DenseRank())).get()

    def test_invalid_filter(self):
        msg = 'Window is disallowed in the filter clause.'
        with self.assertRaisesMessage(NotSupportedError, msg):
            Employee.objects.annotate(dense_rank=Window(expression=DenseRank())).filter(dense_rank__gte=1)

    def test_invalid_order_by(self):
        msg = 'order_by must be either an Expression or a sequence of expressions'
        with self.assertRaisesMessage(ValueError, msg):
            Employee.objects.annotate(dense_rank=Window(expression=DenseRank(), order_by='invalid'))

    def test_invalid_source_expression(self):
        msg = 'Expression cannot be used with Window.'
        with self.assertRaisesMessage(NotSupportedError, msg):
            Employee.objects.annotate(dense_rank=Window(expression=F('salary')))

    def test_empty_group_by_cols(self):
        window = Window(expression=RowNumber())
        self.assertEqual(window.get_group_by_cols(), [])

    def test_frame_empty_group_by_cols(self):
        window = Window(expression=RowNumber(), frame=ValueRange())
        self.assertEqual(window.get_group_by_cols(), [])

    def test_window_repr(self):
        window = Window(expression=RowNumber())
        self.assertEqual(repr(window), '<Window: RowNumber() OVER ()>')

    def test_window_frame_repr(self):
        window = Window(expression=RowNumber(), frame=ValueRange())
        self.assertEqual(repr(window), '<Window: RowNumber() OVER ()>')

    def test_frame_window_frame_notimplemented(self):
        window = Window(expression=RowNumber(), frame=ValueRange())
        with self.assertRaisesMessage(NotImplementedError, 'subclasses must provide a window_frame method'):
            window.window_frame(connection)


class WindowFunctionTests(TestCase):
    @skipUnlessDBFeature('supports_over_clause')
    def test_supported_backend_window_functions(self):
        Employee.objects.create(name='Alice', salary=50000, department='Sales', hire_date=datetime.date(2020, 1, 1))
        Employee.objects.create(name='Bob', salary=60000, department='Sales', hire_date=datetime.date(2020, 2, 1))
        
        qs = Employee.objects.annotate(
            rn=Window(expression=RowNumber(), order_by=[F('pk')])
        )
        result = qs.get(pk=1)
        self.assertEqual(result.rn, 1)
        
        qs = Employee.objects.annotate(
            sum=Window(
                expression=Sum('salary'),
                order_by=[F('pk')],
            )
        )
        result = qs.get(pk=1)
        self.assertEqual(result.sum, 50000)
        
        qs = Employee.objects.annotate(
            dense_rank=Window(expression=DenseRank(), order_by=[F('salary')])
        )
        result = qs.get(pk=1)
        self.assertEqual(result.dense_rank, 1)
        
        qs = Employee.objects.annotate(
            lag=Window(expression=Lag('salary'), order_by=[F('pk')])
        )
        result = qs.get(pk=2)
        self.assertEqual(result.lag, 50000)
        
        qs = Employee.objects.annotate(
            lead=Window(expression=Lead('salary'), order_by=[F('pk')])
        )
        result = qs.get(pk=1)
        self.assertEqual(result.lead, 60000)