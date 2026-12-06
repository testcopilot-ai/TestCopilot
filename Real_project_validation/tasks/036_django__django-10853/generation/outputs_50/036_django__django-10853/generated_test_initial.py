import datetime
from unittest import mock, skipIf, skipUnless

from django.core.exceptions import FieldError
from django.db import NotSupportedError, connection
from django.db.models import F, Sum, Window
from django.db.models.functions import DenseRank, Lag, Lead, RowNumber
from django.test import SimpleTestCase, TestCase, skipUnlessDBFeature

from .models import Employee


class WindowFunctionSupportTests(SimpleTestCase):
    """Test that window functions raise NotSupportedError on unsupported backends."""

    def test_unsupported_backend_simple_annotation(self):
        """
        Scenario 1: Attempt to use a Window expression with a simple annotation
        on a model when the database backend does not support window functions.
        """
        msg = 'This backend does not support window expressions.'
        with mock.patch.object(connection.features, 'supports_over_clause', False):
            with self.assertRaisesMessage(NotSupportedError, msg):
                Employee.objects.annotate(
                    rn=Window(expression=RowNumber(), order_by=[F('pk')])
                ).get()

    def test_unsupported_backend_with_frame(self):
        """
        Scenario 2: Use a Window expression with a frame specification on a
        backend that does not support fixed-distance frame ranges.
        """
        msg = 'This backend does not support window expressions.'
        with mock.patch.object(connection.features, 'supports_over_clause', False):
            with self.assertRaisesMessage(NotSupportedError, msg):
                Employee.objects.annotate(
                    sum=Window(
                        expression=Sum('salary'),
                        order_by=[F('salary')],
                        frame=ValueRange(start=5, end=10),
                    )
                ).get()

    def test_unsupported_backend_row_number_order_by(self):
        """
        Scenario 3: Use a Window expression with RowNumber and an order_by
        clause on a model with a primary key field, on a backend that does not
        support window functions.
        """
        msg = 'This backend does not support window expressions.'
        with mock.patch.object(connection.features, 'supports_over_clause', False):
            with self.assertRaisesMessage(NotSupportedError, msg):
                Employee.objects.annotate(
                    rn=Window(expression=RowNumber(), order_by=[F('pk')])
                ).get()

    def test_unsupported_backend_with_filter(self):
        """
        Scenario 4: Use a Window expression with DenseRank and a filter on the
        annotated field on a backend that does not support window functions.
        """
        msg = 'This backend does not support window expressions.'
        with mock.patch.object(connection.features, 'supports_over_clause', False):
            with self.assertRaisesMessage(NotSupportedError, msg):
                Employee.objects.annotate(
                    dense_rank=Window(expression=DenseRank())
                ).filter(dense_rank__gte=1).get()

    def test_unsupported_backend_sum_with_frame(self):
        """
        Scenario 5: Use a Window expression with Sum and a frame specification
        on a backend that does not support window functions.
        """
        msg = 'This backend does not support window expressions.'
        with mock.patch.object(connection.features, 'supports_over_clause', False):
            with self.assertRaisesMessage(NotSupportedError, msg):
                Employee.objects.annotate(
                    sum=Window(
                        expression=Sum('salary'),
                        frame=ValueRange(start=None, end=0),
                    )
                ).get()

    def test_unsupported_backend_lag_lead(self):
        """
        Scenario 6: Use a Window expression with Lag or Lead functions on a
        backend that does not support window functions.
        """
        msg = 'This backend does not support window expressions.'
        with mock.patch.object(connection.features, 'supports_over_clause', False):
            with self.assertRaisesMessage(NotSupportedError, msg):
                Employee.objects.annotate(
                    lag=Window(expression=Lag('salary'), order_by=[F('pk')])
                ).get()
            with self.assertRaisesMessage(NotSupportedError, msg):
                Employee.objects.annotate(
                    lead=Window(expression=Lead('salary'), order_by=[F('pk')])
                ).get()

    def test_unsupported_backend_subquery(self):
        """
        Scenario 7: Use a Window expression in a subquery or complex query on a
        backend that does not support window functions.
        """
        msg = 'This backend does not support window expressions.'
        with mock.patch.object(connection.features, 'supports_over_clause', False):
            with self.assertRaisesMessage(NotSupportedError, msg):
                Employee.objects.annotate(
                    rn=Window(expression=RowNumber(), order_by=[F('pk')])
                ).filter(
                    pk__in=Employee.objects.annotate(
                        rn2=Window(expression=RowNumber(), order_by=[F('pk')])
                    ).values('pk')
                ).get()

    @skipUnless(connection.features.supports_over_clause, 'Window functions not supported on this backend.')
    def test_supported_backend_window_functions(self):
        """
        Scenario 8: Use a Window expression on a backend that supports window
        functions to confirm that the feature still works correctly.
        """
        # Create test data
        Employee.objects.create(name='Alice', salary=50000, department='Sales', hire_date=datetime.date(2020, 1, 1))
        Employee.objects.create(name='Bob', salary=60000, department='Sales', hire_date=datetime.date(2020, 2, 1))
        
        # Test RowNumber
        qs = Employee.objects.annotate(
            rn=Window(expression=RowNumber(), order_by=[F('pk')])
        )
        result = qs.get(pk=1)
        self.assertEqual(result.rn, 1)
        
        # Test Sum with frame
        qs = Employee.objects.annotate(
            sum=Window(
                expression=Sum('salary'),
                order_by=[F('pk')],
                frame=ValueRange(start=None, end=0),
            )
        )
        result = qs.get(pk=1)
        self.assertEqual(result.sum, 50000)
        
        # Test DenseRank
        qs = Employee.objects.annotate(
            dense_rank=Window(expression=DenseRank(), order_by=[F('salary')])
        )
        result = qs.get(pk=1)
        self.assertEqual(result.dense_rank, 1)
        
        # Test Lag
        qs = Employee.objects.annotate(
            lag=Window(expression=Lag('salary'), order_by=[F('pk')])
        )
        result = qs.get(pk=2)
        self.assertEqual(result.lag, 50000)
        
        # Test Lead
        qs = Employee.objects.annotate(
            lead=Window(expression=Lead('salary'), order_by=[F('pk')])
        )
        result = qs.get(pk=1)
        self.assertEqual(result.lead, 60000)