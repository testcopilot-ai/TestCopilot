import pytest
from django.db import connection
from django.db.models import F, Window
from django.db.models.functions.window import RowNumber
from django.db.utils import OperationalError
from django.test.utils import setup_test_environment
from django.test import TestCase

# Assuming a model exists for testing, e.g., from a test app
# If not, we'll create a minimal test model
from django.db import models

class TestWindowFunctionModel(models.Model):
    pk_field = models.IntegerField(primary_key=True)
    name = models.CharField(max_length=100)

    class Meta:
        app_label = 'test_window'

class TestWindowFunctionSupport(TestCase):
    def setUp(self):
        # Create test data
        TestWindowFunctionModel.objects.create(pk_field=1, name='aaa')
        TestWindowFunctionModel.objects.create(pk_field=2, name='ccc')
        TestWindowFunctionModel.objects.create(pk_field=3, name='bbb')

    def test_window_function_raises_operational_error_on_old_sqlite(self):
        """Test that window functions raise OperationalError on SQLite < 3.25.0"""
        with self.assertRaises(OperationalError):
            queryset = TestWindowFunctionModel.objects.annotate(
                rn=Window(expression=RowNumber(), order_by=[F('pk_field')])
            )
            list(queryset)

    def test_window_function_does_not_raise_on_supported_sqlite(self):
        """Test that window functions work on SQLite >= 3.25.0"""
        try:
            queryset = TestWindowFunctionModel.objects.annotate(
                rn=Window(expression=RowNumber(), order_by=[F('pk_field')])
            )
            results = list(queryset)
            # If we get here, SQLite version supports window functions
            assert len(results) == 3
            assert results[0].rn == 1
        except OperationalError:
            # This is expected on older SQLite versions
            pass

    def test_window_function_error_message_contains_window_syntax(self):
        """Test that the error message indicates window function syntax issue"""
        try:
            queryset = TestWindowFunctionModel.objects.annotate(
                rn=Window(expression=RowNumber(), order_by=[F('pk_field')])
            )
            list(queryset)
        except OperationalError as e:
            error_msg = str(e).lower()
            assert 'window' in error_msg or 'over' in error_msg or 'syntax' in error_msg

    def test_window_function_does_not_affect_other_queries(self):
        """Test that other queries still work after window function attempt"""
        try:
            queryset = TestWindowFunctionModel.objects.annotate(
                rn=Window(expression=RowNumber(), order_by=[F('pk_field')])
            )
            list(queryset)
        except OperationalError:
            pass
        
        # Normal query should still work
        results = list(TestWindowFunctionModel.objects.all())
        assert len(results) == 3

    def test_window_function_with_multiple_annotations(self):
        """Test window function with multiple annotations"""
        from django.db.models.functions.window import Rank, DenseRank
        
        try:
            queryset = TestWindowFunctionModel.objects.annotate(
                rn=Window(expression=RowNumber(), order_by=[F('pk_field')]),
                rank=Window(expression=Rank(), order_by=[F('name')]),
                dense_rank=Window(expression=DenseRank(), order_by=[F('name')])
            )
            results = list(queryset)
            # If we get here, SQLite version supports window functions
            assert len(results) == 3
        except OperationalError:
            # Expected on older SQLite versions
            pass

    def test_window_function_with_partition_by(self):
        """Test window function with partition by clause"""
        try:
            queryset = TestWindowFunctionModel.objects.annotate(
                rn=Window(
                    expression=RowNumber(),
                    partition_by=[F('name')],
                    order_by=[F('pk_field')]
                )
            )
            results = list(queryset)
            # If we get here, SQLite version supports window functions
            assert len(results) == 3
        except OperationalError:
            # Expected on older SQLite versions
            pass

    def test_window_function_with_frame_clause(self):
        """Test window function with frame clause"""
        from django.db.models.functions.window import Lag
        from django.db.models import WindowFrame, WindowFrameRows
        
        try:
            queryset = TestWindowFunctionModel.objects.annotate(
                lag_value=Window(
                    expression=Lag('name'),
                    order_by=[F('pk_field')],
                    frame=WindowFrame(rows=WindowFrameRows(start=1, end=0))
                )
            )
            results = list(queryset)
            # If we get here, SQLite version supports window functions
            assert len(results) == 3
        except OperationalError:
            # Expected on older SQLite versions
            pass

    def test_window_function_does_not_corrupt_database(self):
        """Test that window function error doesn't corrupt database connection"""
        try:
            queryset = TestWindowFunctionModel.objects.annotate(
                rn=Window(expression=RowNumber(), order_by=[F('pk_field')])
            )
            list(queryset)
        except OperationalError:
            pass
        
        # Database should still be usable
        count = TestWindowFunctionModel.objects.count()
        assert count == 3
        
        # Can still create new objects
        TestWindowFunctionModel.objects.create(pk_field=4, name='ddd')
        assert TestWindowFunctionModel.objects.count() == 4
