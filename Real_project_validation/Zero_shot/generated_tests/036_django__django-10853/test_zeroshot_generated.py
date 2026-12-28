import pytest
from django.db import connection
from django.db.models import F, Window
from django.db.models.functions.window import RowNumber, DenseRank
from django.db.utils import NotSupportedError

# Assuming a model exists, e.g., from test app
from django.test.utils import setup_test_environment
from django.test import TestCase

# We'll use a simple model for testing
from django.db import models

class TestWindowModel(models.Model):
    name = models.CharField(max_length=100)
    value = models.IntegerField()

    class Meta:
        app_label = 'test_window'

@pytest.mark.django_db(transaction=True)
class TestWindowFunctionSupport:
    def test_window_unsupported_backend_raises_not_supported_error(self):
        """Test that using window functions on unsupported backends raises NotSupportedError."""
        # Create some test data
        TestWindowModel.objects.create(name='a', value=1)
        TestWindowModel.objects.create(name='b', value=2)
        
        # Mock the feature flag to simulate unsupported backend
        original_supports_over_clause = connection.features.supports_over_clause
        connection.features.supports_over_clause = False
        
        try:
            with pytest.raises(NotSupportedError, match='This backend does not support window expressions.'):
                qs = TestWindowModel.objects.annotate(
                    rn=Window(expression=RowNumber(), order_by=[F('value')])
                )
                list(qs)  # Force evaluation
        finally:
            connection.features.supports_over_clause = original_supports_over_clause

    def test_window_supported_backend_works(self):
        """Test that window functions work on supported backends."""
        # Create some test data
        TestWindowModel.objects.create(name='a', value=1)
        TestWindowModel.objects.create(name='b', value=2)
        TestWindowModel.objects.create(name='c', value=3)
        
        # Only run this test if the backend actually supports window functions
        if connection.features.supports_over_clause:
            qs = TestWindowModel.objects.annotate(
                rn=Window(expression=RowNumber(), order_by=[F('value')])
            )
            results = list(qs)
            assert len(results) == 3
            # Row numbers should be 1, 2, 3 ordered by value
            for i, obj in enumerate(results, 1):
                assert obj.rn == i
        else:
            pytest.skip("Backend does not support window functions")

    def test_window_unsupported_backend_with_dense_rank(self):
        """Test that DenseRank also raises NotSupportedError on unsupported backends."""
        TestWindowModel.objects.create(name='a', value=1)
        
        original_supports_over_clause = connection.features.supports_over_clause
        connection.features.supports_over_clause = False
        
        try:
            with pytest.raises(NotSupportedError, match='This backend does not support window expressions.'):
                qs = TestWindowModel.objects.annotate(
                    dense_rank=Window(expression=DenseRank())
                )
                list(qs)
        finally:
            connection.features.supports_over_clause = original_supports_over_clause

    def test_window_unsupported_backend_with_filter(self):
        """Test that filtering on window annotation also raises error on unsupported backends."""
        TestWindowModel.objects.create(name='a', value=1)
        
        original_supports_over_clause = connection.features.supports_over_clause
        connection.features.supports_over_clause = False
        
        try:
            with pytest.raises(NotSupportedError, match='This backend does not support window expressions.'):
                qs = TestWindowModel.objects.annotate(
                    rn=Window(expression=RowNumber(), order_by=[F('value')])
                ).filter(rn__gte=1)
                list(qs)
        finally:
            connection.features.supports_over_clause = original_supports_over_clause