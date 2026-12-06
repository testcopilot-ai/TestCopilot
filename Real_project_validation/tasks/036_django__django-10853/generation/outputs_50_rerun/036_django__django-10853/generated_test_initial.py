import unittest
from unittest import mock

from django.db import NotSupportedError, connection
from django.db.models import F, Window
from django.db.models.functions.window import RowNumber
from django.test import SimpleTestCase, TestCase


class WindowExpressionSupportTests(SimpleTestCase):
    def test_window_expression_unsupported_backend(self):
        """
        Using a Window expression on a backend with supports_over_clause=False
        should raise NotSupportedError.
        """
        msg = 'This backend does not support window expressions.'
        with mock.patch.object(connection.features, 'supports_over_clause', False):
            with self.assertRaisesMessage(NotSupportedError, msg):
                # Create a minimal queryset with a Window annotation
                # We use a mock model to avoid needing a database table
                from django.db.models import Model
                from django.db.models import IntegerField
                
                class TestModel(Model):
                    pk = IntegerField(primary_key=True)
                    
                    class Meta:
                        app_label = 'test_window'
                        managed = False
                
                qs = TestModel.objects.annotate(
                    rn=Window(expression=RowNumber(), order_by=[F('pk')])
                )
                # Force evaluation
                list(qs)

    def test_window_expression_unsupported_backend_get(self):
        """
        Using .get() on a queryset with Window expression on unsupported backend
        should raise NotSupportedError.
        """
        msg = 'This backend does not support window expressions.'
        with mock.patch.object(connection.features, 'supports_over_clause', False):
            with self.assertRaisesMessage(NotSupportedError, msg):
                from django.db.models import Model
                from django.db.models import IntegerField
                
                class TestModel(Model):
                    pk = IntegerField(primary_key=True)
                    
                    class Meta:
                        app_label = 'test_window_get'
                        managed = False
                
                qs = TestModel.objects.annotate(
                    rn=Window(expression=RowNumber(), order_by=[F('pk')])
                )
                qs.get()

    def test_window_expression_unsupported_backend_count(self):
        """
        Using .count() on a queryset with Window expression on unsupported backend
        should raise NotSupportedError.
        """
        msg = 'This backend does not support window expressions.'
        with mock.patch.object(connection.features, 'supports_over_clause', False):
            with self.assertRaisesMessage(NotSupportedError, msg):
                from django.db.models import Model
                from django.db.models import IntegerField
                
                class TestModel(Model):
                    pk = IntegerField(primary_key=True)
                    
                    class Meta:
                        app_label = 'test_window_count'
                        managed = False
                
                qs = TestModel.objects.annotate(
                    rn=Window(expression=RowNumber(), order_by=[F('pk')])
                )
                qs.count()

    def test_window_expression_unsupported_backend_exists(self):
        """
        Using .exists() on a queryset with Window expression on unsupported backend
        should raise NotSupportedError.
        """
        msg = 'This backend does not support window expressions.'
        with mock.patch.object(connection.features, 'supports_over_clause', False):
            with self.assertRaisesMessage(NotSupportedError, msg):
                from django.db.models import Model
                from django.db.models import IntegerField
                
                class TestModel(Model):
                    pk = IntegerField(primary_key=True)
                    
                    class Meta:
                        app_label = 'test_window_exists'
                        managed = False
                
                qs = TestModel.objects.annotate(
                    rn=Window(expression=RowNumber(), order_by=[F('pk')])
                )
                qs.exists()

    def test_window_expression_unsupported_backend_first(self):
        """
        Using .first() on a queryset with Window expression on unsupported backend
        should raise NotSupportedError.
        """
        msg = 'This backend does not support window expressions.'
        with mock.patch.object(connection.features, 'supports_over_clause', False):
            with self.assertRaisesMessage(NotSupportedError, msg):
                from django.db.models import Model
                from django.db.models import IntegerField
                
                class TestModel(Model):
                    pk = IntegerField(primary_key=True)
                    
                    class Meta:
                        app_label = 'test_window_first'
                        managed = False
                
                qs = TestModel.objects.annotate(
                    rn=Window(expression=RowNumber(), order_by=[F('pk')])
                )
                qs.first()

    def test_window_expression_unsupported_backend_last(self):
        """
        Using .last() on a queryset with Window expression on unsupported backend
        should raise NotSupportedError.
        """
        msg = 'This backend does not support window expressions.'
        with mock.patch.object(connection.features, 'supports_over_clause', False):
            with self.assertRaisesMessage(NotSupportedError, msg):
                from django.db.models import Model
                from django.db.models import IntegerField
                
                class TestModel(Model):
                    pk = IntegerField(primary_key=True)
                    
                    class Meta:
                        app_label = 'test_window_last'
                        managed = False
                
                qs = TestModel.objects.annotate(
                    rn=Window(expression=RowNumber(), order_by=[F('pk')])
                )
                qs.last()

    def test_window_expression_unsupported_backend_iteration(self):
        """
        Iterating over a queryset with Window expression on unsupported backend
        should raise NotSupportedError.
        """
        msg = 'This backend does not support window expressions.'
        with mock.patch.object(connection.features, 'supports_over_clause', False):
            with self.assertRaisesMessage(NotSupportedError, msg):
                from django.db.models import Model
                from django.db.models import IntegerField
                
                class TestModel(Model):
                    pk = IntegerField(primary_key=True)
                    
                    class Meta:
                        app_label = 'test_window_iter'
                        managed = False
                
                qs = TestModel.objects.annotate(
                    rn=Window(expression=RowNumber(), order_by=[F('pk')])
                )
                for obj in qs:
                    pass

    def test_window_expression_unsupported_backend_queryset_construction(self):
        """
        Constructing a QuerySet with a Window expression should not raise an error.
        The error should only be raised upon evaluation.
        """
        from django.db.models import Model
        from django.db.models import IntegerField
        
        class TestModel(Model):
            pk = IntegerField(primary_key=True)
            
            class Meta:
                app_label = 'test_window_construct'
                managed = False
        
        # This should not raise
        qs = TestModel.objects.annotate(
            rn=Window(expression=RowNumber(), order_by=[F('pk')])
        )
        self.assertIsNotNone(qs)

    def test_window_expression_with_frame_unsupported_backend(self):
        """
        Using a Window expression with a frame clause on unsupported backend
        should raise NotSupportedError.
        """
        msg = 'This backend does not support window expressions.'
        with mock.patch.object(connection.features, 'supports_over_clause', False):
            with self.assertRaisesMessage(NotSupportedError, msg):
                from django.db.models import Model
                from django.db.models import IntegerField
                from django.db.models.functions.window import RowNumber
                
                class TestModel(Model):
                    pk = IntegerField(primary_key=True)
                    
                    class Meta:
                        app_label = 'test_window_frame'
                        managed = False
                
                qs = TestModel.objects.annotate(
                    rn=Window(
                        expression=RowNumber(),
                        order_by=[F('pk')],
                        frame=RowNumber().frame
                    )
                )
                list(qs)

    def test_window_expression_supported_backend(self):
        """
        Using a Window expression on a backend with supports_over_clause=True
        should not raise NotSupportedError (the query may fail for other reasons
        like missing table, but not due to window support).
        """
        with mock.patch.object(connection.features, 'supports_over_clause', True):
            from django.db.models import Model
            from django.db.models import IntegerField
            
            class TestModel(Model):
                pk = IntegerField(primary_key=True)
                
                class Meta:
                    app_label = 'test_window_supported'
                    managed = False
            
            qs = TestModel.objects.annotate(
                rn=Window(expression=RowNumber(), order_by=[F('pk')])
            )
            # This should not raise NotSupportedError (may raise other errors
            # like OperationalError due to missing table, but not the window
            # support error)
            try:
                list(qs)
            except NotSupportedError as e:
                if 'does not support window expressions' in str(e):
                    self.fail('NotSupportedError raised for supported backend')
            except Exception:
                pass  # Other errors are acceptable