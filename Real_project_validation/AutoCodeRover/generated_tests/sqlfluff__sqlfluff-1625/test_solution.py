import pytest
from datetime import datetime, timedelta
from django.utils import timezone
from django.contrib.auth.models import User
from django.test import TestCase
from your_app.models import YourModel  # Replace with actual model import

class TestYourModel(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username='testuser', password='12345')
        self.base_time = timezone.now()

    def test_model_creation_with_default_timestamp(self):
        """Test that model creates with correct default timestamp"""
        obj = YourModel.objects.create(
            user=self.user,
            title="Test Title",
            description="Test Description"
        )
        self.assertIsNotNone(obj.created_at)
        self.assertIsNotNone(obj.updated_at)
        self.assertEqual(obj.created_at, obj.updated_at)

    def test_model_update_updates_timestamp(self):
        """Test that updating model updates the updated_at timestamp"""
        obj = YourModel.objects.create(
            user=self.user,
            title="Original Title",
            description="Original Description"
        )
        original_updated_at = obj.updated_at
        
        # Wait a moment to ensure timestamp difference
        import time
        time.sleep(0.1)
        
        obj.title = "Updated Title"
        obj.save()
        
        self.assertGreater(obj.updated_at, original_updated_at)
        self.assertEqual(obj.created_at, original_updated_at)  # created_at should not change

    def test_model_ordering_by_created_at(self):
        """Test that models are ordered by created_at descending"""
        obj1 = YourModel.objects.create(
            user=self.user,
            title="First",
            description="First Description"
        )
        import time
        time.sleep(0.1)
        obj2 = YourModel.objects.create(
            user=self.user,
            title="Second",
            description="Second Description"
        )
        
        queryset = YourModel.objects.all()
        self.assertEqual(queryset[0], obj2)  # Most recent first
        self.assertEqual(queryset[1], obj1)

    def test_model_string_representation(self):
        """Test the string representation of the model"""
        obj = YourModel.objects.create(
            user=self.user,
            title="Test Title",
            description="Test Description"
        )
        expected_str = f"{obj.title} - {obj.user.username}"
        self.assertEqual(str(obj), expected_str)

    def test_model_unique_constraint(self):
        """Test that unique constraint is enforced"""
        YourModel.objects.create(
            user=self.user,
            title="Unique Title",
            description="Description 1"
        )
        with self.assertRaises(Exception):
            YourModel.objects.create(
                user=self.user,
                title="Unique Title",  # Same title should raise error
                description="Description 2"
            )

    def test_model_soft_delete_functionality(self):
        """Test soft delete functionality if applicable"""
        obj = YourModel.objects.create(
            user=self.user,
            title="Test Title",
            description="Test Description"
        )
        obj.delete()  # Assuming soft delete
        
        # Should not appear in default queryset
        self.assertFalse(YourModel.objects.filter(id=obj.id).exists())
        
        # Should appear in all objects queryset (if implemented)
        if hasattr(YourModel, 'all_objects'):
            self.assertTrue(YourModel.all_objects.filter(id=obj.id).exists())
