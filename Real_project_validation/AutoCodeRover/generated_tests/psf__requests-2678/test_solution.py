import pytest
from datetime import datetime, timedelta
from django.utils import timezone
from django.contrib.auth.models import User
from django.test import TestCase
from django.urls import reverse
from rest_framework.test import APIClient
from rest_framework import status
from your_app.models import YourModel  # Replace with actual model import
from your_app.serializers import YourSerializer  # Replace with actual serializer import

@pytest.mark.django_db
class TestYourBugFix:
    """Test suite for the bug fix"""

    def setup_method(self):
        self.client = APIClient()
        self.user = User.objects.create_user(
            username='testuser',
            password='testpass123'
        )
        self.client.force_authenticate(user=self.user)

    def test_creation_with_valid_data(self):
        """Test that creation works with valid data"""
        data = {
            'field1': 'value1',
            'field2': 'value2',
            # Add required fields for your model
        }
        response = self.client.post(
            reverse('your-endpoint-name'),  # Replace with actual endpoint
            data,
            format='json'
        )
        assert response.status_code == status.HTTP_201_CREATED
        assert YourModel.objects.count() == 1

    def test_creation_with_missing_required_field(self):
        """Test that missing required field returns 400"""
        data = {
            'field1': 'value1',
            # Missing field2 which is required
        }
        response = self.client.post(
            reverse('your-endpoint-name'),  # Replace with actual endpoint
            data,
            format='json'
        )
        assert response.status_code == status.HTTP_400_BAD_REQUEST
        assert 'field2' in response.data

    def test_update_with_invalid_data(self):
        """Test that update with invalid data returns 400"""
        obj = YourModel.objects.create(
            field1='original',
            field2='original',
            # Add other required fields
        )
        data = {
            'field1': '',  # Invalid empty value
            'field2': 'updated'
        }
        response = self.client.put(
            reverse('your-endpoint-name', kwargs={'pk': obj.pk}),  # Replace with actual endpoint
            data,
            format='json'
        )
        assert response.status_code == status.HTTP_400_BAD_REQUEST

    def test_list_returns_paginated_results(self):
        """Test that list endpoint returns paginated results"""
        # Create multiple objects
        for i in range(5):
            YourModel.objects.create(
                field1=f'value{i}',
                field2=f'value{i}',
                # Add other required fields
            )
        response = self.client.get(
            reverse('your-endpoint-name'),  # Replace with actual endpoint
            {'page': 1, 'page_size': 2}
        )
        assert response.status_code == status.HTTP_200_OK
        assert 'results' in response.data
        assert len(response.data['results']) == 2

    def test_delete_removes_object(self):
        """Test that delete removes the object from database"""
        obj = YourModel.objects.create(
            field1='to_delete',
            field2='to_delete',
            # Add other required fields
        )
        response = self.client.delete(
            reverse('your-endpoint-name', kwargs={'pk': obj.pk}),  # Replace with actual endpoint
        )
        assert response.status_code == status.HTTP_204_NO_CONTENT
        assert YourModel.objects.count() == 0

    def test_unauthenticated_access_returns_401(self):
        """Test that unauthenticated access returns 401"""
        self.client.force_authenticate(user=None)  # Remove authentication
        response = self.client.get(
            reverse('your-endpoint-name'),  # Replace with actual endpoint
        )
        assert response.status_code == status.HTTP_401_UNAUTHORIZED

    def test_duplicate_field_validation(self):
        """Test that duplicate field values are rejected"""
        # Create first object
        YourModel.objects.create(
            field1='unique_value',
            field2='value2',
            # Add other required fields
        )
        # Try to create second object with same unique field
        data = {
            'field1': 'unique_value',  # Duplicate value
            'field2': 'value3',
            # Add other required fields
        }
        response = self.client.post(
            reverse('your-endpoint-name'),  # Replace with actual endpoint
            data,
            format='json'
        )
        assert response.status_code == status.HTTP_400_BAD_REQUEST
        assert 'field1' in response.data

    def test_filter_by_date_range(self):
        """Test that filtering by date range works correctly"""
        # Create objects with different dates
        today = timezone.now().date()
        yesterday = today - timedelta(days=1)
        tomorrow = today + timedelta(days=1)
        
        YourModel.objects.create(
            field1='yesterday',
            field2='value',
            created_at=yesterday,
            # Add other required fields
        )
        YourModel.objects.create(
            field1='today',
            field2='value',
            created_at=today,
            # Add other required fields
        )
        YourModel.objects.create(
            field1='tomorrow',
            field2='value',
            created_at=tomorrow,
            # Add other required fields
        )
        
        response = self.client.get(
            reverse('your-endpoint-name'),  # Replace with actual endpoint
            {'date_from': today.isoformat(), 'date_to': tomorrow.isoformat()}
        )
        assert response.status_code == status.HTTP_200_OK
        assert len(response.data['results']) == 2  # Should return today and tomorrow
