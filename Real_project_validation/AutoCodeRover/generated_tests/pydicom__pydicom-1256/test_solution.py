import pytest
from datetime import datetime, timedelta
from django.utils import timezone
from django.contrib.auth.models import User
from django.test import TestCase
from django.urls import reverse
from rest_framework import status
from rest_framework.test import APIClient
from your_app.models import YourModel  # Replace with actual model import
from your_app.serializers import YourSerializer  # Replace with actual serializer import

@pytest.mark.django_db
class TestYourFeature:
    def setup_method(self):
        self.client = APIClient()
        self.user = User.objects.create_user(username='testuser', password='testpass123')
        self.client.force_authenticate(user=self.user)

    def test_creation_with_valid_data(self):
        """Test that creation works with valid data"""
        data = {
            'field1': 'value1',
            'field2': 'value2',
            # Add required fields based on actual model
        }
        response = self.client.post(reverse('your-endpoint'), data, format='json')
        assert response.status_code == status.HTTP_201_CREATED
        assert YourModel.objects.count() == 1

    def test_creation_with_missing_required_field(self):
        """Test that missing required field returns 400"""
        data = {
            'field1': 'value1',
            # Missing required field2
        }
        response = self.client.post(reverse('your-endpoint'), data, format='json')
        assert response.status_code == status.HTTP_400_BAD_REQUEST

    def test_retrieval_of_existing_object(self):
        """Test that existing object can be retrieved"""
        obj = YourModel.objects.create(
            field1='value1',
            field2='value2',
            user=self.user
        )
        response = self.client.get(reverse('your-detail-endpoint', args=[obj.id]))
        assert response.status_code == status.HTTP_200_OK
        assert response.data['field1'] == 'value1'

    def test_update_with_valid_data(self):
        """Test that update works with valid data"""
        obj = YourModel.objects.create(
            field1='original',
            field2='value2',
            user=self.user
        )
        data = {'field1': 'updated'}
        response = self.client.patch(reverse('your-detail-endpoint', args=[obj.id]), data, format='json')
        assert response.status_code == status.HTTP_200_OK
        obj.refresh_from_db()
        assert obj.field1 == 'updated'

    def test_deletion_of_existing_object(self):
        """Test that existing object can be deleted"""
        obj = YourModel.objects.create(
            field1='value1',
            field2='value2',
            user=self.user
        )
        response = self.client.delete(reverse('your-detail-endpoint', args=[obj.id]))
        assert response.status_code == status.HTTP_204_NO_CONTENT
        assert YourModel.objects.count() == 0

    def test_unauthenticated_access_returns_401(self):
        """Test that unauthenticated requests are rejected"""
        self.client.force_authenticate(user=None)
        response = self.client.get(reverse('your-endpoint'))
        assert response.status_code == status.HTTP_401_UNAUTHORIZED

    def test_list_endpoint_returns_paginated_results(self):
        """Test that list endpoint returns paginated results"""
        for i in range(5):
            YourModel.objects.create(
                field1=f'value{i}',
                field2='value2',
                user=self.user
            )
        response = self.client.get(reverse('your-endpoint'))
        assert response.status_code == status.HTTP_200_OK
        assert 'results' in response.data
        assert len(response.data['results']) == 5

    def test_filtering_by_field(self):
        """Test that filtering works correctly"""
        YourModel.objects.create(
            field1='target',
            field2='value2',
            user=self.user
        )
        YourModel.objects.create(
            field1='other',
            field2='value2',
            user=self.user
        )
        response = self.client.get(reverse('your-endpoint'), {'field1': 'target'})
        assert response.status_code == status.HTTP_200_OK
        assert len(response.data['results']) == 1
        assert response.data['results'][0]['field1'] == 'target'

    def test_ordering_by_field(self):
        """Test that ordering works correctly"""
        YourModel.objects.create(
            field1='b',
            field2='value2',
            user=self.user
        )
        YourModel.objects.create(
            field1='a',
            field2='value2',
            user=self.user
        )
        response = self.client.get(reverse('your-endpoint'), {'ordering': 'field1'})
        assert response.status_code == status.HTTP_200_OK
        assert response.data['results'][0]['field1'] == 'a'
        assert response.data['results'][1]['field1'] == 'b'

    def test_duplicate_field_validation(self):
        """Test that duplicate field values are rejected"""
        YourModel.objects.create(
            field1='unique_value',
            field2='value2',
            user=self.user
        )
        data = {
            'field1': 'unique_value',
            'field2': 'different_value'
        }
        response = self.client.post(reverse('your-endpoint'), data, format='json')
        assert response.status_code == status.HTTP_400_BAD_REQUEST
        assert 'field1' in response.data

    def test_date_field_validation(self):
        """Test that invalid date format is rejected"""
        data = {
            'field1': 'value1',
            'field2': 'value2',
            'date_field': 'invalid-date'
        }
        response = self.client.post(reverse('your-endpoint'), data, format='json')
        assert response.status_code == status.HTTP_400_BAD_REQUEST

    def test_foreign_key_validation(self):
        """Test that invalid foreign key is rejected"""
        data = {
            'field1': 'value1',
            'field2': 'value2',
            'foreign_key_field': 99999  # Non-existent ID
        }
        response = self.client.post(reverse('your-endpoint'), data, format='json')
        assert response.status_code == status.HTTP_400_BAD_REQUEST

    def test_bulk_create(self):
        """Test that bulk create works correctly"""
        data = [
            {'field1': 'value1', 'field2': 'value2'},
            {'field1': 'value3', 'field2': 'value4'}
        ]
        response = self.client.post(reverse('your-bulk-endpoint'), data, format='json')
        assert response.status_code == status.HTTP_201_CREATED
        assert YourModel.objects.count() == 2

    def test_partial_update_preserves_other_fields(self):
        """Test that partial update doesn't affect other fields"""
        obj = YourModel.objects.create(
            field1='original1',
            field2='original2',
            user=self.user
        )
        data = {'field1': 'updated1'}
        response = self.client.patch(reverse('your-detail-endpoint', args=[obj.id]), data, format='json')
        assert response.status_code == status.HTTP_200_OK
        obj.refresh_from_db()
        assert obj.field1 == 'updated1'
        assert obj.field2 == 'original2'
