import pytest
from datetime import datetime, timedelta
from django.utils import timezone
from django.test import TestCase
from django.contrib.auth.models import User
from your_app.models import YourModel  # Replace with actual model import

class TestYourModel(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username='testuser', password='12345')
        self.base_time = timezone.now()

    def test_expired_item_returns_true(self):
        """Test that expired items return True for is_expired"""
        expired_time = self.base_time - timedelta(days=1)
        item = YourModel.objects.create(
            user=self.user,
            expiration_date=expired_time,
            created_at=self.base_time
        )
        assert item.is_expired() is True

    def test_future_expiration_returns_false(self):
        """Test that items with future expiration return False"""
        future_time = self.base_time + timedelta(days=1)
        item = YourModel.objects.create(
            user=self.user,
            expiration_date=future_time,
            created_at=self.base_time
        )
        assert item.is_expired() is False

    def test_exact_expiration_time_returns_true(self):
        """Test that items expiring exactly now return True"""
        item = YourModel.objects.create(
            user=self.user,
            expiration_date=self.base_time,
            created_at=self.base_time
        )
        assert item.is_expired() is True

    def test_no_expiration_date_returns_false(self):
        """Test that items without expiration date return False"""
        item = YourModel.objects.create(
            user=self.user,
            expiration_date=None,
            created_at=self.base_time
        )
        assert item.is_expired() is False

    def test_multiple_items_expiration_check(self):
        """Test expiration check for multiple items"""
        expired_item = YourModel.objects.create(
            user=self.user,
            expiration_date=self.base_time - timedelta(hours=1),
            created_at=self.base_time
        )
        valid_item = YourModel.objects.create(
            user=self.user,
            expiration_date=self.base_time + timedelta(hours=1),
            created_at=self.base_time
        )
        assert expired_item.is_expired() is True
        assert valid_item.is_expired() is False

    def test_expiration_with_timezone_awareness(self):
        """Test expiration check with timezone-aware datetime"""
        utc_time = timezone.now()
        item = YourModel.objects.create(
            user=self.user,
            expiration_date=utc_time - timedelta(seconds=1),
            created_at=utc_time
        )
        assert item.is_expired() is True

    def test_expiration_edge_case_midnight(self):
        """Test expiration at midnight boundary"""
        midnight = self.base_time.replace(hour=0, minute=0, second=0, microsecond=0)
        item = YourModel.objects.create(
            user=self.user,
            expiration_date=midnight,
            created_at=midnight
        )
        assert item.is_expired() is True
