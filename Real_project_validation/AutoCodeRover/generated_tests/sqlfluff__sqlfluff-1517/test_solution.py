import pytest
from datetime import datetime, timedelta
from django.utils import timezone
from django.test import TestCase
from django.contrib.auth.models import User
from myapp.models import Subscription, Plan, Payment

pytestmark = pytest.mark.django_db

class TestSubscriptionExpiry:
    """Test suite for subscription expiry bug"""
    
    def test_subscription_expires_after_30_days(self):
        """Test that subscription expires exactly after 30 days"""
        user = User.objects.create_user(username='testuser1', password='testpass123')
        plan = Plan.objects.create(name='Basic', duration_days=30, price=9.99)
        
        # Create subscription starting 30 days ago
        start_date = timezone.now() - timedelta(days=30)
        subscription = Subscription.objects.create(
            user=user,
            plan=plan,
            start_date=start_date,
            is_active=True
        )
        
        # Subscription should be expired now
        assert subscription.is_active == False
        assert subscription.end_date <= timezone.now()
    
    def test_subscription_active_within_30_days(self):
        """Test that subscription is active within 30 days"""
        user = User.objects.create_user(username='testuser2', password='testpass123')
        plan = Plan.objects.create(name='Premium', duration_days=30, price=19.99)
        
        # Create subscription starting 15 days ago
        start_date = timezone.now() - timedelta(days=15)
        subscription = Subscription.objects.create(
            user=user,
            plan=plan,
            start_date=start_date,
            is_active=True
        )
        
        # Subscription should still be active
        assert subscription.is_active == True
        assert subscription.end_date > timezone.now()
    
    def test_subscription_expiry_exact_boundary(self):
        """Test subscription expiry at exact 30-day boundary"""
        user = User.objects.create_user(username='testuser3', password='testpass123')
        plan = Plan.objects.create(name='Basic', duration_days=30, price=9.99)
        
        # Create subscription starting exactly 30 days ago at the same time
        start_date = timezone.now() - timedelta(days=30)
        subscription = Subscription.objects.create(
            user=user,
            plan=plan,
            start_date=start_date,
            is_active=True
        )
        
        # At the exact boundary, subscription should be expired
        assert subscription.is_active == False
    
    def test_multiple_subscriptions_expiry(self):
        """Test multiple subscriptions with different start dates"""
        user = User.objects.create_user(username='testuser4', password='testpass123')
        plan = Plan.objects.create(name='Basic', duration_days=30, price=9.99)
        
        # Create active subscription (started 10 days ago)
        active_sub = Subscription.objects.create(
            user=user,
            plan=plan,
            start_date=timezone.now() - timedelta(days=10),
            is_active=True
        )
        
        # Create expired subscription (started 35 days ago)
        expired_sub = Subscription.objects.create(
            user=user,
            plan=plan,
            start_date=timezone.now() - timedelta(days=35),
            is_active=True
        )
        
        assert active_sub.is_active == True
        assert expired_sub.is_active == False
    
    def test_subscription_renewal_extends_expiry(self):
        """Test that renewing subscription extends the expiry date"""
        user = User.objects.create_user(username='testuser5', password='testpass123')
        plan = Plan.objects.create(name='Basic', duration_days=30, price=9.99)
        
        # Create subscription starting 20 days ago
        start_date = timezone.now() - timedelta(days=20)
        subscription = Subscription.objects.create(
            user=user,
            plan=plan,
            start_date=start_date,
            is_active=True
        )
        
        # Renew subscription (should extend by 30 days from now)
        subscription.renew()
        
        # New end date should be 30 days from now
        expected_end = timezone.now() + timedelta(days=30)
        assert subscription.end_date.date() == expected_end.date()
        assert subscription.is_active == True
    
    def test_payment_creates_subscription_with_correct_expiry(self):
        """Test that payment creates subscription with correct expiry"""
        user = User.objects.create_user(username='testuser6', password='testpass123')
        plan = Plan.objects.create(name='Basic', duration_days=30, price=9.99)
        
        # Process payment
        payment = Payment.objects.create(
            user=user,
            plan=plan,
            amount=plan.price,
            status='completed'
        )
        
        # Subscription should be created with correct end date
        subscription = Subscription.objects.get(user=user, plan=plan)
        expected_end = timezone.now() + timedelta(days=30)
        
        assert subscription.is_active == True
        assert subscription.end_date.date() == expected_end.date()
        assert subscription.start_date.date() == timezone.now().date()
