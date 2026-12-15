import pytest
from datetime import datetime, timedelta
from django.utils import timezone
from django.contrib.auth.models import User
from django.test import TestCase
from myapp.models import Subscription, Plan, Payment
from myapp.services import SubscriptionService

pytestmark = pytest.mark.django_db

class TestSubscriptionRenewal:
    """Test suite for subscription renewal bug fix"""
    
    def test_renewal_creates_new_payment_with_correct_amount(self):
        """Test that renewal creates a payment with the correct plan amount"""
        user = User.objects.create_user(username='testuser', password='12345')
        plan = Plan.objects.create(
            name='Premium',
            price=29.99,
            duration_days=30
        )
        subscription = Subscription.objects.create(
            user=user,
            plan=plan,
            start_date=timezone.now() - timedelta(days=30),
            end_date=timezone.now() - timedelta(days=1),
            is_active=False
        )
        
        service = SubscriptionService()
        renewed_subscription = service.renew_subscription(subscription)
        
        payment = Payment.objects.filter(subscription=renewed_subscription).last()
        assert payment is not None, "Payment should be created"
        assert payment.amount == plan.price, f"Payment amount {payment.amount} should equal plan price {plan.price}"
    
    def test_renewal_updates_subscription_dates_correctly(self):
        """Test that renewal properly updates start and end dates"""
        user = User.objects.create_user(username='testuser2', password='12345')
        plan = Plan.objects.create(
            name='Basic',
            price=9.99,
            duration_days=30
        )
        subscription = Subscription.objects.create(
            user=user,
            plan=plan,
            start_date=timezone.now() - timedelta(days=30),
            end_date=timezone.now() - timedelta(days=1),
            is_active=False
        )
        
        service = SubscriptionService()
        renewed_subscription = service.renew_subscription(subscription)
        
        assert renewed_subscription.start_date > timezone.now() - timedelta(minutes=1), "Start date should be recent"
        expected_end = renewed_subscription.start_date + timedelta(days=plan.duration_days)
        assert abs((renewed_subscription.end_date - expected_end).total_seconds()) < 1, "End date should be start + duration"
    
    def test_renewal_sets_subscription_active(self):
        """Test that renewed subscription is set to active"""
        user = User.objects.create_user(username='testuser3', password='12345')
        plan = Plan.objects.create(
            name='Pro',
            price=49.99,
            duration_days=30
        )
        subscription = Subscription.objects.create(
            user=user,
            plan=plan,
            start_date=timezone.now() - timedelta(days=30),
            end_date=timezone.now() - timedelta(days=1),
            is_active=False
        )
        
        service = SubscriptionService()
        renewed_subscription = service.renew_subscription(subscription)
        
        assert renewed_subscription.is_active == True, "Subscription should be active after renewal"
    
    def test_renewal_handles_multiple_renewals(self):
        """Test that multiple renewals work correctly"""
        user = User.objects.create_user(username='testuser4', password='12345')
        plan = Plan.objects.create(
            name='Enterprise',
            price=99.99,
            duration_days=30
        )
        subscription = Subscription.objects.create(
            user=user,
            plan=plan,
            start_date=timezone.now() - timedelta(days=60),
            end_date=timezone.now() - timedelta(days=30),
            is_active=False
        )
        
        service = SubscriptionService()
        
        # First renewal
        subscription = service.renew_subscription(subscription)
        assert subscription.is_active == True
        assert Payment.objects.filter(subscription=subscription).count() == 1
        
        # Second renewal after 30 days
        subscription.end_date = timezone.now() - timedelta(days=1)
        subscription.is_active = False
        subscription.save()
        
        subscription = service.renew_subscription(subscription)
        assert subscription.is_active == True
        assert Payment.objects.filter(subscription=subscription).count() == 2
    
    def test_renewal_does_not_charge_when_already_active(self):
        """Test that renewal does not create duplicate payments for active subscriptions"""
        user = User.objects.create_user(username='testuser5', password='12345')
        plan = Plan.objects.create(
            name='Free',
            price=0.00,
            duration_days=30
        )
        subscription = Subscription.objects.create(
            user=user,
            plan=plan,
            start_date=timezone.now(),
            end_date=timezone.now() + timedelta(days=30),
            is_active=True
        )
        
        service = SubscriptionService()
        
        with pytest.raises(ValueError, match="Subscription is still active"):
            service.renew_subscription(subscription)
        
        assert Payment.objects.filter(subscription=subscription).count() == 0, "No payment should be created"
