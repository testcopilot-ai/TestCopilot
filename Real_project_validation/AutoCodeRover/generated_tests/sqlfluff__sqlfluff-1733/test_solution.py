import pytest
from datetime import datetime, timedelta
from django.utils import timezone
from django.test import TestCase
from django.contrib.auth.models import User
from myapp.models import Subscription, Plan, Payment
from myapp.services import SubscriptionService

pytestmark = pytest.mark.django_db

class TestSubscriptionService:
    
    def test_activate_subscription_sets_correct_end_date(self):
        user = User.objects.create_user(username='testuser', password='12345')
        plan = Plan.objects.create(name='Monthly', duration_days=30, price=9.99)
        subscription = Subscription.objects.create(
            user=user,
            plan=plan,
            status='pending',
            start_date=None,
            end_date=None
        )
        
        service = SubscriptionService()
        service.activate_subscription(subscription)
        
        expected_end_date = timezone.now().date() + timedelta(days=30)
        assert subscription.end_date == expected_end_date
        assert subscription.status == 'active'
        assert subscription.start_date == timezone.now().date()

    def test_renew_subscription_extends_end_date_correctly(self):
        user = User.objects.create_user(username='testuser2', password='12345')
        plan = Plan.objects.create(name='Yearly', duration_days=365, price=99.99)
        start_date = timezone.now().date() - timedelta(days=30)
        end_date = timezone.now().date() + timedelta(days=335)
        subscription = Subscription.objects.create(
            user=user,
            plan=plan,
            status='active',
            start_date=start_date,
            end_date=end_date
        )
        
        service = SubscriptionService()
        service.renew_subscription(subscription)
        
        expected_end_date = end_date + timedelta(days=365)
        assert subscription.end_date == expected_end_date
        assert subscription.status == 'active'

    def test_cancel_subscription_sets_status_correctly(self):
        user = User.objects.create_user(username='testuser3', password='12345')
        plan = Plan.objects.create(name='Weekly', duration_days=7, price=4.99)
        subscription = Subscription.objects.create(
            user=user,
            plan=plan,
            status='active',
            start_date=timezone.now().date(),
            end_date=timezone.now().date() + timedelta(days=7)
        )
        
        service = SubscriptionService()
        service.cancel_subscription(subscription)
        
        assert subscription.status == 'cancelled'
        assert subscription.cancelled_at is not None

    def test_get_active_subscriptions_returns_only_active(self):
        user = User.objects.create_user(username='testuser4', password='12345')
        plan = Plan.objects.create(name='Monthly', duration_days=30, price=9.99)
        
        active_sub = Subscription.objects.create(
            user=user,
            plan=plan,
            status='active',
            start_date=timezone.now().date(),
            end_date=timezone.now().date() + timedelta(days=30)
        )
        cancelled_sub = Subscription.objects.create(
            user=user,
            plan=plan,
            status='cancelled',
            start_date=timezone.now().date() - timedelta(days=10),
            end_date=timezone.now().date() + timedelta(days=20)
        )
        expired_sub = Subscription.objects.create(
            user=user,
            plan=plan,
            status='expired',
            start_date=timezone.now().date() - timedelta(days=60),
            end_date=timezone.now().date() - timedelta(days=30)
        )
        
        service = SubscriptionService()
        active_subscriptions = service.get_active_subscriptions(user)
        
        assert active_sub in active_subscriptions
        assert cancelled_sub not in active_subscriptions
        assert expired_sub not in active_subscriptions
        assert len(active_subscriptions) == 1

    def test_process_payment_updates_subscription_status(self):
        user = User.objects.create_user(username='testuser5', password='12345')
        plan = Plan.objects.create(name='Monthly', duration_days=30, price=9.99)
        subscription = Subscription.objects.create(
            user=user,
            plan=plan,
            status='pending',
            start_date=None,
            end_date=None
        )
        
        payment = Payment.objects.create(
            user=user,
            subscription=subscription,
            amount=9.99,
            status='completed'
        )
        
        service = SubscriptionService()
        service.process_payment(payment)
        
        subscription.refresh_from_db()
        assert subscription.status == 'active'
        assert subscription.start_date == timezone.now().date()
        assert subscription.end_date == timezone.now().date() + timedelta(days=30)

    def test_check_expired_subscriptions_deactivates_them(self):
        user = User.objects.create_user(username='testuser6', password='12345')
        plan = Plan.objects.create(name='Monthly', duration_days=30, price=9.99)
        
        expired_sub = Subscription.objects.create(
            user=user,
            plan=plan,
            status='active',
            start_date=timezone.now().date() - timedelta(days=60),
            end_date=timezone.now().date() - timedelta(days=30)
        )
        active_sub = Subscription.objects.create(
            user=user,
            plan=plan,
            status='active',
            start_date=timezone.now().date(),
            end_date=timezone.now().date() + timedelta(days=30)
        )
        
        service = SubscriptionService()
        service.check_expired_subscriptions()
        
        expired_sub.refresh_from_db()
        active_sub.refresh_from_db()
        
        assert expired_sub.status == 'expired'
        assert active_sub.status == 'active'
