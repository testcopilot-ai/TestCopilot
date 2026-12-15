import pytest
from datetime import datetime, timedelta
from django.utils import timezone
from django.test import TestCase
from django.contrib.auth.models import User
from myapp.models import Subscription, Plan, Payment

pytestmark = pytest.mark.django_db

class TestSubscriptionExpiry(TestCase):
    def test_subscription_expires_after_30_days(self):
        user = User.objects.create_user(username='testuser', password='12345')
        plan = Plan.objects.create(name='Basic', duration_days=30)
        subscription = Subscription.objects.create(
            user=user,
            plan=plan,
            start_date=timezone.now().date()
        )
        future_date = timezone.now().date() + timedelta(days=31)
        self.assertFalse(subscription.is_active_on(future_date))

    def test_subscription_active_within_period(self):
        user = User.objects.create_user(username='testuser2', password='12345')
        plan = Plan.objects.create(name='Premium', duration_days=30)
        subscription = Subscription.objects.create(
            user=user,
            plan=plan,
            start_date=timezone.now().date()
        )
        current_date = timezone.now().date()
        self.assertTrue(subscription.is_active_on(current_date))

    def test_subscription_expires_exactly_at_end_date(self):
        user = User.objects.create_user(username='testuser3', password='12345')
        plan = Plan.objects.create(name='Gold', duration_days=30)
        subscription = Subscription.objects.create(
            user=user,
            plan=plan,
            start_date=timezone.now().date()
        )
        end_date = timezone.now().date() + timedelta(days=30)
        self.assertTrue(subscription.is_active_on(end_date))

    def test_subscription_inactive_before_start(self):
        user = User.objects.create_user(username='testuser4', password='12345')
        plan = Plan.objects.create(name='Silver', duration_days=30)
        subscription = Subscription.objects.create(
            user=user,
            plan=plan,
            start_date=timezone.now().date() + timedelta(days=1)
        )
        yesterday = timezone.now().date() - timedelta(days=1)
        self.assertFalse(subscription.is_active_on(yesterday))

    def test_subscription_with_payment_extends_expiry(self):
        user = User.objects.create_user(username='testuser5', password='12345')
        plan = Plan.objects.create(name='Platinum', duration_days=30)
        subscription = Subscription.objects.create(
            user=user,
            plan=plan,
            start_date=timezone.now().date()
        )
        Payment.objects.create(
            subscription=subscription,
            amount=plan.price,
            payment_date=timezone.now().date() + timedelta(days=20)
        )
        future_date = timezone.now().date() + timedelta(days=45)
        self.assertTrue(subscription.is_active_on(future_date))

    def test_multiple_payments_extend_expiry_appropriately(self):
        user = User.objects.create_user(username='testuser6', password='12345')
        plan = Plan.objects.create(name='Enterprise', duration_days=30)
        subscription = Subscription.objects.create(
            user=user,
            plan=plan,
            start_date=timezone.now().date()
        )
        Payment.objects.create(
            subscription=subscription,
            amount=plan.price,
            payment_date=timezone.now().date() + timedelta(days=20)
        )
        Payment.objects.create(
            subscription=subscription,
            amount=plan.price,
            payment_date=timezone.now().date() + timedelta(days=50)
        )
        future_date = timezone.now().date() + timedelta(days=80)
        self.assertTrue(subscription.is_active_on(future_date))

    def test_subscription_without_payment_expires_after_initial_period(self):
        user = User.objects.create_user(username='testuser7', password='12345')
        plan = Plan.objects.create(name='Trial', duration_days=14)
        subscription = Subscription.objects.create(
            user=user,
            plan=plan,
            start_date=timezone.now().date()
        )
        future_date = timezone.now().date() + timedelta(days=15)
        self.assertFalse(subscription.is_active_on(future_date))
