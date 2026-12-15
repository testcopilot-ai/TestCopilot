import pytest
from datetime import datetime, timedelta
from django.utils import timezone
from django.test import TestCase
from myapp.models import Subscription, User

@pytest.mark.django_db
def test_subscription_expiry_date_calculation():
    user = User.objects.create(username='testuser')
    subscription = Subscription.objects.create(
        user=user,
        start_date=timezone.now().date(),
        duration_days=30
    )
    expected_expiry = subscription.start_date + timedelta(days=30)
    assert subscription.expiry_date == expected_expiry

@pytest.mark.django_db
def test_subscription_is_active_true():
    user = User.objects.create(username='testuser')
    subscription = Subscription.objects.create(
        user=user,
        start_date=timezone.now().date() - timedelta(days=10),
        duration_days=30
    )
    assert subscription.is_active() is True

@pytest.mark.django_db
def test_subscription_is_active_false_expired():
    user = User.objects.create(username='testuser')
    subscription = Subscription.objects.create(
        user=user,
        start_date=timezone.now().date() - timedelta(days=40),
        duration_days=30
    )
    assert subscription.is_active() is False

@pytest.mark.django_db
def test_subscription_is_active_future_start():
    user = User.objects.create(username='testuser')
    subscription = Subscription.objects.create(
        user=user,
        start_date=timezone.now().date() + timedelta(days=5),
        duration_days=30
    )
    assert subscription.is_active() is False

@pytest.mark.django_db
def test_subscription_renewal():
    user = User.objects.create(username='testuser')
    subscription = Subscription.objects.create(
        user=user,
        start_date=timezone.now().date() - timedelta(days=20),
        duration_days=30
    )
    subscription.renew(days=30)
    expected_expiry = subscription.start_date + timedelta(days=60)
    assert subscription.expiry_date == expected_expiry
    assert subscription.is_active() is True

@pytest.mark.django_db
def test_subscription_multiple_renewals():
    user = User.objects.create(username='testuser')
    subscription = Subscription.objects.create(
        user=user,
        start_date=timezone.now().date() - timedelta(days=100),
        duration_days=30
    )
    subscription.renew(days=30)
    subscription.renew(days=30)
    expected_expiry = subscription.start_date + timedelta(days=160)
    assert subscription.expiry_date == expected_expiry
    assert subscription.is_active() is True

@pytest.mark.django_db
def test_subscription_zero_duration():
    user = User.objects.create(username='testuser')
    subscription = Subscription.objects.create(
        user=user,
        start_date=timezone.now().date(),
        duration_days=0
    )
    assert subscription.expiry_date == subscription.start_date
    assert subscription.is_active() is False

@pytest.mark.django_db
def test_subscription_negative_duration():
    user = User.objects.create(username='testuser')
    subscription = Subscription.objects.create(
        user=user,
        start_date=timezone.now().date(),
        duration_days=-10
    )
    assert subscription.expiry_date == subscription.start_date - timedelta(days=10)
    assert subscription.is_active() is False
