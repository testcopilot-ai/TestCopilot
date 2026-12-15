import pytest
from datetime import datetime, timedelta
from django.utils import timezone
from django.test import TestCase
from django.contrib.auth import get_user_model
from myapp.models import Subscription, Plan, Payment

User = get_user_model()

@pytest.mark.django_db
def test_subscription_expiry_date_calculation():
    user = User.objects.create(username='testuser')
    plan = Plan.objects.create(name='Monthly', duration_days=30)
    subscription = Subscription.objects.create(
        user=user,
        plan=plan,
        start_date=timezone.now().date()
    )
    expected_expiry = subscription.start_date + timedelta(days=plan.duration_days)
    assert subscription.expiry_date == expected_expiry

@pytest.mark.django_db
def test_subscription_is_active_true():
    user = User.objects.create(username='testuser2')
    plan = Plan.objects.create(name='Weekly', duration_days=7)
    subscription = Subscription.objects.create(
        user=user,
        plan=plan,
        start_date=timezone.now().date() - timedelta(days=3)
    )
    assert subscription.is_active() is True

@pytest.mark.django_db
def test_subscription_is_active_false_expired():
    user = User.objects.create(username='testuser3')
    plan = Plan.objects.create(name='Trial', duration_days=1)
    subscription = Subscription.objects.create(
        user=user,
        plan=plan,
        start_date=timezone.now().date() - timedelta(days=2)
    )
    assert subscription.is_active() is False

@pytest.mark.django_db
def test_payment_creates_subscription():
    user = User.objects.create(username='testuser4')
    plan = Plan.objects.create(name='Yearly', duration_days=365)
    payment = Payment.objects.create(
        user=user,
        plan=plan,
        amount=100.00,
        payment_date=timezone.now()
    )
    subscription = Subscription.objects.filter(user=user, plan=plan).first()
    assert subscription is not None
    assert subscription.start_date == payment.payment_date.date()

@pytest.mark.django_db
def test_subscription_auto_renewal():
    user = User.objects.create(username='testuser5')
    plan = Plan.objects.create(name='Monthly', duration_days=30)
    subscription = Subscription.objects.create(
        user=user,
        plan=plan,
        start_date=timezone.now().date() - timedelta(days=30),
        auto_renew=True
    )
    subscription.renew()
    assert subscription.start_date == timezone.now().date()
    assert subscription.expiry_date == timezone.now().date() + timedelta(days=plan.duration_days)

@pytest.mark.django_db
def test_subscription_cancellation():
    user = User.objects.create(username='testuser6')
    plan = Plan.objects.create(name='Monthly', duration_days=30)
    subscription = Subscription.objects.create(
        user=user,
        plan=plan,
        start_date=timezone.now().date(),
        auto_renew=True
    )
    subscription.cancel()
    assert subscription.auto_renew is False
    assert subscription.cancelled_at is not None

@pytest.mark.django_db
def test_multiple_subscriptions_same_user():
    user = User.objects.create(username='testuser7')
    plan1 = Plan.objects.create(name='Basic', duration_days=30)
    plan2 = Plan.objects.create(name='Premium', duration_days=60)
    sub1 = Subscription.objects.create(user=user, plan=plan1, start_date=timezone.now().date())
    sub2 = Subscription.objects.create(user=user, plan=plan2, start_date=timezone.now().date())
    assert user.subscriptions.count() == 2
    assert sub1.user == user
    assert sub2.user == user
