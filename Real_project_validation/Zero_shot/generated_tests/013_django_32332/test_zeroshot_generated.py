import pytest
from django.db import models
from django.test import TestCase


class Parent(models.Model):
    id = models.CharField(primary_key=True, max_length=50)
    name = models.CharField(max_length=50)

    class Meta:
        app_label = "test_app"


class Child(models.Model):
    parent = models.ForeignKey(Parent, on_delete=models.CASCADE)
    name = models.CharField(max_length=50)

    class Meta:
        app_label = "test_app"


@pytest.mark.django_db
def test_child_save_preserves_parent_fk_with_non_numeric_pk():
    parent = Parent.objects.create(id="parent-abc", name="parent")
    child = Child.objects.create(parent=parent, name="child")

    child.name = "child-updated"
    child.save()

    child.refresh_from_db()
    assert child.parent_id == "parent-abc"
    assert child.parent == parent


@pytest.mark.django_db
def test_child_save_after_parent_save_preserves_fk():
    parent = Parent.objects.create(id="non-numeric-pk", name="parent")
    parent.name = "parent-updated"
    parent.save()

    child = Child.objects.create(parent=parent, name="child")
    child.name = "child-updated"
    child.save()

    child.refresh_from_db()
    assert child.parent_id == "non-numeric-pk"
    assert child.parent.name == "parent-updated"