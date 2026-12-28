import pytest

from django import forms
from django.core.exceptions import ValidationError


class SimpleModel:
    def __init__(self, pk, name):
        self.pk = pk
        self.name = name

    def __str__(self):
        return self.name


class SimpleModelChoiceField(forms.ModelChoiceField):
    def to_python(self, value):
        if value in self.empty_values:
            return None
        try:
            key = self.to_field_name or "pk"
            return self.queryset.get(**{key: value})
        except (ValueError, TypeError, self.queryset.model.DoesNotExist):
            raise ValidationError(
                self.error_messages["invalid_choice"],
                code="invalid_choice",
                params={"value": value},
            )


class TestModelChoiceFieldInvalidChoiceParams:
    def test_invalid_choice_error_includes_submitted_value(self):
        queryset = [SimpleModel(1, "one"), SimpleModel(2, "two")]

        class FakeQuerySet:
            model = SimpleModel

            def get(self, **kwargs):
                for obj in queryset:
                    if obj.pk == kwargs.get("pk"):
                        return obj
                raise SimpleModel.DoesNotExist

        field = SimpleModelChoiceField(queryset=FakeQuerySet())

        with pytest.raises(ValidationError) as exc_info:
            field.clean("999")

        error = exc_info.value
        assert error.code == "invalid_choice"
        assert "999" in str(error)
        assert error.params == {"value": "999"}

    def test_invalid_choice_error_includes_non_numeric_value(self):
        queryset = [SimpleModel(1, "one")]

        class FakeQuerySet:
            model = SimpleModel

            def get(self, **kwargs):
                for obj in queryset:
                    if obj.pk == kwargs.get("pk"):
                        return obj
                raise SimpleModel.DoesNotExist

        field = SimpleModelChoiceField(queryset=FakeQuerySet())

        with pytest.raises(ValidationError) as exc_info:
            field.clean("not-a-valid-pk")

        error = exc_info.value
        assert error.code == "invalid_choice"
        assert "not-a-valid-pk" in str(error)
        assert error.params == {"value": "not-a-valid-pk"}