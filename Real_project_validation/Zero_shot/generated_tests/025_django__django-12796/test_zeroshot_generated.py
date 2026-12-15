import warnings
from unittest import mock

import pytest
from django.core.management import call_command
from django.db import OperationalError


@pytest.mark.django_db(transaction=True)
def test_makemigrations_skips_consistency_check_on_db_error():
    """
    Test that makemigrations does not raise an error when the database
    consistency check fails with an OperationalError, but instead issues
    a warning.
    """
    msg = (
        "Got an error checking a consistent migration history performed "
        "for database connection 'default': could not connect to server"
    )
    with mock.patch(
        'django.db.migrations.loader.MigrationLoader.check_consistent_history',
        side_effect=OperationalError('could not connect to server'),
    ):
        with pytest.warns(RuntimeWarning, match=msg):
            call_command('makemigrations', verbosity=0)


@pytest.mark.django_db(transaction=True)
def test_makemigrations_raises_on_other_db_errors():
    """
    Test that makemigrations still raises an error for database errors
    that are not OperationalError (e.g., DatabaseError).
    """
    from django.db import DatabaseError
    with mock.patch(
        'django.db.migrations.loader.MigrationLoader.check_consistent_history',
        side_effect=DatabaseError('some other error'),
    ):
        with pytest.raises(DatabaseError):
            call_command('makemigrations', verbosity=0)


@pytest.mark.django_db(transaction=True)
def test_makemigrations_continues_on_consistency_check_failure():
    """
    Test that makemigrations continues execution even if the consistency
    check fails, and does not abort the command.
    """
    with mock.patch(
        'django.db.migrations.loader.MigrationLoader.check_consistent_history',
        side_effect=OperationalError('connection refused'),
    ):
        # Should not raise an exception
        call_command('makemigrations', verbosity=0)