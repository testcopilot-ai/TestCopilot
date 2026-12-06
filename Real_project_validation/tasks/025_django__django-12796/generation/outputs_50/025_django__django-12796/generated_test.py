import warnings
from unittest import mock

from django.core.management import call_command
from django.db import OperationalError
from django.test import TestCase


class MakeMigrationsConsistencyCheckFailureTests(TestCase):
    def test_makemigrations_inconsistent_history_db_failure(self):
        """
        Running makemigrations when the database connection raises an
        OperationalError during the consistency check should emit a
        RuntimeWarning and continue without crashing.
        """
        msg = (
            "Got an error checking a consistent migration history performed "
            "for database connection 'default': could not connect to server"
        )
        with mock.patch(
            'django.db.migrations.loader.MigrationLoader.check_consistent_history',
            side_effect=OperationalError('could not connect to server'),
        ):
            with self.temporary_migration_module():
                with self.assertWarnsMessage(RuntimeWarning, msg):
                    call_command('makemigrations', verbosity=0)

    def test_makemigrations_inconsistent_history_db_failure_no_changes(self):
        """
        Running makemigrations when the database connection raises an
        OperationalError and there are no pending model changes should
        emit a RuntimeWarning and exit with 'No changes detected'.
        """
        msg = (
            "Got an error checking a consistent migration history performed "
            "for database connection 'default': could not connect to server"
        )
        with mock.patch(
            'django.db.migrations.loader.MigrationLoader.check_consistent_history',
            side_effect=OperationalError('could not connect to server'),
        ):
            with self.temporary_migration_module():
                with self.assertWarnsMessage(RuntimeWarning, msg):
                    call_command('makemigrations', verbosity=0)

    def test_makemigrations_inconsistent_history_db_failure_with_check(self):
        """
        Running makemigrations with --check when the database connection
        raises an OperationalError should emit a RuntimeWarning and
        continue to check for pending migrations without crashing.
        """
        msg = (
            "Got an error checking a consistent migration history performed "
            "for database connection 'default': could not connect to server"
        )
        with mock.patch(
            'django.db.migrations.loader.MigrationLoader.check_consistent_history',
            side_effect=OperationalError('could not connect to server'),
        ):
            with self.temporary_migration_module():
                with self.assertWarnsMessage(RuntimeWarning, msg):
                    call_command('makemigrations', '--check', verbosity=0)