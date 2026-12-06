import warnings
from unittest import mock

from django.core.management import call_command
from django.db import OperationalError
from django.test import TestCase, override_settings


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
                    out = self.captureOutput()
                    call_command('makemigrations', verbosity=0)
                    self.assertIn('No changes detected', out.getvalue())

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

    def test_makemigrations_inconsistent_history_db_failure_non_default(self):
        """
        Running makemigrations when the database connection raises an
        OperationalError for a non-default database alias should emit a
        RuntimeWarning specific to that alias and continue.
        """
        msg = (
            "Got an error checking a consistent migration history performed "
            "for database connection 'other': could not connect to server"
        )
        with mock.patch(
            'django.db.migrations.loader.MigrationLoader.check_consistent_history',
            side_effect=OperationalError('could not connect to server'),
        ):
            with self.temporary_migration_module():
                with self.assertWarnsMessage(RuntimeWarning, msg):
                    call_command('makemigrations', '--database', 'other', verbosity=0)

    def test_makemigrations_consistency_check_normal(self):
        """
        Running makemigrations when the database is reachable and has
        consistent migration history should not emit any warning and
        proceed normally.
        """
        with self.temporary_migration_module():
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                call_command('makemigrations', verbosity=0)
                # No RuntimeWarning about consistency check failure
                self.assertFalse(
                    any(
                        issubclass(warning.category, RuntimeWarning)
                        and 'consistency' in str(warning.message).lower()
                        for warning in w
                    )
                )

    def test_makemigrations_inconsistent_history_db_failure_with_conflicts(self):
        """
        Running makemigrations when the database connection raises an
        OperationalError and there are conflicting migrations should
        first emit a RuntimeWarning, then detect conflicts and report
        them without crashing.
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
                    # Simulate a scenario with conflicts by patching
                    # detect_conflicts to return a conflict
                    with mock.patch(
                        'django.db.migrations.loader.MigrationLoader.detect_conflicts',
                        return_value={'test_app': {'test_migration': 'conflict'}},
                    ):
                        with self.assertRaises(SystemExit):
                            call_command('makemigrations', verbosity=0)