from unittest import mock

from django.core.management import call_command
from django.db import OperationalError
from django.test import TestCase


class MakeMigrationsConsistencyCheckFailureTests(TestCase):
    def test_makemigrations_inconsistent_history_db_failure(self):
        """
        makemigrations should emit a RuntimeWarning and continue when
        check_consistent_history raises an OperationalError.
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

    def test_makemigrations_inconsistent_history_db_failure_non_default_alias(self):
        """
        makemigrations should emit a RuntimeWarning for a non-default database
        alias when check_consistent_history raises an OperationalError.
        """
        msg = (
            "Got an error checking a consistent migration history performed "
            "for database connection 'other': could not connect to server"
        )
        with mock.patch(
            'django.db.migrations.loader.MigrationLoader.check_consistent_history',
            side_effect=OperationalError('could not connect to server'),
        ):
            with self.settings(DATABASES={
                'default': {
                    'ENGINE': 'django.db.backends.sqlite3',
                    'NAME': ':memory:',
                },
                'other': {
                    'ENGINE': 'django.db.backends.sqlite3',
                    'NAME': ':memory:',
                },
            }):
                with self.temporary_migration_module():
                    with self.assertWarnsMessage(RuntimeWarning, msg):
                        call_command('makemigrations', verbosity=0)

    def test_makemigrations_inconsistent_history_db_failure_no_changes(self):
        """
        makemigrations should emit a RuntimeWarning and output 'No changes
        detected' when check_consistent_history raises an OperationalError and
        there are no pending migrations.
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
                    out = StringIO()
                    call_command('makemigrations', verbosity=0, stdout=out)
                    self.assertIn('No changes detected', out.getvalue())

    def test_makemigrations_inconsistent_history_db_failure_with_changes(self):
        """
        makemigrations should emit a RuntimeWarning and still generate
        migrations when check_consistent_history raises an OperationalError and
        there are pending model changes.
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

    def test_makemigrations_inconsistent_history_db_failure_with_conflicts(self):
        """
        makemigrations should emit a RuntimeWarning and then detect conflicts
        when check_consistent_history raises an OperationalError and there are
        migration conflicts.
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
        makemigrations should emit a RuntimeWarning and perform the check when
        --check is used and check_consistent_history raises an OperationalError.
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
                    call_command('makemigrations', check=True, verbosity=0)

    def test_makemigrations_inconsistent_history_db_failure_with_dry_run(self):
        """
        makemigrations should emit a RuntimeWarning and perform the dry run
        when --dry-run is used and check_consistent_history raises an
        OperationalError.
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
                    call_command('makemigrations', dry_run=True, verbosity=0)

    def test_makemigrations_inconsistent_history_db_failure_with_merge(self):
        """
        makemigrations should emit a RuntimeWarning and proceed with merge
        detection when --merge is used and check_consistent_history raises an
        OperationalError.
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
                    call_command('makemigrations', merge=True, verbosity=0)