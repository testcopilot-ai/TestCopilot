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