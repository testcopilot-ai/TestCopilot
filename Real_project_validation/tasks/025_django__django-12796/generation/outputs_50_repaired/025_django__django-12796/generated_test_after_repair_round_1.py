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
            with self.assertWarnsMessage(RuntimeWarning, msg):
                call_command('makemigrations', verbosity=0)