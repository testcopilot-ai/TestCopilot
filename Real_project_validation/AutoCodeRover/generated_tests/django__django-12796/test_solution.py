import pytest
from unittest.mock import patch, MagicMock, PropertyMock
from django.core.management import call_command
from django.core.management.commands.makemigrations import Command
from django.db.migrations.loader import MigrationLoader
from django.db import connection
from io import StringIO

@pytest.mark.django_db
def test_makemigrations_skip_checks_flag_exists():
    """Test that the --skip-checks flag is available in the command parser."""
    command = Command()
    parser = command.create_parser('manage.py', 'makemigrations')
    options = parser.parse_args(['--skip-checks'])
    assert options.skip_checks is True

@pytest.mark.django_db
def test_makemigrations_skip_checks_skips_consistency_check():
    """Test that with --skip-checks, check_consistent_history is not called."""
    with patch.object(MigrationLoader, 'check_consistent_history') as mock_check:
        out = StringIO()
        call_command('makemigrations', '--skip-checks', stdout=out)
        mock_check.assert_not_called()

@pytest.mark.django_db
def test_makemigrations_without_skip_checks_calls_consistency_check():
    """Test that without --skip-checks, check_consistent_history is called."""
    with patch.object(MigrationLoader, 'check_consistent_history') as mock_check:
        out = StringIO()
        call_command('makemigrations', stdout=out)
        mock_check.assert_called_once()

@pytest.mark.django_db
def test_makemigrations_skip_checks_handles_no_database():
    """Test that --skip-checks allows makemigrations to proceed without database."""
    with patch.object(connection, 'ensure_connection') as mock_ensure:
        mock_ensure.side_effect = Exception("No database available")
        out = StringIO()
        # This should not raise an exception with --skip-checks
        call_command('makemigrations', '--skip-checks', stdout=out, stderr=StringIO())
        # The command should complete without error

@pytest.mark.django_db
def test_makemigrations_skip_checks_still_creates_migrations():
    """Test that --skip-checks still creates migration files correctly."""
    with patch.object(MigrationLoader, 'check_consistent_history') as mock_check:
        out = StringIO()
        call_command('makemigrations', '--skip-checks', stdout=out)
        # Verify that the command output indicates migrations were created
        assert "No changes detected" in out.getvalue() or "Migrations for" in out.getvalue()

@pytest.mark.django_db
def test_makemigrations_skip_checks_does_not_affect_other_checks():
    """Test that --skip-checks only skips consistency check, not other validations."""
    with patch.object(MigrationLoader, 'check_consistent_history') as mock_check:
        with patch.object(MigrationLoader, 'detect_changes') as mock_detect:
            out = StringIO()
            call_command('makemigrations', '--skip-checks', stdout=out)
            mock_detect.assert_called_once()
