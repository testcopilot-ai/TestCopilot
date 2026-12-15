import os
import subprocess
from unittest import mock

import django
from django.db.backends.postgresql.client import DatabaseClient


class TestPostgreSQLClientSSL:
    """Test that SSL parameters are passed to psql via environment variables."""

    def _run_it(self, dbinfo):
        """
        Run runshell_db with mocked subprocess.run.
        Returns (command_line_args, pg_env_dict).
        """
        self.subprocess_args = None
        self.pg_env = {}

        def _mock_subprocess_run(*args, env=os.environ, **kwargs):
            self.subprocess_args = list(*args)
            # Collect all PG* environment variables
            self.pg_env = {key: env[key] for key in env if key.startswith('PG')}
            return subprocess.CompletedProcess(self.subprocess_args, 0)

        with mock.patch('subprocess.run', new=_mock_subprocess_run):
            DatabaseClient.runshell_db(dbinfo)
        return self.subprocess_args, self.pg_env

    def test_ssl_parameters_passed(self):
        """SSL parameters should be set as environment variables."""
        dbinfo = {
            'database': 'testdb',
            'user': 'testuser',
            'host': 'testhost',
            'port': '5432',
            'sslmode': 'verify-full',
            'sslrootcert': '/etc/ssl/certs/ca-certificates.crt',
            'sslcert': '/home/user/.postgresql/postgresql.crt',
            'sslkey': '/home/user/.postgresql/postgresql.key',
        }
        args, pg_env = self._run_it(dbinfo)

        # Verify command line is correct
        assert args == ['psql', '-U', 'testuser', '-h', 'testhost', '-p', '5432', 'testdb']

        # Verify all SSL environment variables are set
        assert pg_env.get('PGSSLMODE') == 'verify-full'
        assert pg_env.get('PGSSLROOTCERT') == '/etc/ssl/certs/ca-certificates.crt'
        assert pg_env.get('PGSSLCERT') == '/home/user/.postgresql/postgresql.crt'
        assert pg_env.get('PGSSLKEY') == '/home/user/.postgresql/postgresql.key'

    def test_ssl_parameters_not_set(self):
        """When no SSL parameters are provided, no PGSSL* env vars should be set."""
        dbinfo = {
            'database': 'testdb',
            'user': 'testuser',
            'host': 'testhost',
            'port': '5432',
        }
        args, pg_env = self._run_it(dbinfo)

        # Verify command line is correct
        assert args == ['psql', '-U', 'testuser', '-h', 'testhost', '-p', '5432', 'testdb']

        # No SSL environment variables should be set
        ssl_keys = [key for key in pg_env if key.startswith('PGSSL')]
        assert ssl_keys == []

    def test_ssl_partial_parameters(self):
        """Only provided SSL parameters should be set."""
        dbinfo = {
            'database': 'testdb',
            'user': 'testuser',
            'host': 'testhost',
            'port': '5432',
            'sslmode': 'require',
            'sslcert': '/home/user/.postgresql/postgresql.crt',
        }
        args, pg_env = self._run_it(dbinfo)

        # Verify command line is correct
        assert args == ['psql', '-U', 'testuser', '-h', 'testhost', '-p', '5432', 'testdb']

        # Only provided SSL parameters should be set
        assert pg_env.get('PGSSLMODE') == 'require'
        assert pg_env.get('PGSSLCERT') == '/home/user/.postgresql/postgresql.crt'
        assert 'PGSSLROOTCERT' not in pg_env
        assert 'PGSSLKEY' not in pg_env