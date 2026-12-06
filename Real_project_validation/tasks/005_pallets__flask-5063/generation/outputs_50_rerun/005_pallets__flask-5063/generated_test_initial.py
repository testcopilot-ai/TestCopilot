import pytest
from click.testing import CliRunner
from flask import Flask
from flask.cli import FlaskGroup, routes_command

class TestRoutesSubdomainHost:
    @pytest.fixture
    def runner(self):
        return CliRunner()

    def test_subdomain_column_present(self, runner):
        """Scenario 1: Routes with subdomains should show Subdomain column."""
        app = Flask(__name__, static_folder=None)
        app.add_url_rule("/a", subdomain="admin", endpoint="admin_a")
        app.add_url_rule("/b", subdomain="test", endpoint="test_b")
        cli = FlaskGroup(create_app=lambda: app)
        result = runner.invoke(cli, ["routes"])
        assert result.exit_code == 0
        assert "Subdomain" in result.output
        # Check that subdomain values appear in output
        assert "admin" in result.output
        assert "test" in result.output

    def test_host_column_present(self, runner):
        """Scenario 2: Routes with hosts should show Host column."""
        app = Flask(__name__, static_folder=None, host_matching=True)
        app.add_url_rule("/a", host="admin.example.com", endpoint="admin_a")
        app.add_url_rule("/b", host="test.example.com", endpoint="test_b")
        cli = FlaskGroup(create_app=lambda: app)
        result = runner.invoke(cli, ["routes"])
        assert result.exit_code == 0
        assert "Host" in result.output
        assert "admin.example.com" in result.output
        assert "test.example.com" in result.output

    def test_no_domain_column_when_no_subdomain_or_host(self, runner):
        """Scenario 3: No subdomain/host routes should not show Subdomain/Host column."""
        app = Flask(__name__, static_folder=None)
        app.add_url_rule("/", endpoint="index")
        app.add_url_rule("/about", endpoint="about")
        cli = FlaskGroup(create_app=lambda: app)
        result = runner.invoke(cli, ["routes"])
        assert result.exit_code == 0
        assert "Subdomain" not in result.output
        assert "Host" not in result.output
        # Should still have standard columns
        assert "Endpoint" in result.output
        assert "Methods" in result.output
        assert "Rule" in result.output

    def test_mixed_subdomain_and_no_subdomain(self, runner):
        """Scenario 4: Mix of routes with and without subdomains."""
        app = Flask(__name__, static_folder=None)
        app.add_url_rule("/admin", subdomain="admin", endpoint="admin_home")
        app.add_url_rule("/public", endpoint="public_home")
        cli = FlaskGroup(create_app=lambda: app)
        result = runner.invoke(cli, ["routes"])
        assert result.exit_code == 0
        assert "Subdomain" in result.output
        # The route without subdomain should have empty subdomain column
        lines = result.output.splitlines()
        # Find the line for public_home (should have empty subdomain)
        public_line = [line for line in lines if "public_home" in line]
        assert len(public_line) > 0
        # The subdomain column should be empty for public_home
        # We check that the line doesn't contain "admin" (the other subdomain)
        assert "admin" not in public_line[0]

    def test_sort_by_domain_with_subdomains(self, runner):
        """Scenario 5: Sort by domain with subdomains."""
        app = Flask(__name__, static_folder=None)
        app.add_url_rule("/z", subdomain="zebra", endpoint="zebra")
        app.add_url_rule("/a", subdomain="alpha", endpoint="alpha")
        cli = FlaskGroup(create_app=lambda: app)
        result = runner.invoke(cli, ["routes", "--sort", "domain"])
        assert result.exit_code == 0
        # alpha should come before zebra alphabetically
        alpha_index = result.output.index("alpha")
        zebra_index = result.output.index("zebra")
        assert alpha_index < zebra_index

    def test_sort_by_domain_with_hosts(self, runner):
        """Scenario 6: Sort by domain with hosts."""
        app = Flask(__name__, static_folder=None, host_matching=True)
        app.add_url_rule("/z", host="zebra.example.com", endpoint="zebra")
        app.add_url_rule("/a", host="alpha.example.com", endpoint="alpha")
        cli = FlaskGroup(create_app=lambda: app)
        result = runner.invoke(cli, ["routes", "--sort", "domain"])
        assert result.exit_code == 0
        alpha_index = result.output.index("alpha.example.com")
        zebra_index = result.output.index("zebra.example.com")
        assert alpha_index < zebra_index

    def test_blueprint_subdomains(self, runner):
        """Scenario 7: Blueprints with different subdomains."""
        from flask import Blueprint
        admin_bp = Blueprint("admin", __name__, subdomain="admin")
        test_bp = Blueprint("test", __name__, subdomain="test")

        @admin_bp.route("/home")
        def admin_home():
            return "admin"

        @test_bp.route("/home")
        def test_home():
            return "test"

        app = Flask(__name__, static_folder=None)
        app.register_blueprint(admin_bp)
        app.register_blueprint(test_bp)
        cli = FlaskGroup(create_app=lambda: app)
        result = runner.invoke(cli, ["routes"])
        assert result.exit_code == 0
        assert "Subdomain" in result.output
        assert "admin" in result.output
        assert "test" in result.output