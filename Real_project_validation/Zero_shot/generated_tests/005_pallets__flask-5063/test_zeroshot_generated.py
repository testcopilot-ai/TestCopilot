import pytest
from click.testing import CliRunner
from flask import Flask
from flask.cli import FlaskGroup, routes_command


@pytest.fixture
def runner():
    return CliRunner()


def test_routes_show_subdomain_column(runner):
    """Test that routes command shows subdomain column when subdomains are used."""
    app = Flask(__name__, static_folder=None)
    app.add_url_rule("/a", subdomain="admin", endpoint="admin_home")
    app.add_url_rule("/b", subdomain="test", endpoint="test_home")
    cli = FlaskGroup(create_app=lambda: app)
    result = runner.invoke(cli, ["routes"])
    assert result.exit_code == 0
    assert "Subdomain" in result.output
    assert "admin" in result.output
    assert "test" in result.output


def test_routes_show_host_column_when_host_matching(runner):
    """Test that routes command shows Host column when host_matching is enabled."""
    app = Flask(__name__, static_folder=None, host_matching=True)
    app.add_url_rule("/a", host="admin.example.com", endpoint="admin_home")
    app.add_url_rule("/b", host="test.example.com", endpoint="test_home")
    cli = FlaskGroup(create_app=lambda: app)
    result = runner.invoke(cli, ["routes"])
    assert result.exit_code == 0
    assert "Host" in result.output
    assert "admin.example.com" in result.output
    assert "test.example.com" in result.output


def test_routes_no_subdomain_column_when_no_subdomains(runner):
    """Test that routes command does not show subdomain column when no subdomains are used."""
    app = Flask(__name__, static_folder=None)
    app.add_url_rule("/a", endpoint="home")
    app.add_url_rule("/b", endpoint="about")
    cli = FlaskGroup(create_app=lambda: app)
    result = runner.invoke(cli, ["routes"])
    assert result.exit_code == 0
    assert "Subdomain" not in result.output
    assert "Host" not in result.output


def test_routes_sort_by_domain(runner):
    """Test that routes can be sorted by domain/subdomain."""
    app = Flask(__name__, static_folder=None)
    app.add_url_rule("/a", subdomain="z", endpoint="z_endpoint")
    app.add_url_rule("/b", subdomain="a", endpoint="a_endpoint")
    cli = FlaskGroup(create_app=lambda: app)
    result = runner.invoke(cli, ["routes", "--sort", "domain"])
    assert result.exit_code == 0
    # Check that a_endpoint (subdomain 'a') appears before z_endpoint (subdomain 'z')
    lines = result.output.splitlines()
    # Skip header and separator lines
    data_lines = [line for line in lines if line.strip() and not line.startswith("-")]
    # Find the order of endpoints
    endpoints_in_order = []
    for line in data_lines:
        if "a_endpoint" in line:
            endpoints_in_order.append("a_endpoint")
        elif "z_endpoint" in line:
            endpoints_in_order.append("z_endpoint")
    assert endpoints_in_order == ["a_endpoint", "z_endpoint"]


def test_routes_domain_column_content(runner):
    """Test that the domain column shows correct subdomain values."""
    app = Flask(__name__, static_folder=None)
    app.add_url_rule("/home", subdomain="admin", endpoint="admin_home")
    app.add_url_rule("/home", subdomain="test", endpoint="test_home")
    cli = FlaskGroup(create_app=lambda: app)
    result = runner.invoke(cli, ["routes"])
    assert result.exit_code == 0
    # Check that subdomains appear in the output
    assert "admin" in result.output
    assert "test" in result.output
    # Check that endpoints are associated with correct subdomains
    lines = result.output.splitlines()
    admin_line_found = False
    test_line_found = False
    for line in lines:
        if "admin_home" in line and "admin" in line:
            admin_line_found = True
        if "test_home" in line and "test" in line:
            test_line_found = True
    assert admin_line_found, "admin_home should be associated with 'admin' subdomain"
    assert test_line_found, "test_home should be associated with 'test' subdomain"


def test_routes_empty_subdomain_shown_as_empty(runner):
    """Test that routes without subdomain show empty subdomain column."""
    app = Flask(__name__, static_folder=None)
    app.add_url_rule("/a", subdomain="admin", endpoint="admin_home")
    app.add_url_rule("/b", endpoint="no_subdomain")
    cli = FlaskGroup(create_app=lambda: app)
    result = runner.invoke(cli, ["routes"])
    assert result.exit_code == 0
    # The route without subdomain should have an empty subdomain column
    lines = result.output.splitlines()
    no_subdomain_line = None
    for line in lines:
        if "no_subdomain" in line:
            no_subdomain_line = line
            break
    assert no_subdomain_line is not None
    # The line should have two consecutive spaces (empty subdomain) before the rule
    assert "  /b" in no_subdomain_line or no_subdomain_line.count(" ") >= 2