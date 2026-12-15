import pytest
from flask import Flask
from flask.testing import FlaskClient
from app import create_app  # Assuming the app factory is in app.py
from app.blueprints.admin import admin_blueprint
from app.blueprints.test_subdomain import test_subdomain_blueprint


@pytest.fixture
def app():
    """Create and configure a Flask app for testing."""
    app = create_app()
    app.config['SERVER_NAME'] = 'test.local'
    app.config['TESTING'] = True
    
    # Register blueprints with subdomains
    app.register_blueprint(admin_blueprint, url_prefix='', subdomain='admin')
    app.register_blueprint(test_subdomain_blueprint, url_prefix='', subdomain='test')
    
    return app


@pytest.fixture
def client(app):
    """A test client for the app."""
    return app.test_client()


def test_routes_include_domain_column(app):
    """Test that the flask routes output includes a Domain column."""
    runner = app.test_cli_runner()
    result = runner.invoke(args=['routes'])
    output = result.output
    
    # Check that the header includes Domain
    assert 'Domain' in output, "Routes output should include a Domain column"
    assert 'admin.test.local' in output, "Routes output should show admin subdomain"
    assert 'test.test.local' in output, "Routes output should show test subdomain"
    assert 'test.local' in output, "Routes output should show default domain"


def test_admin_routes_have_correct_domain(app):
    """Test that admin blueprint routes show admin.test.local domain."""
    runner = app.test_cli_runner()
    result = runner.invoke(args=['routes'])
    output = result.output
    
    # Find admin routes and verify domain
    lines = output.split('\n')
    admin_routes = [line for line in lines if 'admin_blueprint' in line]
    
    for route_line in admin_routes:
        assert 'admin.test.local' in route_line, f"Admin route should show admin.test.local domain: {route_line}"


def test_test_subdomain_routes_have_correct_domain(app):
    """Test that test subdomain blueprint routes show test.test.local domain."""
    runner = app.test_cli_runner()
    result = runner.invoke(args=['routes'])
    output = result.output
    
    # Find test subdomain routes and verify domain
    lines = output.split('\n')
    test_routes = [line for line in lines if 'test_subdomain_blueprint' in line]
    
    for route_line in test_routes:
        assert 'test.test.local' in route_line, f"Test subdomain route should show test.test.local domain: {route_line}"


def test_static_route_has_default_domain(app):
    """Test that static route shows the default domain (test.local)."""
    runner = app.test_cli_runner()
    result = runner.invoke(args=['routes'])
    output = result.output
    
    # Find static route and verify domain
    lines = output.split('\n')
    static_routes = [line for line in lines if 'static' in line and 'GET' in line]
    
    for route_line in static_routes:
        assert 'test.local' in route_line, f"Static route should show default domain test.local: {route_line}"
        assert 'admin.test.local' not in route_line, "Static route should not show admin subdomain"
        assert 'test.test.local' not in route_line, "Static route should not show test subdomain"


def test_routes_output_format(app):
    """Test that the routes output has the correct column order and format."""
    runner = app.test_cli_runner()
    result = runner.invoke(args=['routes'])
    output = result.output
    
    # Check the header format
    lines = output.strip().split('\n')
    header_line = lines[0] if lines else ''
    
    # Verify Domain column appears before Endpoint
    domain_index = header_line.find('Domain')
    endpoint_index = header_line.find('Endpoint')
    methods_index = header_line.find('Methods')
    rule_index = header_line.find('Rule')
    
    assert domain_index != -1, "Domain column should exist"
    assert endpoint_index != -1, "Endpoint column should exist"
    assert methods_index != -1, "Methods column should exist"
    assert rule_index != -1, "Rule column should exist"
    
    # Domain should come before Endpoint
    assert domain_index < endpoint_index, "Domain column should appear before Endpoint column"


def test_all_routes_have_domain_assigned(app):
    """Test that every route in the output has a domain assigned."""
    runner = app.test_cli_runner()
    result = runner.invoke(args=['routes'])
    output = result.output
    
    lines = output.strip().split('\n')
    # Skip header and separator lines
    data_lines = [line for line in lines if line.strip() and not line.startswith('---') and not line.startswith('Domain')]
    
    for line in data_lines:
        # Each data line should contain a domain (either test.local, admin.test.local, or test.test.local)
        has_domain = any(domain in line for domain in ['test.local', 'admin.test.local', 'test.test.local'])
        assert has_domain, f"Route line missing domain assignment: {line}"
