import pytest
from flask import Flask, redirect

def test_redirect_no_app():
    """Calling flask.redirect without an active application context should fall back to werkzeug.utils.redirect."""
    response = redirect("https://localhost", 307)
    assert response.location == "https://localhost"
    assert response.status_code == 307

def test_redirect_with_app():
    """Calling flask.redirect within an active application context where the app's redirect method is overridden should call the overridden method."""
    app = Flask(__name__)
    
    def custom_redirect(location, code=302):
        raise ValueError

    app.redirect = custom_redirect

    with app.app_context(), pytest.raises(ValueError):
        redirect("other")