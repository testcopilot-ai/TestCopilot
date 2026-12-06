1. Scenario: Calling flask.redirect without an active application context
   Condition: The flask.redirect function is called when there is no current_app available (i.e., outside any application context).
   Expected behavior: The function should fall back to using werkzeug.utils.redirect directly, creating a redirect response with the specified location and status code.
   Why it exposes the issue: The issue requires that flask.redirect delegates to current_app.redirect when an app context exists. Without an app context, the function must still work correctly by using the werkzeug default, which is the fallback behavior described in the helpers.

2. Scenario: Calling flask.redirect with an active application context and default redirect behavior
   Condition: The flask.redirect function is called while inside an application context, and the app has not overridden the redirect method.
   Expected behavior: The function should call current_app.redirect, which in turn uses werkzeug.utils.redirect with the app's response_class, producing a redirect response with the correct location and default 302 status code.
   Why it exposes the issue: This scenario verifies that the new delegation mechanism works when no custom override is present, ensuring the basic integration between flask.redirect and the Flask app object is functional.

3. Scenario: Overriding the redirect method on the Flask app object
   Condition: A custom redirect method is assigned to the Flask app instance (e.g., app.redirect = custom_function), and flask.redirect is called within that app's context.
   Expected behavior: The custom redirect method should be invoked instead of the default werkzeug redirect, allowing the application to alter redirect behavior (e.g., raise an exception, log, or modify the response).
   Why it exposes the issue: The core requirement is to allow applications to override redirect behavior. This scenario directly tests that the override is respected when current_app is available.

4. Scenario: Calling flask.redirect with a custom status code inside an application context
   Condition: flask.redirect is called with a specific status code (e.g., 307) while inside an application context, and the app has not overridden redirect.
   Expected behavior: The resulting response should have the specified status code (307) and the correct location.
   Why it exposes the issue: This ensures that the delegation to current_app.redirect correctly passes the code parameter to the underlying werkzeug redirect, preserving the intended HTTP status code.

5. Scenario: Calling flask.redirect with a relative location inside an application context
   Condition: flask.redirect is called with a relative URL (e.g., "/some-path") while inside an application context.
   Expected behavior: The redirect response should have the relative location as set, and the response should be created using the app's response_class.
   Why it exposes the issue: This tests that the redirect method on the app object handles relative URLs correctly, which is important for typical web application usage and ensures the delegation does not break relative redirects.

6. Scenario: Calling flask.redirect with a non-default Response class when no app context is active
   Condition: flask.redirect is called without an application context, and a custom Response class is passed as an argument.
   Expected behavior: The function should use the provided Response class to create the redirect response, as per the werkzeug fallback behavior.
   Why it exposes the issue: This scenario verifies that the fallback path in flask.redirect correctly uses the Response parameter when current_app is None, which is part of the new function's signature and behavior described in the helpers.

7. Scenario: Calling flask.redirect with a non-default Response class when an app context is active
   Condition: flask.redirect is called with a custom Response class argument while inside an application context.
   Expected behavior: The function should ignore the provided Response class and instead use current_app.redirect, which uses the app's own response_class.
   Why it exposes the issue: This tests the documented behavior that when current_app is active, the Response parameter is not used; the app's response_class takes precedence. This is a key design decision in the new redirect implementation.