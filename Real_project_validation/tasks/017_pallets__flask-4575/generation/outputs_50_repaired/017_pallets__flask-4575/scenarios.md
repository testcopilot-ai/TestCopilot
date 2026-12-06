1. Condition: Calling flask.redirect without an active application context.
   Expected behavior: The redirect should fall back to werkzeug.utils.redirect and return a response with the correct location and status code.
   Why it exposes the issue: In the buggy version, flask.redirect is imported directly from werkzeug.utils, so it always uses werkzeug's redirect regardless of context. The fix adds a new redirect function in helpers.py that checks for current_app and delegates to the app's redirect method if available. This scenario tests the fallback path when no app context exists.

2. Condition: Calling flask.redirect within an active application context where the app's redirect method has been overridden to raise an exception.
   Expected behavior: The overridden redirect method should be called, resulting in the exception being raised.
   Why it exposes the issue: In the buggy version, flask.redirect is the werkzeug function and ignores any app-level redirect override. The fix ensures that when current_app is available, flask.redirect calls current_app.redirect, which can be overridden by the application. This scenario verifies that the override is respected.

3. Condition: Calling flask.redirect within an active application context where the app's redirect method returns a custom response class.
   Expected behavior: The redirect response should use the app's response_class, not the default werkzeug response class.
   Why it exposes the issue: The buggy version always uses werkzeug's redirect, which uses its own response class. The fix allows the app to control the response class via its redirect method. This scenario verifies that the app's response_class is used when an app context is active.

4. Condition: Calling flask.redirect with a custom status code (e.g., 307) without an application context.
   Expected behavior: The redirect should use the specified status code and return a response with that status code.
   Why it exposes the issue: The buggy version's redirect (from werkzeug) supports custom status codes, but the fix must ensure the new flask.redirect function also passes the code parameter correctly when falling back to werkzeug. This scenario verifies that the fallback path handles the code parameter properly.

5. Condition: Calling flask.redirect with a relative URL (e.g., "/other") within an application context where the app's redirect method is overridden.
   Expected behavior: The overridden redirect method should receive the relative URL and the default code (302).
   Why it exposes the issue: The buggy version ignores the app's redirect method entirely. The fix must ensure that the app's redirect method is called with the correct arguments when an app context is active. This scenario verifies that the delegation works for relative URLs.

6. Condition: Calling flask.redirect without an application context and without passing a Response class argument.
   Expected behavior: The redirect should use werkzeug's default response class and succeed.
   Why it exposes the issue: The new flask.redirect function in helpers.py has a Response parameter that defaults to None. When current_app is not available, it calls _wz_redirect with Response=None, which should use werkzeug's default. This scenario verifies that the fallback works correctly when no Response class is provided.