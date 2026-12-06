1. Condition: Register the same blueprint twice with different url_prefix values, then make requests to both prefixes. The blueprint's view function uses url_for('.func') to generate a URL relative to itself.
   Expected behavior: When requesting /foo/, url_for('.func') should return '/foo/'. When requesting /bar/, url_for('.func') should return '/bar/'.
   Why this exposes the issue: In the buggy version, url_for('.func') always returns the URL for the first registered blueprint prefix, regardless of which prefix the request was made under. This demonstrates that url_for cannot distinguish between multiple registrations of the same blueprint.

2. Condition: Register the same blueprint twice with different url_prefix values, and use url_for with the fully qualified endpoint name (e.g., 'foo.func') from outside a request context.
   Expected behavior: url_for('foo.func') should raise a BuildError because the endpoint name 'foo.func' is ambiguous (both registrations produce the same endpoint name).
   Why this exposes the issue: In the buggy version, the endpoint name is the same for both registrations, so url_for cannot distinguish them. The fix introduces a 'name' option to allow unique endpoint names per registration.

3. Condition: Register the same blueprint twice with different url_prefix values, and use url_for with the fully qualified endpoint name from within a request context for each prefix.
   Expected behavior: When requesting /foo/, url_for('foo.func') should return '/foo/'. When requesting /bar/, url_for('foo.func') should return '/bar/'.
   Why this exposes the issue: In the buggy version, url_for('foo.func') always returns the URL for the first registered blueprint, because the endpoint name is the same and the routing map only stores one rule for that endpoint. The fix requires using unique names to resolve this.

4. Condition: Register the same blueprint twice, once with the default name and once with a custom name via the 'name' option, then make requests to both prefixes. The view function uses url_for('.func').
   Expected behavior: When requesting the first prefix, url_for('.func') should return the URL for that prefix. When requesting the second prefix, url_for('.func') should return the URL for that prefix.
   Why this exposes the issue: The fix introduces the 'name' option to allow unique endpoint names. This scenario verifies that using the 'name' option resolves the ambiguity and url_for works correctly for each registration.

5. Condition: Register the same blueprint twice with different url_prefix values, and use url_for with a relative endpoint (e.g., '.func') from within a before_request handler that is registered on the blueprint.
   Expected behavior: The before_request handler should be able to call url_for('.func') and get the correct URL for the current request's prefix.
   Why this exposes the issue: The buggy version's url_for cannot distinguish between the two registrations, so the before_request handler would get the wrong URL. This scenario tests that the fix works for blueprint-level hooks as well.

6. Condition: Register the same blueprint twice with different url_prefix values, and use url_for with a relative endpoint from within a template rendered by the blueprint's view function.
   Expected behavior: The template should render the correct URL for the current request's prefix.
   Why this exposes the issue: Templates often use url_for to generate URLs. The buggy version would cause templates to generate incorrect URLs for the second registration. This scenario tests that the fix works in the template rendering context.

7. Condition: Register the same blueprint twice with different url_prefix values, and use url_for with a relative endpoint from within an error handler registered on the blueprint.
   Expected behavior: The error handler should be able to call url_for('.func') and get the correct URL for the current request's prefix.
   Why this exposes the issue: Error handlers may need to generate URLs. The buggy version would cause error handlers to generate incorrect URLs for the second registration. This scenario tests that the fix works for error handlers as well.