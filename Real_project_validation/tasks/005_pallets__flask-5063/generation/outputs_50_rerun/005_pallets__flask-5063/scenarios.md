1. Condition: An application has routes with subdomains defined via `subdomain` parameter on `add_url_rule`. The `flask routes` command is invoked.
   Expected behavior: The output should include a "Subdomain" column showing the subdomain for each route.
   Why it exposes the issue: The buggy version does not display any subdomain information in the routes output, making it impossible to see which routes are assigned to which subdomain.

2. Condition: An application has routes with hosts defined via `host` parameter on `add_url_rule` and `host_matching=True`. The `flask routes` command is invoked.
   Expected behavior: The output should include a "Host" column showing the host for each route.
   Why it exposes the issue: The buggy version does not display any host information in the routes output, making it impossible to see which routes are assigned to which host.

3. Condition: An application has no routes with subdomains or hosts (all routes use default). The `flask routes` command is invoked.
   Expected behavior: The output should not include a "Subdomain" or "Host" column, only the standard "Endpoint", "Methods", and "Rule" columns.
   Why it exposes the issue: The buggy version always shows the same three columns regardless of subdomain/host usage. The fix should conditionally add the domain column only when needed.

4. Condition: An application has a mix of routes: some with subdomains and some without. The `flask routes` command is invoked.
   Expected behavior: The output should include a "Subdomain" column, with empty strings for routes that have no subdomain.
   Why it exposes the issue: The buggy version cannot show which routes have subdomains and which do not, making it unclear from the output alone.

5. Condition: An application has routes with subdomains, and the `--sort domain` option is used with `flask routes`.
   Expected behavior: The routes should be sorted by subdomain (alphabetically) in the output.
   Why it exposes the issue: The buggy version does not support sorting by domain at all, as the `--sort` option only accepts "endpoint", "methods", "rule", or "match".

6. Condition: An application has routes with hosts (host_matching=True), and the `--sort domain` option is used with `flask routes`.
   Expected behavior: The routes should be sorted by host (alphabetically) in the output.
   Why it exposes the issue: The buggy version does not support sorting by domain at all, as the `--sort` option only accepts "endpoint", "methods", "rule", or "match".

7. Condition: An application has blueprints registered with different subdomains. The `flask routes` command is invoked.
   Expected behavior: The output should include a "Subdomain" column showing the subdomain assigned to each blueprint's routes.
   Why it exposes the issue: The buggy version does not display subdomain information, so users cannot see which blueprint routes belong to which subdomain without checking the configuration manually.