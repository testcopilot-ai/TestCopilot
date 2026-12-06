1. Condition: The `convert_pep440_to_semver` function receives a version string with a release candidate identifier like "4.0.0rc3".
   Expected behavior: The function should return "4.0.0-rc.3".
   Why this exposes the issue: The function maps "rc" to "rc" in the pre_type_map, and the expected SemVer format for release candidates is "-rc.N". This scenario verifies that the mapping and formatting work correctly for release candidates.

2. Condition: The `convert_pep440_to_semver` function receives a version string with an alpha identifier like "4.0.0a1".
   Expected behavior: The function should return "4.0.0-alpha.1".
   Why this exposes the issue: The function maps "a" to "alpha" in the pre_type_map, and the expected SemVer format for alpha releases is "-alpha.N". This scenario verifies that the mapping and formatting work correctly for alpha releases.

3. Condition: The `convert_pep440_to_semver` function receives a version string with a beta identifier like "4.0.0b2".
   Expected behavior: The function should return "4.0.0-beta.2".
   Why this exposes the issue: The function maps "b" to "beta" in the pre_type_map, and the expected SemVer format for beta releases is "-beta.N". This scenario verifies that the mapping and formatting work correctly for beta releases.

4. Condition: The `convert_pep440_to_semver` function receives a stable version string like "4.0.0" (no pre-release identifier).
   Expected behavior: The function should return "4.0.0" unchanged.
   Why this exposes the issue: The regex pattern only matches pre-release versions, so stable versions should pass through without modification. This scenario verifies that the function correctly handles non-pre-release versions.

5. Condition: The `convert_pep440_to_semver` function receives a version string that does not match the expected PEP 440 pattern, such as "invalid_version" or "1.0".
   Expected behavior: The function should return the input string unchanged.
   Why this exposes the issue: The regex pattern requires the format X.Y.Z followed by a pre-release identifier and number. Strings that don't match this pattern should be returned as-is to avoid errors. This scenario verifies that the function gracefully handles malformed or unexpected input.

6. Condition: The `convert_pep440_to_semver` function receives a version string with an unknown pre-release identifier, such as "4.0.0dev1" (where "dev" is not in the pre_type_map).
   Expected behavior: The function should return the version with the unknown identifier preserved, e.g., "4.0.0-dev.1".
   Why this exposes the issue: The pre_type_map only contains "a", "b", and "rc". If an unknown identifier is encountered, the function uses the identifier as-is from the map's get() default. This scenario verifies that unknown identifiers are handled gracefully without crashing.

7. Condition: The `convert_pep440_to_semver` function receives a version string with a pre-release number that has multiple digits, such as "4.0.0rc10".
   Expected behavior: The function should return "4.0.0-rc.10".
   Why this exposes the issue: The regex pattern captures one or more digits (\d+), so multi-digit numbers should be handled correctly. This scenario verifies that the function correctly handles pre-release numbers with more than one digit.