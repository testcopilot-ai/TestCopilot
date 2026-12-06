1. Condition: The `_extract_whats_changed_section` function is called with a release body that contains the heading "## What's Changed" (with a standard apostrophe).
   Expected behavior: The function should return the substring starting at that heading.
   Why it exposes the issue: The function currently checks for both "## What's Changed" and "## What’s Changed" (with a curly apostrophe). If the heading uses a standard apostrophe, the function should correctly identify it and return the content from that point onward. This tests the basic functionality of the function.

2. Condition: The `_extract_whats_changed_section` function is called with a release body that contains the heading "## What’s Changed" (with a curly/right single quotation mark apostrophe).
   Expected behavior: The function should return the substring starting at that heading.
   Why it exposes the issue: The function explicitly checks for this variant. This scenario verifies that the function handles the alternative apostrophe character correctly, which is important for compatibility with different text sources.

3. Condition: The `_extract_whats_changed_section` function is called with a release body that contains neither "## What's Changed" nor "## What’s Changed" heading.
   Expected behavior: The function should return the entire release body unchanged.
   Why it exposes the issue: This tests the fallback behavior when no matching heading is found. The function should not crash or return an empty string but should return the original content.

4. Condition: The `_extract_whats_changed_section` function is called with a release body that contains "## What's Changed" at the very beginning of the string.
   Expected behavior: The function should return the entire release body (since the heading is at position 0).
   Why it exposes the issue: This edge case tests that the function correctly handles the heading when it appears at the start of the string, ensuring no off-by-one errors or empty returns.

5. Condition: The `_extract_whats_changed_section` function is called with a release body that contains "## What's Changed" multiple times.
   Expected behavior: The function should return the substring starting at the first occurrence of the heading.
   Why it exposes the issue: This tests that the function correctly identifies the first occurrence rather than a later one, which is important for correctly extracting the relevant section.

6. Condition: The `_extract_whats_changed_section` function is called with a release body that contains "## What's Changed" followed by other content, and the heading appears after some initial text.
   Expected behavior: The function should return only the portion of the string from the heading onward, excluding any text before the heading.
   Why it exposes the issue: This is the primary use case where the function is expected to strip out the boilerplate Highlights section and return only the What's Changed section and everything after it.

7. Condition: The `_extract_whats_changed_section` function is called with an empty string as the release body.
   Expected behavior: The function should return an empty string.
   Why it exposes the issue: This tests the edge case of an empty input, ensuring the function handles it gracefully without errors.

8. Condition: The `_extract_whats_changed_section` function is called with a release body that contains "## What's Changed" but with different casing (e.g., "## what's changed").
   Expected behavior: The function should not find the heading and should return the entire release body unchanged.
   Why it exposes the issue: This tests that the function performs a case-sensitive search, which is important for correctly identifying the heading format used in GitHub releases.