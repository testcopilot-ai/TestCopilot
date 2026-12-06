1. Scenario: Context processor returns None
   Condition: A template context processor function returns None instead of a dictionary.
   Expected behavior: A TypeError is raised with a clear message indicating that the context processor didn't return a dictionary, including the processor's qualified name.
   Why it exposes the issue: The buggy code raises a generic TypeError "'NoneType' object is not iterable" without identifying the problematic processor, making debugging difficult.

2. Scenario: Context processor returns a string
   Condition: A template context processor function returns a string (e.g., "hello") instead of a dictionary.
   Expected behavior: A TypeError is raised with a message like "Context processor <name> didn't return a dictionary."
   Why it exposes the issue: The buggy code would raise a confusing error about string iteration, while the fix should provide a clear message identifying the processor.

3. Scenario: Context processor returns an integer
   Condition: A template context processor function returns an integer (e.g., 42) instead of a dictionary.
   Expected behavior: A TypeError is raised with a message indicating the processor didn't return a dictionary.
   Why it exposes the issue: The buggy code would raise an "'int' object is not iterable" error, which is not helpful for identifying the root cause.

4. Scenario: Context processor returns a list
   Condition: A template context processor function returns a list (e.g., ["a", "b"]) instead of a dictionary.
   Expected behavior: A TypeError is raised with a message indicating the processor didn't return a dictionary.
   Why it exposes the issue: While a list is iterable, it would cause unexpected behavior or errors when used with updates.update(), and the buggy code would not provide a clear error message.

5. Scenario: Multiple context processors with one returning wrong type
   Condition: Multiple context processors are configured, and one of them returns None while others return valid dictionaries.
   Expected behavior: A TypeError is raised with a message identifying the specific processor that returned the wrong type, and the error includes the processor's qualified name.
   Why it exposes the issue: The buggy code would not identify which processor caused the error, making it hard to locate the problematic function among several.

6. Scenario: Context processor returns a dictionary with non-string keys
   Condition: A template context processor returns a dictionary with integer keys (e.g., {1: "value"}) instead of string keys.
   Expected behavior: The context processor should work normally, as dictionaries with non-string keys are still valid dictionaries.
   Why it exposes the issue: This scenario ensures the fix only catches non-dictionary return types, not invalid dictionary contents.

7. Scenario: Context processor returns an empty dictionary
   Condition: A template context processor returns an empty dictionary {}.
   Expected behavior: No error is raised, and the empty dictionary is merged into the context without issues.
   Why it exposes the issue: This scenario verifies that valid dictionary returns (including empty ones) continue to work correctly after the fix.