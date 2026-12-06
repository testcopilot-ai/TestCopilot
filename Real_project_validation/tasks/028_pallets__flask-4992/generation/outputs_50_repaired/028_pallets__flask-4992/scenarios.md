1. Condition: Calling from_file with a TOML file and tomllib.load, passing text=False.
   Expected behavior: The config is successfully loaded from the TOML file, and the values from the file are available in app.config.
   Why it exposes the issue: The buggy version opens the file in text mode only, which causes tomllib.load to raise TypeError because it requires binary mode. The fix adds the text parameter to allow binary mode.

2. Condition: Calling from_file with a JSON file and json.load, without passing text (default text=True).
   Expected behavior: The config is successfully loaded from the JSON file, and the values from the file are available in app.config.
   Why it exposes the issue: This scenario verifies that the default behavior (text mode) still works correctly after the fix, ensuring backward compatibility.

3. Condition: Calling from_file with a JSON file and json.load, passing text=False.
   Expected behavior: A TypeError is raised because json.load expects a text-mode file handle but receives a binary-mode file handle.
   Why it exposes the issue: This scenario tests that the text parameter correctly switches to binary mode, and that using a text-mode loader with binary mode fails as expected.

4. Condition: Calling from_file with a missing file, silent=True, and text=False.
   Expected behavior: The method returns False without raising an exception.
   Why it exposes the issue: This scenario verifies that the silent parameter works correctly with binary mode, which is part of the new functionality.

5. Condition: Calling from_file with a missing file, silent=False, and text=False.
   Expected behavior: An OSError is raised.
   Why it exposes the issue: This scenario verifies that error handling for missing files works correctly with binary mode.

6. Condition: Calling from_file with a TOML file and tomllib.load, without passing text (default text=True).
   Expected behavior: A TypeError is raised because tomllib.load requires binary mode but the file is opened in text mode.
   Why it exposes the issue: This scenario demonstrates the original bug: without the text parameter, binary-mode loaders fail. The fix adds the text parameter to allow binary mode.