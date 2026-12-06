1. Scenario: Large 2D array repr truncation
   Condition: Create a DataArray with a 2D array of shape (100, 5) using random data.
   Expected behavior: The repr output should be truncated to a reasonable number of lines (e.g., less than 50 lines total) and should include an ellipsis ("...") in the middle of the array representation.
   Why it exposes the issue: The issue reports that large arrays produce excessively long repr output (e.g., "Deleted 400 lines"). This scenario tests that the repr is truncated based on line count, preventing the output from being too long.

2. Scenario: Large 3D array repr truncation
   Condition: Create a DataArray with a 3D array of shape (100, 5, 1) using random data, as shown in the MCVE.
   Expected behavior: The repr output should be truncated to a reasonable number of lines (e.g., less than 50 lines total) and should include an ellipsis ("...") in the middle of the array representation.
   Why it exposes the issue: This is the exact example from the issue description where the current behavior produces "Deleted 400 lines". The scenario verifies that the truncation mechanism works for this specific case.

3. Scenario: Small array repr not truncated
   Condition: Create a DataArray with a small array of shape (3, 3) using random data.
   Expected behavior: The repr output should show the full array without any truncation or ellipsis, as the number of lines is below the truncation threshold.
   Why it exposes the issue: The truncation should only apply to large arrays. This scenario ensures that small arrays are still displayed in full, preserving the existing behavior for small data.

4. Scenario: Medium array repr with truncation boundary
   Condition: Create a DataArray with an array that produces exactly the truncation limit (e.g., 40 lines) or slightly above it, such as shape (20, 10).
   Expected behavior: If the array repr is at or just above the truncation limit, the output should be truncated with an ellipsis. If below, it should be shown fully.
   Why it exposes the issue: The issue suggests a truncation limit of around 40 lines. This scenario tests the boundary condition to ensure the truncation is applied correctly at the threshold.

5. Scenario: Dataset with large variable repr truncation
   Condition: Create a Dataset containing a large DataArray variable (e.g., shape (100, 5, 1)) along with other small variables.
   Expected behavior: The repr of the Dataset should truncate the large variable's array representation to a reasonable number of lines, while still showing the full Dataset structure (dimensions, coordinates, etc.).
   Why it exposes the issue: The issue focuses on DataArray repr, but Dataset repr also includes array representations. This scenario ensures that truncation works consistently for Dataset objects as well.

6. Scenario: Array with many dimensions repr truncation
   Condition: Create a DataArray with a 4D array of shape (10, 10, 10, 10) using random data.
   Expected behavior: The repr output should be truncated to a reasonable number of lines, with an ellipsis in the middle, preventing excessively long output.
   Why it exposes the issue: Higher-dimensional arrays can produce even longer repr outputs. This scenario tests that the truncation works for arrays with more than 3 dimensions, which are common in real-world data.

7. Scenario: Large array with NaN values repr truncation
   Condition: Create a DataArray with a large 2D array of shape (100, 5) containing some NaN values.
   Expected behavior: The repr output should be truncated to a reasonable number of lines, with an ellipsis in the middle, and should correctly display NaN values in the visible portions.
   Why it exposes the issue: The issue does not specify NaN handling, but real data often contains NaNs. This scenario ensures that truncation does not interfere with the correct display of special values like NaN.