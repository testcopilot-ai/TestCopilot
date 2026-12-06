1. Condition: A DataArray with shape (100, 5, 1) is created using np.random.randn.
   Expected behavior: The repr of the DataArray should have fewer than 50 lines.
   Why it exposes the issue: The buggy version does not truncate the array repr based on line count, so a large array like (100, 5, 1) produces a very long repr (e.g., 599 lines). The fix introduces a limit_lines function that truncates the numpy array repr to 40 lines, which should result in a total repr of fewer than 50 lines.

2. Condition: A DataArray with shape (500, 6, 1) is created using np.random.randn.
   Expected behavior: The repr of the DataArray should have fewer than 50 lines.
   Why it exposes the issue: Similar to scenario 1, this larger array would produce an even longer repr in the buggy version. The fix should truncate it to a reasonable number of lines.

3. Condition: A DataArray with shape (10, 10) is created using np.random.randn.
   Expected behavior: The repr of the DataArray should have fewer than 50 lines.
   Why it exposes the issue: This smaller array should not be truncated, but the fix should not break the repr for arrays that are already small. The test ensures that the truncation logic does not incorrectly truncate small arrays.

4. Condition: A DataArray with shape (1, 1, 1) is created using np.random.randn.
   Expected behavior: The repr of the DataArray should have fewer than 50 lines.
   Why it exposes the issue: This minimal array should produce a very short repr. The test ensures that the truncation logic handles edge cases like single-element arrays correctly.

5. Condition: A DataArray with shape (1000, 1) is created using np.random.randn.
   Expected behavior: The repr of the DataArray should have fewer than 50 lines.
   Why it exposes the issue: This array has a large first dimension but only one column, which in the buggy version would produce a very long repr. The fix should truncate it appropriately.

6. Condition: A DataArray with shape (50, 50) is created using np.random.randn.
   Expected behavior: The repr of the DataArray should have fewer than 50 lines.
   Why it exposes the issue: This array is moderately large and might be near the truncation threshold. The test ensures that the truncation logic works correctly for arrays that are close to the limit.

7. Condition: A DataArray with shape (200, 2, 2) is created using np.random.randn.
   Expected behavior: The repr of the DataArray should have fewer than 50 lines.
   Why it exposes the issue: This 3D array with a large first dimension would produce a long repr in the buggy version. The fix should truncate it to a reasonable number of lines.

8. Condition: A DataArray with shape (5, 100) is created using np.random.randn.
   Expected behavior: The repr of the DataArray should have fewer than 50 lines.
   Why it exposes the issue: This array has a small first dimension but a large second dimension, which in the buggy version would produce a long repr due to the number of rows. The fix should truncate it appropriately.