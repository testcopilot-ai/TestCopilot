1. Condition: A Dataset has a dimension coordinate "x" with a custom index (subclass of PandasIndex). assign_coords is called with a new coordinate "y" that shares the same dimension "x" but does not update "x" itself.
   Expected behavior: The custom index on "x" should be preserved; the resulting Dataset should still have the custom index type for "x".
   Why it exposes the issue: The bug causes assign_coords to reset all dimension coordinate indexes to default PandasIndex, even when the coordinate itself is not updated. This scenario directly tests that a custom index on an untouched dimension coordinate survives assign_coords.

2. Condition: A Dataset has a dimension coordinate "x" with a custom index. assign_coords is called with no arguments (empty call).
   Expected behavior: The custom index on "x" should be preserved; the Dataset should remain unchanged.
   Why it exposes the issue: An empty assign_coords call should be a no-op, but the bug incorrectly resets indexes even when no coordinates are added or modified.

3. Condition: A Dataset has a dimension coordinate "x" with a custom index. assign_coords is called with a new coordinate "y" that is a DataArray with its own index on "x".
   Expected behavior: The custom index on "x" should be preserved; the new coordinate "y" should be added without replacing the existing index on "x".
   Why it exposes the issue: When a DataArray with its own index is passed, the buggy merge logic can cause index conflicts or reset the custom index. This scenario tests that the custom index is not overwritten.

4. Condition: A Dataset has a dimension coordinate "x" with a custom index. assign_coords is called to update the coordinate "x" itself (e.g., assign_coords(x=[4,5,6])).
   Expected behavior: The index on "x" should be replaced with a default PandasIndex (since the coordinate values changed).
   Why it exposes the issue: This scenario verifies that the fix does not prevent legitimate index replacement when the coordinate is explicitly updated. It ensures the fix is not too broad.

5. Condition: A Dataset has a dimension coordinate "x" with a custom index and another coordinate "y" (also dimension coordinate). assign_coords is called to update "y" (e.g., assign_coords(y=("x", [10,20,30]))).
   Expected behavior: The custom index on "x" should be preserved; only "y" is updated.
   Why it exposes the issue: The bug resets indexes on all dimension coordinates when any coordinate is updated. This scenario tests that updating a different coordinate does not affect the custom index on "x".

6. Condition: A Dataset has a dimension coordinate "x" with a custom index and a scalar coordinate "scalar". assign_coords is called to update the scalar coordinate (e.g., assign_coords(scalar=1)).
   Expected behavior: The custom index on "x" should be preserved; scalar coordinate update should not affect dimension coordinate indexes.
   Why it exposes the issue: The bug resets indexes even when updating a non-dimension coordinate. This scenario tests that scalar coordinate updates do not reset custom indexes.

7. Condition: A Dataset has a dimension coordinate "x" with a custom index. assign_coords is called with a new coordinate "y" that is a tuple of (dims, data) sharing the same dimension "x" (e.g., assign_coords(y=("x", [10,20,30]))).
   Expected behavior: The custom index on "x" should be preserved; the new coordinate "y" should be added.
   Why it exposes the issue: This is a common usage pattern where a new coordinate is added along an existing dimension. The bug incorrectly resets the index on "x" in this case.