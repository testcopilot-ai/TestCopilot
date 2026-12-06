1. Condition: Calling plt.contour with a 2D array where all values are NaN.
   Expected behavior: The call should not raise an assertion error. It should return a contour set with levels that are computed from the all-NaN data (e.g., levels near zero).
   Why this exposes the issue: The buggy code computes z.max() and z.min() on a masked array where all values are masked, leading to an assertion failure in the C++ contour generator. The fix ensures that z.max() and z.min() are computed correctly even when all values are NaN/masked.

2. Condition: Calling plt.contour with a 2D array where some values are NaN and some are finite.
   Expected behavior: The call should succeed and produce a contour plot, ignoring the NaN values (masking them). The contour levels should be based on the finite values only.
   Why this exposes the issue: The buggy code may fail if the min or max of the masked array is NaN (if all values are masked), but this scenario tests that partial NaN arrays work correctly and do not trigger the assertion.

3. Condition: Calling plt.contour with a 2D array where all values are masked (using np.ma.masked_all).
   Expected behavior: The call should not raise an assertion error. It should return a contour set with levels computed from the all-masked data.
   Why this exposes the issue: The buggy code fails when all values are masked because z.max() and z.min() return masked values, leading to the assertion. The fix should handle this case.

4. Condition: Calling plt.contour with a 2D array where all values are Inf (positive infinity).
   Expected behavior: The call should not raise an assertion error. It should return a contour set with levels that are finite (e.g., near zero) or handle the Inf values gracefully.
   Why this exposes the issue: The buggy code may fail if z.max() or z.min() returns Inf, which could cause issues in the C++ contour generator. The fix should ensure that Inf values are handled or masked.

5. Condition: Calling plt.contour with a 2D array where all values are -Inf (negative infinity).
   Expected behavior: The call should not raise an assertion error. It should return a contour set with levels that are finite or handle the -Inf values gracefully.
   Why this exposes the issue: Similar to the all-Inf case, the buggy code may fail with -Inf values. The fix should handle this.

6. Condition: Calling plt.contour with a 2D array where all values are NaN, and then checking the returned contour object's levels attribute.
   Expected behavior: The levels attribute should be a numpy array of finite numbers (e.g., approximately [-1e-13, -7.5e-14, -5e-14, -2.4e-14, 0.0, 2.4e-14, 5e-14, 7.5e-14, 1e-13]).
   Why this exposes the issue: The buggy code fails to compute levels for all-NaN data, causing an assertion. The fix should produce a valid set of levels.

7. Condition: Calling plt.contour with a 2D array where all values are NaN, and then checking that no exception is raised (i.e., the call completes without error).
   Expected behavior: The call should complete without raising any exception (AssertionError, ValueError, etc.).
   Why this exposes the issue: The buggy code raises an assertion error in the C++ code. The fix should prevent this assertion and allow the call to succeed.

8. Condition: Calling plt.contour with a 2D array where all values are NaN, and then checking that the returned contour object is not None and has a non-empty levels attribute.
   Expected behavior: The contour object should be returned and its levels should be a non-empty array.
   Why this exposes the issue: The buggy code crashes before returning a contour object. The fix should return a valid contour object even for all-NaN data.