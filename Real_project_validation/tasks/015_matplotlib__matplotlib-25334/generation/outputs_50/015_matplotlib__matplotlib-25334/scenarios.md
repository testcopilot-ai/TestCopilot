1. Condition: Calling plt.contour with a 2D numpy array where all elements are NaN.
   Expected behavior: The function should not raise an assertion error. It should produce a contour plot with no contour lines (empty plot) and possibly emit warnings about invalid values.
   Why it exposes the issue: The buggy version triggers a failed assertion in the C++ contour generator when all values are NaN, because the zmin and zmax calculations produce NaN values that are not handled before being passed to the C++ code.

2. Condition: Calling plt.contour with a 2D array where some elements are NaN and some are finite numbers.
   Expected behavior: The function should handle NaN values gracefully, masking them, and produce contour lines only for the finite data regions.
   Why it exposes the issue: The buggy version may fail if the NaN values cause zmin or zmax to be NaN, leading to the same assertion failure. This scenario tests partial NaN data.

3. Condition: Calling plt.contour with a 2D array where all elements are infinite (e.g., np.inf).
   Expected behavior: The function should handle infinite values, likely masking them or producing warnings, and not crash with an assertion error.
   Why it exposes the issue: Similar to NaN, infinite values could cause zmin/zmax to be non-finite, potentially triggering the same assertion failure in the C++ code.

4. Condition: Calling plt.contour with a 2D array where all elements are masked (using a masked array with all values masked).
   Expected behavior: The function should handle fully masked arrays without crashing, producing an empty plot.
   Why it exposes the issue: The buggy version may not properly handle the case where all data is masked, leading to similar issues with zmin/zmax calculations.

5. Condition: Calling plt.contour with a 2D array of shape (2,2) where all elements are NaN, and specifying explicit contour levels via the levels parameter.
   Expected behavior: The function should not crash and should produce a plot with no contour lines, as there is no valid data to contour.
   Why it exposes the issue: Even with explicit levels, the underlying C++ code still processes the NaN data and may hit the assertion if zmin/zmax are NaN.

6. Condition: Calling plt.contour with a 2D array where all elements are NaN, and using the logscale parameter (norm=LogNorm).
   Expected behavior: The function should handle the log scale case without crashing, possibly masking the NaN values and producing an empty plot.
   Why it exposes the issue: The buggy version has additional logic for log scale that checks zmin <= 0, which could also fail if zmin is NaN.

7. Condition: Calling plt.contourf (filled contour) with a 2D array where all elements are NaN.
   Expected behavior: Similar to contour, it should not crash and should produce an empty filled contour plot.
   Why it exposes the issue: The same underlying C++ code is used for contourf, so the assertion failure would occur there as well.

8. Condition: Calling plt.contour with a 2D array where all elements are NaN, and then checking the returned contour object's levels attribute.
   Expected behavior: The levels attribute should be an array of finite numbers (e.g., the default auto-generated levels), not NaN or empty.
   Why it exposes the issue: The buggy version may produce NaN levels or crash before returning, while the expected behavior is to return a valid contour object with finite levels.