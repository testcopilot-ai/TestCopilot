1. Condition: regplot is called with x_bins, fit_reg=False, and scatter_kws containing an "alpha" key. Expected: The error bar lines (ax.lines) should have their alpha set to the same value as the alpha passed in scatter_kws. Why: The bug is that error bars inherit the alpha from scatter_kws when they should be opaque; this scenario directly tests that the alpha is incorrectly applied to the lines.

2. Condition: regplot is called with x_bins, fit_reg=False, and scatter_kws containing an "alpha" key set to 1.0. Expected: The error bar lines should have alpha=1.0 (fully opaque). Why: Even when alpha is explicitly set to 1.0, the bug would cause the error bars to be fully opaque, but the issue is about inheritance; this tests the boundary where alpha=1.0 might mask the bug.

3. Condition: regplot is called with x_bins, fit_reg=False, and no scatter_kws at all (default). Expected: The error bar lines should have alpha=1.0 (opaque). Why: Without scatter_kws, there is no alpha to inherit, so the error bars should remain opaque; this tests the default behavior is not broken.

4. Condition: regplot is called with x_bins, fit_reg=False, and scatter_kws containing an "alpha" key set to 0.5. Expected: The error bar lines should have alpha=1.0 (opaque), not 0.5. Why: This is the core of the bug; the alpha from scatter_kws should not propagate to the error bars.

5. Condition: regplot is called with x_bins, fit_reg=False, and scatter_kws containing both "color" and "alpha" keys. Expected: The error bar lines should have alpha=1.0 (opaque) and the color should match the provided color. Why: This tests that the color inheritance (which is correct) still works while the alpha inheritance (which is buggy) is prevented.

6. Condition: regplot is called with x_bins, fit_reg=False, and scatter_kws containing an "alpha" key set to 0.2. Expected: The scatter points (ax.collections[0]) should have alpha=0.2, but the error bar lines should have alpha=1.0. Why: This distinguishes between the correct behavior for scatter points and the incorrect behavior for error bars, directly exposing the bug.

7. Condition: regplot is called with x_bins, fit_reg=True, and scatter_kws containing an "alpha" key. Expected: The error bar lines should have alpha=1.0 (opaque). Why: Even when fit_reg=True, the error bars from x_estimator should not inherit the alpha; this tests the bug in a different regression mode.

8. Condition: regplot is called with x_bins, fit_reg=False, scatter_kws containing an "alpha" key, and the plot is drawn on a specific Axes. Expected: The error bar lines on that Axes should have alpha=1.0. Why: This tests that the bug is not specific to the default Axes but occurs regardless of the Axes object used.