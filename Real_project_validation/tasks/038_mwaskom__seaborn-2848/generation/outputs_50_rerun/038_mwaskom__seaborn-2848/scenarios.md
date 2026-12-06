1. Condition: scatterplot is called with a categorical hue variable and a hue_order that omits one of the levels present in the data.
   Expected behavior: The plot should be created without raising an error. Points corresponding to the omitted hue level should be rendered with a transparent (or default) color, and the legend should only include the levels specified in hue_order.
   Why it exposes the issue: The buggy code in _lookup_single raises a KeyError when a hue value is not in the lookup_table and self.norm is None, which happens when hue_order is used to exclude a level. The fix returns a transparent color instead.

2. Condition: PairGrid is created with specific x_vars and y_vars, and map is called with scatterplot, passing a categorical hue series directly as a keyword argument (not as a PairGrid hue).
   Expected behavior: The grid should be drawn successfully with each subplot showing the scatterplot colored by the hue variable, without any errors.
   Why it exposes the issue: The issue report shows that this exact usage causes a KeyError/TypeError in seaborn 0.11.1. The bug is in how the hue mapping handles values not in the lookup table when hue is passed via map kwargs.

3. Condition: scatterplot is called with a categorical hue variable and a palette dictionary that does not include all levels present in the data.
   Expected behavior: A ValueError should be raised indicating missing keys in the palette dictionary.
   Why it exposes the issue: This is a different error path from the reported bug. It tests that the code correctly distinguishes between a missing key due to hue_order exclusion (which should be handled gracefully) and a missing key due to an incomplete palette dictionary (which should raise an error).

4. Condition: scatterplot is called with a numeric hue variable and a hue_order parameter (which is not typically used with numeric hue).
   Expected behavior: The plot should be created, and the hue_order should be ignored or handled gracefully, as hue_order is intended for categorical hue.
   Why it exposes the issue: The buggy code's _lookup_single method has a fallback for numeric hue that uses self.norm and self.cmap. If hue_order is incorrectly applied to numeric hue, it could trigger the same KeyError path if the norm is None.

5. Condition: scatterplot is called with a categorical hue variable, hue_order that includes all levels, and some data points have NaN or missing hue values.
   Expected behavior: The plot should be created without errors. Points with missing hue should be rendered with a transparent color or omitted.
   Why it exposes the issue: The buggy code's _lookup_single has a check for np.isnan(key) but only after catching a TypeError from self.norm(key). If self.norm is None, the NaN check is never reached, and the code would raise a TypeError from np.isnan on a non-numeric key.

6. Condition: scatterplot is called with a categorical hue variable and hue_order that is a subset of the levels, and the data contains only the levels in hue_order (no extra levels).
   Expected behavior: The plot should be created successfully, with all points colored according to the palette, and the legend showing only the levels in hue_order.
   Why it exposes the issue: This tests the normal case where hue_order is used correctly. It should pass in both buggy and fixed versions, but it helps confirm that the fix does not break existing functionality.

7. Condition: PairGrid is created with hue assigned in the PairGrid constructor, and then map is called with scatterplot without passing hue again.
   Expected behavior: The grid should be drawn successfully, with each subplot showing the scatterplot colored by the hue variable assigned to the PairGrid.
   Why it exposes the issue: The issue report notes that the error does not occur when using the hue keyword when creating PairGrid. This scenario tests that the normal PairGrid hue path still works correctly, confirming that the bug is specific to passing hue via map kwargs.