1. Condition: scatterplot is called with a categorical hue variable and a hue_order that omits one of the categories present in the data.
   Expected behavior: The plot should be created without raising an error. Points belonging to the omitted hue category should be rendered with a transparent (0,0,0,0) color, and the legend should only include the categories specified in hue_order.
   Why this exposes the issue: The buggy code in HueMapping._lookup_single raises a KeyError when a hue value is not in the lookup_table and self.norm is None, which occurs when hue_order is used with scatterplot because scatterplot does not treat hue as a grouping variable.

2. Condition: PairGrid is created with specific x_vars and y_vars, and then map is called with scatterplot and a categorical hue passed as a keyword argument (e.g., hue=iris["species"]).
   Expected behavior: The PairGrid should render scatterplots in each subplot, coloring points according to the categorical hue variable, without raising any errors.
   Why this exposes the issue: The buggy code fails when scatterplot receives a categorical hue vector that is not part of the original PairGrid data, because the hue mapping lookup fails for categorical string values.

3. Condition: scatterplot is called with a categorical hue variable and hue_order that is a subset of the unique hue values, where the omitted value is a string.
   Expected behavior: The plot should render successfully. Points with the omitted hue value should be invisible (transparent), and the legend should only show the categories in hue_order.
   Why this exposes the issue: The buggy code's _lookup_single method tries to call np.isnan on a string key when the key is not in lookup_table and norm is None, causing a TypeError because np.isnan does not support string inputs.

4. Condition: scatterplot is called with a categorical hue variable and hue_order that is a subset of the unique hue values, where the omitted value is a numeric type (e.g., integer).
   Expected behavior: The plot should render successfully. Points with the omitted hue value should be invisible (transparent), and the legend should only show the categories in hue_order.
   Why this exposes the issue: The buggy code's _lookup_single method tries to call np.isnan on a numeric key when the key is not in lookup_table and norm is None. While np.isnan works for numeric types, the subsequent code path may still fail or produce incorrect results because the norm is None.

5. Condition: scatterplot is called with a categorical hue variable and hue_order that is a subset of the unique hue values, where the omitted value is a boolean.
   Expected behavior: The plot should render successfully. Points with the omitted hue value should be invisible (transparent), and the legend should only show the categories in hue_order.
   Why this exposes the issue: The buggy code's _lookup_single method tries to call np.isnan on a boolean key when the key is not in lookup_table and norm is None, which may cause a TypeError because np.isnan does not support boolean inputs in all numpy versions.

6. Condition: scatterplot is called with a categorical hue variable and hue_order that is a subset of the unique hue values, where the omitted value is a pandas NA or NaN.
   Expected behavior: The plot should render successfully. Points with the omitted hue value should be invisible (transparent), and the legend should only show the categories in hue_order.
   Why this exposes the issue: The buggy code's _lookup_single method has a special case for np.isnan(key) that returns (0,0,0,0), but this path is only reached after the norm is None check. The fix adds handling for norm is None before the np.isnan check, which changes the behavior for NA values.

7. Condition: scatterplot is called with a categorical hue variable and hue_order that is a subset of the unique hue values, and the data contains multiple columns with the same hue value.
   Expected behavior: All points with the omitted hue value should be rendered with a transparent (0,0,0,0) color, and the legend should only show the categories in hue_order.
   Why this exposes the issue: The buggy code fails for any key not in the lookup_table when norm is None, regardless of how many points have that hue value. The fix ensures all such points get the transparent color.