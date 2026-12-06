1. Condition: PairGrid.map is called with a categorical hue variable passed as a keyword argument (e.g., hue=iris["species"]), and the hue variable contains string values that are not present in the original data used to construct the PairGrid.
   Expected behavior: The plot should be generated without errors, and the scatterplot should display points colored according to the hue variable, even for categories that are not in the original PairGrid data.
   Why it exposes the issue: The bug occurs when a categorical hue is passed to map, causing a KeyError in _lookup_single because the hue values are not in the lookup table, and then a TypeError because norm is None. This scenario directly reproduces the reported error.

2. Condition: PairGrid.map is called with a numerical hue variable passed as a keyword argument (e.g., hue=iris["petal_length"]).
   Expected behavior: The plot should be generated without errors, and the scatterplot should display points colored according to the numerical hue variable.
   Why it exposes the issue: The issue report states that the error does not occur for numerical values for hue. This scenario verifies that numerical hue works correctly, contrasting with the categorical case.

3. Condition: PairGrid.map is called with a categorical hue variable passed as a keyword argument, and the hue variable contains string values that are a subset of the categories present in the original data (e.g., hue=iris["species"] but only two species are present in the data).
   Expected behavior: The plot should be generated without errors, and the scatterplot should display points colored according to the hue variable, using only the categories present.
   Why it exposes the issue: This scenario tests a case where the hue values are present in the data, but the mapping might still fail due to the same underlying issue with norm being None.

4. Condition: PairGrid.map is called with a categorical hue variable passed as a keyword argument, and the hue variable contains string values that are not present in the original data (e.g., hue=iris["species"] but with an additional category not in the data).
   Expected behavior: The plot should be generated without errors, and the scatterplot should display points colored according to the hue variable, with the missing category handled gracefully (e.g., assigned a default color or ignored).
   Why it exposes the issue: This scenario directly triggers the KeyError when the hue value is not in the lookup table, which is the core of the reported bug.

5. Condition: PairGrid.map is called with a categorical hue variable passed as a keyword argument, and the hue variable contains string values that are not present in the original data, but the hue_order parameter is also specified to include only the categories present in the data.
   Expected behavior: The plot should be generated without errors, and the scatterplot should display points colored according to the hue variable, using only the categories specified in hue_order.
   Why it exposes the issue: This scenario tests the interaction between hue_order and the missing category handling, which is relevant to the patch that adds a check for norm being None.

6. Condition: PairGrid.map is called with a categorical hue variable passed as a keyword argument, and the hue variable contains string values that are not present in the original data, but the palette parameter is also specified.
   Expected behavior: The plot should be generated without errors, and the scatterplot should display points colored according to the specified palette, with the missing category handled gracefully.
   Why it exposes the issue: This scenario tests the interaction between palette and the missing category handling, ensuring that the color mapping works correctly even when the hue values are not in the original data.

7. Condition: PairGrid.map is called with a categorical hue variable passed as a keyword argument, and the hue variable contains string values that are not present in the original data, but the hue_norm parameter is also specified.
   Expected behavior: The plot should be generated without errors, and the scatterplot should display points colored according to the hue_norm, with the missing category handled gracefully.
   Why it exposes the issue: This scenario tests the interaction between hue_norm and the missing category handling, ensuring that the normalization works correctly even when the hue values are not in the original data.

8. Condition: PairGrid.map is called with a categorical hue variable passed as a keyword argument, and the hue variable contains string values that are not present in the original data, but the legend parameter is set to False.
   Expected behavior: The plot should be generated without errors, and the scatterplot should display points colored according to the hue variable, but no legend should be shown.
   Why it exposes the issue: This scenario tests the behavior when the legend is suppressed, ensuring that the error does not occur even when no legend is generated.