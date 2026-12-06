1. Condition: Creating a legend using the `ncol` keyword argument (old spelling) with a value of 2.
   Expected behavior: The legend should be created with 2 columns. The internal `_ncols` attribute should be 2.
   Why it exposes the issue: The buggy version only supports `ncol` as the primary parameter name, but the issue is about inconsistency. This test verifies the old spelling still works.

2. Condition: Creating a legend using the `ncols` keyword argument (new spelling) with a value of 3.
   Expected behavior: The legend should be created with 3 columns. The internal `_ncols` attribute should be 3.
   Why it exposes the issue: The buggy version does not accept `ncols` as a keyword argument; it only accepts `ncol`. This test directly checks for the new spelling support.

3. Condition: Creating a legend without specifying either `ncol` or `ncols`.
   Expected behavior: The legend should default to 1 column. The internal `_ncols` attribute should be 1.
   Why it exposes the issue: This verifies the default behavior remains unchanged after any fix.

4. Condition: Creating a figure-level legend using `fig.legend()` with the `ncol` keyword argument (old spelling) set to 2.
   Expected behavior: The legend should be created with 2 columns. The internal `_ncols` attribute should be 2.
   Why it exposes the issue: The figure-level legend function should also support both spellings consistently.

5. Condition: Creating a figure-level legend using `fig.legend()` with the `ncols` keyword argument (new spelling) set to 3.
   Expected behavior: The legend should be created with 3 columns. The internal `_ncols` attribute should be 3.
   Why it exposes the issue: The buggy version does not accept `ncols` at the figure level either.

6. Condition: Creating a legend with `ncols=3` and 6 labels, then checking that the legend actually arranges items into 3 columns.
   Expected behavior: The legend should have 3 columns, meaning the internal `_ncols` attribute is 3.
   Why it exposes the issue: This tests that the `ncols` parameter not only is accepted but also correctly controls the layout.

7. Condition: Calling the `set_ncols` method on an existing legend object to change the number of columns to 4.
   Expected behavior: The legend's internal `_ncols` attribute should be updated to 4.
   Why it exposes the issue: The buggy version does not have a `set_ncols` method; this test checks for its existence and correct behavior.