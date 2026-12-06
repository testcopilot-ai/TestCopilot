1. Condition: A polar plot is created with data that has small positive radial values (e.g., r values between 0.01 and 10.01). The plot is drawn without explicitly setting the radial limits.
   Expected behavior: The bottom radial limit (ylim[0]) should be 0, so that the origin (r=0) is at the center of the plot.
   Why it exposes the issue: In the buggy version, the autoscaling algorithm can set a negative bottom limit (e.g., -0.05) due to margin addition and sticky edge handling, causing a "hole" around the origin. The fix ensures that sticky edges (like r=0) prevent the margin from pushing the limit below zero.

2. Condition: A polar plot is created with data that has radial values starting exactly at 0 (e.g., r = [0, 1, 2]). The plot is drawn without explicit limit setting.
   Expected behavior: The bottom radial limit should be 0, and the plot should show the origin at the center.
   Why it exposes the issue: The buggy version may still produce a negative bottom limit even when data includes zero, because the margin is added before checking sticky edges. The fix ensures that if a sticky edge (like 0) exists, the limit is clamped to that value.

3. Condition: A polar plot is created with data that has radial values all greater than 0 (e.g., r = [0.5, 1.0, 1.5]). The plot is drawn without explicit limit setting.
   Expected behavior: The bottom radial limit should be 0, not a negative value.
   Why it exposes the issue: The buggy version incorrectly sets a negative bottom limit because the margin is subtracted from the lower bound without considering that the sticky edge (r=0) should prevent going below zero. The fix applies sticky bounds after margin addition.

4. Condition: A polar plot is created with data that has radial values that are very small (e.g., r = [1e-6, 2e-6]). The plot is drawn without explicit limit setting.
   Expected behavior: The bottom radial limit should be 0, not a negative value.
   Why it exposes the issue: The buggy version may set a negative bottom limit due to floating point margin calculations. The fix uses tolerance-based sticky edge detection to prevent crossing zero.

5. Condition: A polar plot is created with data that has radial values that are all zero (e.g., r = [0, 0, 0]). The plot is drawn without explicit limit setting.
   Expected behavior: The bottom radial limit should be 0, and the top limit should be slightly above 0 (e.g., 0.1 or similar).
   Why it exposes the issue: The buggy version may set a negative bottom limit because the margin is applied to a zero range. The fix ensures that sticky edges (r=0) prevent the lower bound from going negative.

6. Condition: A polar plot is created with data that has radial values that are negative (e.g., r = [-1, 0, 1]). The plot is drawn without explicit limit setting.
   Expected behavior: The bottom radial limit should be the minimum of the data (e.g., -1), not a value below that.
   Why it exposes the issue: While the issue focuses on non-negative data, this scenario tests that the fix does not incorrectly clamp limits for data that legitimately includes negative values. The buggy version might have inconsistent behavior; the fix should correctly handle sticky edges only when they are relevant.

7. Condition: A polar plot is created with data that has radial values that are all positive and large (e.g., r = [100, 200, 300]). The plot is drawn without explicit limit setting.
   Expected behavior: The bottom radial limit should be 0, not a negative value.
   Why it exposes the issue: The buggy version may still set a negative bottom limit even for large positive data, because the margin is a fraction of the range and can push the lower bound below zero. The fix prevents this by clamping to sticky edges.

8. Condition: A polar plot is created with data that has radial values that are all positive and the user explicitly sets the bottom limit to 0 using `ax.set_ylim(bottom=0)`.
   Expected behavior: The bottom radial limit should be exactly 0, regardless of the data.
   Why it exposes the issue: This scenario verifies that the explicit user setting overrides any autoscaling behavior. The buggy version might still produce a negative limit if autoscaling is applied after the user sets the limit, but the fix should respect the explicit setting.