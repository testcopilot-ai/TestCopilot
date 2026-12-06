1. Condition: tripcolor is called with explicit clim=(0.25, 0.75) and default shading (flat).
   Expected behavior: The returned collection's norm should have vmin=0.25 and vmax=0.75.
   Why it exposes the issue: In the buggy version, clim is passed as a kwarg but is not forwarded to the collection constructor; it is only applied later via _scale_norm, but the collection's norm is not set from clim before that call, so clim is ignored.

2. Condition: tripcolor is called with explicit clim=(0.1, 0.9) and shading='gouraud'.
   Expected behavior: The returned TriMesh collection's norm should have vmin=0.1 and vmax=0.9.
   Why it exposes the issue: The buggy version does not pass clim (or norm, vmin, vmax) to the TriMesh constructor; they are only set afterward via set_norm and _scale_norm, but the initial norm is not created from clim, so clim is ignored.

3. Condition: tripcolor is called with explicit vmin=0.2 and vmax=0.8 (instead of clim).
   Expected behavior: The returned collection's norm should have vmin=0.2 and vmax=0.8.
   Why it exposes the issue: vmin/vmax are also ignored in the buggy version because they are not passed to the collection constructor; they are only applied later via _scale_norm, but the norm is not initialized from them.

4. Condition: tripcolor is called with explicit norm=mpl.colors.Normalize(vmin=0.3, vmax=0.7).
   Expected behavior: The returned collection's norm should be the same object with vmin=0.3 and vmax=0.7.
   Why it exposes the issue: In the buggy version, norm is not passed to the collection constructor; it is set afterward via set_norm, but the collection's array is set before set_norm, so the mapping may not use the provided norm correctly.

5. Condition: tripcolor is called with both clim and norm (clim should be ignored if norm is given, per typical matplotlib behavior).
   Expected behavior: The norm passed explicitly should be used, and clim should not override it.
   Why it exposes the issue: The buggy version does not pass norm to the collection constructor, so the interaction between clim and norm may not be handled correctly; the fix ensures norm is passed to the constructor, which handles precedence.

6. Condition: tripcolor is called with no clim, vmin, vmax, or norm (default behavior).
   Expected behavior: The norm should be automatically scaled to the data range (min and max of the color array).
   Why it exposes the issue: This scenario tests that the fix does not break default behavior; the buggy version also works for this case, but the fix must preserve it.

7. Condition: tripcolor is called with clim=(0.0, 0.5) and the data values range from 0.0 to 1.0.
   Expected behavior: The color mapping should only use colors corresponding to the range 0.0 to 0.5; values above 0.5 should be mapped to the top of the colormap.
   Why it exposes the issue: The buggy version ignores clim, so the colorbar shows the full data range (0 to 1) instead of the specified range (0 to 0.5).