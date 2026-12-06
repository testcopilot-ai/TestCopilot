1. Condition: Calling tripcolor with explicit clim argument set to (0, 0.5) and scalar color data.
   Expected behavior: The resulting collection's norm should have vmin=0 and vmax=0.5, so the color mapping is constrained to that range.
   Why it exposes the issue: The buggy version ignores clim, so the norm would default to the data range (approximately 0 to 1) instead of the specified clim.

2. Condition: Calling tripcolor with clim argument and shading='gouraud'.
   Expected behavior: The resulting TriMesh collection should have its norm set to the given clim values.
   Why it exposes the issue: The buggy version does not pass clim (or norm/vmin/vmax) to the TriMesh constructor, so the clim is ignored for gouraud shading.

3. Condition: Calling tripcolor with clim argument and explicit norm=None (default).
   Expected behavior: The norm should be created from the clim values, so vmin and vmax match the clim tuple.
   Why it exposes the issue: The buggy version only calls _scale_norm after setting array, but clim is not passed to the collection constructor, so the norm is not initialized from clim.

4. Condition: Calling tripcolor with clim argument and then retrieving the norm from the returned collection.
   Expected behavior: The norm's vmin and vmax should equal the clim values.
   Why it exposes the issue: The buggy version does not propagate clim to the collection's norm, so the retrieved norm would have default vmin/vmax based on data.

5. Condition: Calling tripcolor with clim argument and then calling colorbar() on the same axes.
   Expected behavior: The colorbar should display the color range from 0 to 0.5 (the clim values), not the full data range.
   Why it exposes the issue: The buggy version ignores clim, so the colorbar would show the full data range (approximately 0 to 1) instead of the specified clim.

6. Condition: Calling tripcolor with clim argument and also passing vmin and vmax separately (conflicting specification).
   Expected behavior: The clim should take precedence or the behavior should be consistent with other plotting functions (e.g., imshow) that handle clim.
   Why it exposes the issue: The buggy version does not handle clim at all, so any interaction between clim and vmin/vmax is undefined and likely broken.

7. Condition: Calling tripcolor with clim argument and scalar color data that has values outside the clim range.
   Expected behavior: Colors should be clipped to the clim range, so values below vmin map to the lowest color and values above vmax map to the highest color.
   Why it exposes the issue: The buggy version ignores clim, so all data values are mapped to the full colormap range, and no clipping occurs.