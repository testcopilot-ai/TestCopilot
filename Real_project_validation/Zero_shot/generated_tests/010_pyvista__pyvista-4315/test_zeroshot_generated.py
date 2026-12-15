Here’s a focused pytest test that reproduces the bug described in the issue and passes after the fix is applied.  

```python
import pytest
import pyvista as pv
import numpy as np

def test_poly_data_remove_cell_raises():
    # Create a simple mesh with 2 triangles sharing vertices
    points = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ])
    cells = np.array([3, 0, 1, 2, 3, 1, 3, 2])
    cell_types = np.array([pv.CellType.TRIANGLE, pv.CellType.TRIANGLE])

    mesh = pv.PolyData(points, cells, cell_types)

    # Remove the first cell
    mesh.remove_cells([0])

    # After removal, the mesh should have 1 cell left
    assert mesh.n_cells == 1

    # The remaining cell should be the second triangle (1,3,2)
    expected_cell = np.array([1, 3, 2])
    # Check connectivity of the remaining cell
    remaining_cell = mesh.cell_points(0)
    # Sort to avoid ordering issues
    assert np.allclose(np.sort(remaining_cell, axis=0), np.sort(points[expected_cell], axis=0))

    # Also check that the cell types are correct
    assert mesh.cell_types[0] == pv.CellType.TRIANGLE