

---

STRICT RERUN REQUIREMENTS:

1. Generate only standalone Python regression tests.
2. Do not import imaginary modules such as task_app, app, main, solution, or tools.* unless they visibly exist in the repository.
3. Do not invent application factories, endpoints, Celery apps, or helper modules.
4. Do not write files into source directories, call git, call subprocess, or modify production code.
5. Test only public observable behavior: return values, exceptions, warnings, rendered output, status code, parsed result, object state, or public API behavior.
6. Do not assert private implementation details unless the issue explicitly requires it.
7. The test must be specific enough to fail on the buggy checkout and pass on the fixed checkout.
8. Prefer minimal focused tests over broad scenario collections.
9. Keep imports minimal and valid for the checked-out repository.
10. If unsure, use only public APIs shown in the repository source or issue.


---

TEST REPAIR INSTRUCTIONS:

The previous generated test was invalid. Repair it.

Validation rule:
A repaired test is accepted only if the SAME test:
1. FAILS on the buggy checkout.
2. PASSES on the fixed checkout after applying the official patch.

Important rules:
1. Generate only a standalone Python regression test file.
2. Do not import imaginary modules such as task_app, app, main, solution, or tools.* unless they visibly exist in the repository.
3. Do not invent Flask apps, Celery apps, endpoints, files, helper modules, or fixtures.
4. Do not call subprocess, git, shell commands, network, apply_patch, or modify production code.
5. Do not test private implementation details unless the issue explicitly requires it.
6. Use public observable behavior only: returned value, raised exception, warning, parsed output, HTTP status code, public object state, rendered output, or public API behavior.
7. Do not create a weak test that passes on both buggy and fixed versions.
8. Prefer one focused regression test over many broad tests.
9. If the previous test failed on the fixed version, correct the assertion or imports.
10. The output must be only valid Python test code.

BEGIN_PREVIOUS_GENERATED_TEST
import numpy as np
import pandas as pd
import xarray as xr
from xarray.core.indexes import PandasIndex
from xarray.tests import assert_equal


class TestAssignCoordsCustomIndex:
    def test_assign_coords_preserves_custom_index(self):
        # Scenario 5: assign_coords with a new coordinate not touching the existing dimension coord
        class CustomIndex(PandasIndex):
            pass

        ds = (
            xr.Dataset(coords={"x": [1, 2, 3]})
            .drop_indexes("x")
            .set_xindex("x", CustomIndex)
        )
        actual = ds.assign_coords(y=[4, 5, 6])
        assert isinstance(actual.xindexes["x"], CustomIndex), (
            "Custom index on 'x' was reset to default PandasIndex after assign_coords"
        )

    def test_assign_coords_empty_dict_preserves_custom_index(self):
        # Scenario 6: assign_coords with empty dict should not change anything
        class CustomIndex(PandasIndex):
            pass

        ds = (
            xr.Dataset(coords={"x": [1, 2, 3]})
            .drop_indexes("x")
            .set_xindex("x", CustomIndex)
        )
        actual = ds.assign_coords()
        assert isinstance(actual.xindexes["x"], CustomIndex), (
            "Custom index on 'x' was reset after assign_coords() with no arguments"
        )

    def test_assign_coords_preserves_custom_index_when_updating_other_coord(self):
        # Scenario 1: assign_coords adds a new coordinate sharing the same dimension
        class CustomIndex(PandasIndex):
            pass

        ds = (
            xr.Dataset(coords={"x": [1, 2, 3]})
            .drop_indexes("x")
            .set_xindex("x", CustomIndex)
        )
        actual = ds.assign_coords(y=("x", [10, 20, 30]))
        assert isinstance(actual.xindexes["x"], CustomIndex), (
            "Custom index on 'x' was reset after assign_coords with a new coordinate 'y'"
        )

    def test_assign_coords_updating_coord_itself_replaces_index(self):
        # Scenario 2: updating the coordinate itself should replace its index
        class CustomIndex(PandasIndex):
            pass

        ds = (
            xr.Dataset(coords={"x": [1, 2, 3]})
            .drop_indexes("x")
            .set_xindex("x", CustomIndex)
        )
        actual = ds.assign_coords(x=[4, 5, 6])
        # The index on 'x' should now be a default PandasIndex (not CustomIndex)
        assert not isinstance(actual.xindexes["x"], CustomIndex), (
            "Index on 'x' should be replaced when updating the coordinate itself"
        )

    def test_assign_coords_with_dataarray_preserves_other_custom_index(self):
        # Scenario 4: assign_coords with a DataArray that has its own index
        class CustomIndex(PandasIndex):
            pass

        ds = (
            xr.Dataset(coords={"x": [1, 2, 3]})
            .drop_indexes("x")
            .set_xindex("x", CustomIndex)
        )
        da = xr.DataArray([10, 20, 30], dims="x", coords={"x": [1, 2, 3]})
        actual = ds.assign_coords(y=da)
        # The index on 'x' should remain CustomIndex (since we didn't update 'x')
        assert isinstance(actual.xindexes["x"], CustomIndex), (
            "Custom index on 'x' was reset after assign_coords with a DataArray"
        )

    def test_assign_coords_preserves_multiindex(self):
        # Scenario 3: assign_coords should preserve a multi-index
        ds = xr.Dataset(coords={"x": [1, 2, 3], "y": [4, 5, 6]})
        ds = ds.set_index(z=["x", "y"])
        actual = ds.assign_coords(w=[7, 8, 9])
        assert isinstance(actual.xindexes["z"], pd.MultiIndex), (
            "Multi-index on 'z' was flattened after assign_coords"
        )

    def test_assign_coords_preserves_custom_index_when_dropping_coord(self):
        # Scenario 7: dropping a coordinate should not reset other custom indexes
        class CustomIndex(PandasIndex):
            pass

        ds = (
            xr.Dataset(coords={"x": [1, 2, 3], "y": [4, 5, 6]})
            .drop_indexes("x")
            .set_xindex("x", CustomIndex)
        )
        actual = ds.assign_coords(y=("x", [10, 20, 30]))
        assert isinstance(actual.xindexes["x"], CustomIndex), (
            "Custom index on 'x' was reset after assign_coords that updates 'y'"
        )

    def test_assign_coords_preserves_custom_index_when_updating_scalar_coord(self):
        # Scenario 8: updating a scalar coordinate should not reset dimension coord index
        class CustomIndex(PandasIndex):
            pass

        ds = (
            xr.Dataset(coords={"x": [1, 2, 3], "scalar": 0})
            .drop_indexes("x")
            .set_xindex("x", CustomIndex)
        )
        actual = ds.assign_coords(scalar=1)
        assert isinstance(actual.xindexes["x"], CustomIndex), (
            "Custom index on 'x' was reset after assign_coords updating a scalar coordinate"
        )
END_PREVIOUS_GENERATED_TEST

BEGIN_FIXED_VERSION_FAILURE_OUTPUT
....FF..                                                                 [100%]
=================================== FAILURES ===================================
_ TestAssignCoordsCustomIndex.test_assign_coords_with_dataarray_preserves_other_custom_index _

self = <testcopilot_generated.test_generated.TestAssignCoordsCustomIndex object at 0x7294d3da32b0>

    def test_assign_coords_with_dataarray_preserves_other_custom_index(self):
        # Scenario 4: assign_coords with a DataArray that has its own index
        class CustomIndex(PandasIndex):
            pass
    
        ds = (
            xr.Dataset(coords={"x": [1, 2, 3]})
            .drop_indexes("x")
            .set_xindex("x", CustomIndex)
        )
        da = xr.DataArray([10, 20, 30], dims="x", coords={"x": [1, 2, 3]})
>       actual = ds.assign_coords(y=da)

[LOCAL_PATH_OMITTED] 
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 
[LOCAL_PATH_OMITTED] in assign_coords
    data.coords.update(results)
[LOCAL_PATH_OMITTED] in update
    coords, indexes = merge_coords(
[LOCAL_PATH_OMITTED] in merge_coords
    aligned = deep_align(
[LOCAL_PATH_OMITTED] in deep_align
    aligned = align(
[LOCAL_PATH_OMITTED] in align
    aligner.align()
[LOCAL_PATH_OMITTED] in align
    self.assert_no_index_conflict()
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

self = <xarray.core.alignment.Aligner object at 0x7294d3b7a410>

    def assert_no_index_conflict(self) -> None:
        """Check for uniqueness of both coordinate and dimension names across all sets
        of matching indexes.
    
        We need to make sure that all indexes used for re-indexing or alignment
        are fully compatible and do not conflict each other.
    
        Note: perhaps we could choose less restrictive constraints and instead
        check for conflicts among the dimension (position) indexers returned by
        `Index.reindex_like()` for each matching pair of object index / aligned
        index?
        (ref: https://github.com/pydata/xarray/issues/1603#issuecomment-442965602)
    
        """
        matching_keys = set(self.all_indexes) | set(self.indexes)
    
        coord_count: dict[Hashable, int] = defaultdict(int)
        dim_count: dict[Hashable, int] = defaultdict(int)
        for coord_names_dims, _ in matching_keys:
            dims_set: set[Hashable] = set()
            for name, dims in coord_names_dims:
                coord_count[name] += 1
                dims_set.update(dims)
            for dim in dims_set:
                dim_count[dim] += 1
    
        for count, msg in [(coord_count, "coordinates"), (dim_count, "dimensions")]:
            dup = {k: v for k, v in count.items() if v > 1}
            if dup:
                items_msg = ", ".join(
                    f"{k!r} ({v} conflicting indexes)" for k, v in dup.items()
                )
>               raise ValueError(
                    "cannot re-index or align objects with conflicting indexes found for "
                    f"the following {msg}: {items_msg}\n"
                    "Conflicting indexes may occur when\n"
                    "- they relate to different sets of coordinate and/or dimension names\n"
                    "- they don't have the same type\n"
                    "- they may be used to reindex data along common dimensions"
                )
E               ValueError: cannot re-index or align objects with conflicting indexes found for the following coordinates: 'x' (2 conflicting indexes)
E               Conflicting indexes may occur when
E               - they relate to different sets of coordinate and/or dimension names
E               - they don't have the same type
E               - they may be used to reindex data along common dimensions

[LOCAL_PATH_OMITTED] ValueError
_____ TestAssignCoordsCustomIndex.test_assign_coords_preserves_multiindex ______

self = <testcopilot_generated.test_generated.TestAssignCoordsCustomIndex object at 0x7294d3da3700>

    def test_assign_coords_preserves_multiindex(self):
        # Scenario 3: assign_coords should preserve a multi-index
        ds = xr.Dataset(coords={"x": [1, 2, 3], "y": [4, 5, 6]})
>       ds = ds.set_index(z=["x", "y"])

[LOCAL_PATH_OMITTED] 
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 
[LOCAL_PATH_OMITTED] in set_index
    idx, idx_vars = PandasMultiIndex.from_variables_maybe_expand(
[LOCAL_PATH_OMITTED] in from_variables_maybe_expand
    _check_dim_compat({**current_variables, **variables})
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

variables = {'x': <xarray.IndexVariable 'x' (x: 3)>
array([1, 2, 3]), 'y': <xarray.IndexVariable 'y' (y: 3)>
array([4, 5, 6])}
all_dims = 'equal'

    def _check_dim_compat(variables: Mapping[Any, Variable], all_dims: str = "equal"):
        """Check that all multi-index variable candidates are 1-dimensional and
        either share the same (single) dimension or each have a different dimension.
    
        """
        if any([var.ndim != 1 for var in variables.values()]):
            raise ValueError("PandasMultiIndex only accepts 1-dimensional variables")
    
        dims = {var.dims for var in variables.values()}
    
        if all_dims == "equal" and len(dims) > 1:
>           raise ValueError(
                "unmatched dimensions for multi-index variables "
                + ", ".join([f"{k!r} {v.dims}" for k, v in variables.items()])
            )
E           ValueError: unmatched dimensions for multi-index variables 'x' ('x',), 'y' ('y',)

[LOCAL_PATH_OMITTED] ValueError
=========================== short test summary info ============================
FAILED tests/testcopilot_generated/test_generated.py::TestAssignCoordsCustomIndex::test_assign_coords_with_dataarray_preserves_other_custom_index
FAILED tests/testcopilot_generated/test_generated.py::TestAssignCoordsCustomIndex::test_assign_coords_preserves_multiindex
2 failed, 6 passed in 2.30s


END_FIXED_VERSION_FAILURE_OUTPUT

BEGIN_BUGGY_VERSION_OUTPUT
ndexes.py:743: in from_variables_maybe_expand
    _check_dim_compat({**current_variables, **variables})
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

variables = {'x': <xarray.IndexVariable 'x' (x: 3)>
array([1, 2, 3]), 'y': <xarray.IndexVariable 'y' (y: 3)>
array([4, 5, 6])}
all_dims = 'equal'

    def _check_dim_compat(variables: Mapping[Any, Variable], all_dims: str = "equal"):
        """Check that all multi-index variable candidates are 1-dimensional and
        either share the same (single) dimension or each have a different dimension.
    
        """
        if any([var.ndim != 1 for var in variables.values()]):
            raise ValueError("PandasMultiIndex only accepts 1-dimensional variables")
    
        dims = {var.dims for var in variables.values()}
    
        if all_dims == "equal" and len(dims) > 1:
>           raise ValueError(
                "unmatched dimensions for multi-index variables "
                + ", ".join([f"{k!r} {v.dims}" for k, v in variables.items()])
            )
E           ValueError: unmatched dimensions for multi-index variables 'x' ('x',), 'y' ('y',)

[LOCAL_PATH_OMITTED] ValueError
_ TestAssignCoordsCustomIndex.test_assign_coords_preserves_custom_index_when_dropping_coord _

self = <testcopilot_generated.test_generated.TestAssignCoordsCustomIndex object at 0x7bef16253a60>

    def test_assign_coords_preserves_custom_index_when_dropping_coord(self):
        # Scenario 7: dropping a coordinate should not reset other custom indexes
        class CustomIndex(PandasIndex):
            pass
    
        ds = (
            xr.Dataset(coords={"x": [1, 2, 3], "y": [4, 5, 6]})
            .drop_indexes("x")
            .set_xindex("x", CustomIndex)
        )
        actual = ds.assign_coords(y=("x", [10, 20, 30]))
>       assert isinstance(actual.xindexes["x"], CustomIndex), (
            "Custom index on 'x' was reset after assign_coords that updates 'y'"
        )
E       AssertionError: Custom index on 'x' was reset after assign_coords that updates 'y'
E       assert False
E        +  where False = isinstance(PandasIndex(Index([1, 2, 3], dtype='int64', name='x')), <class 'testcopilot_generated.test_generated.TestAssignCoordsCustomIndex.test_assign_coords_preserves_custom_index_when_dropping_coord.<locals>.CustomIndex'>)

[LOCAL_PATH_OMITTED] AssertionError
_ TestAssignCoordsCustomIndex.test_assign_coords_preserves_custom_index_when_updating_scalar_coord _

self = <testcopilot_generated.test_generated.TestAssignCoordsCustomIndex object at 0x7bef16253eb0>

    def test_assign_coords_preserves_custom_index_when_updating_scalar_coord(self):
        # Scenario 8: updating a scalar coordinate should not reset dimension coord index
        class CustomIndex(PandasIndex):
            pass
    
        ds = (
            xr.Dataset(coords={"x": [1, 2, 3], "scalar": 0})
            .drop_indexes("x")
            .set_xindex("x", CustomIndex)
        )
        actual = ds.assign_coords(scalar=1)
>       assert isinstance(actual.xindexes["x"], CustomIndex), (
            "Custom index on 'x' was reset after assign_coords updating a scalar coordinate"
        )
E       AssertionError: Custom index on 'x' was reset after assign_coords updating a scalar coordinate
E       assert False
E        +  where False = isinstance(PandasIndex(Index([1, 2, 3], dtype='int64', name='x')), <class 'testcopilot_generated.test_generated.TestAssignCoordsCustomIndex.test_assign_coords_preserves_custom_index_when_updating_scalar_coord.<locals>.CustomIndex'>)

[LOCAL_PATH_OMITTED] AssertionError
=========================== short test summary info ============================
FAILED tests/testcopilot_generated/test_generated.py::TestAssignCoordsCustomIndex::test_assign_coords_preserves_custom_index
FAILED tests/testcopilot_generated/test_generated.py::TestAssignCoordsCustomIndex::test_assign_coords_empty_dict_preserves_custom_index
FAILED tests/testcopilot_generated/test_generated.py::TestAssignCoordsCustomIndex::test_assign_coords_preserves_custom_index_when_updating_other_coord
FAILED tests/testcopilot_generated/test_generated.py::TestAssignCoordsCustomIndex::test_assign_coords_with_dataarray_preserves_other_custom_index
FAILED tests/testcopilot_generated/test_generated.py::TestAssignCoordsCustomIndex::test_assign_coords_preserves_multiindex
FAILED tests/testcopilot_generated/test_generated.py::TestAssignCoordsCustomIndex::test_assign_coords_preserves_custom_index_when_dropping_coord
FAILED tests/testcopilot_generated/test_generated.py::TestAssignCoordsCustomIndex::test_assign_coords_preserves_custom_index_when_updating_scalar_coord
7 failed, 1 passed in 2.32s


END_BUGGY_VERSION_OUTPUT

