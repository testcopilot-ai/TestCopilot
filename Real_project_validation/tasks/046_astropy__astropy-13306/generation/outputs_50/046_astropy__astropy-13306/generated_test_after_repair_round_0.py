import numpy as np
from astropy.table import Table, vstack, hstack, dstack, join
import pytest

class TestVStackStructuredColumn:
    """Regression tests for gh-13306: vstack'ing structured array tables fails with casting error."""

    def test_vstack_structured_column_same_dtype(self):
        """Scenario 1: Both tables have structured column with identical dtype."""
        t1 = Table([np.array([(1., 0.5, 1.5), (2., 1.0, 2.0)], 
                            dtype=[('val', 'f4'), ('min', 'f4'), ('max', 'f4')]),
                    ['one', 'two']], names=['field2', 'field1'])
        t2 = Table([np.array([(3., 1.5, 2.5), (4., 2.0, 3.0)], 
                            dtype=[('val', 'f4'), ('min', 'f4'), ('max', 'f4')]),
                    ['three', 'four']], names=['field2', 'field1'])
        result = vstack([t1, t2])
        assert len(result) == 4
        assert result['field2'].dtype.names == ('val', 'min', 'max')
        np.testing.assert_array_equal(result['field2']['val'], [1., 2., 3., 4.])

    def test_vstack_structured_column_missing(self):
        """Scenario 2: One table has structured column, other lacks it entirely."""
        t1 = Table([np.array([(1., 0.5, 1.5)], dtype=[('val', 'f4'), ('min', 'f4'), ('max', 'f4')]),
                    ['test']], names=['field2', 'field1'])
        t2 = Table([['foo']], names=['field1'])
        result = vstack([t1, t2])
        assert len(result) == 2
        # The missing structured column should be filled with masked/NaN values
        assert np.ma.is_masked(result['field2'][1]) or np.all(result['field2'][1] == 0)

    def test_vstack_structured_column_different_dtype(self):
        """Scenario 3: Both have structured column but with different dtypes."""
        t1 = Table([np.array([(1., 0.5, 1.5)], dtype=[('val', 'f4'), ('min', 'f4'), ('max', 'f4')]),
                    ['test']], names=['field2', 'field1'])
        t2 = Table([np.array([(2.,)], dtype=[('a', 'f8')]),
                    ['foo']], names=['field2', 'field1'])
        with pytest.raises((TypeError, ValueError), match='incompatible|dtype|cast'):
            vstack([t1, t2])

    def test_vstack_structured_mixed_regular(self):
        """Scenario 4: One has structured column, other has regular column with same name."""
        t1 = Table([np.array([(1., 0.5, 1.5)], dtype=[('val', 'f4'), ('min', 'f4'), ('max', 'f4')]),
                    ['test']], names=['field2', 'field1'])
        t2 = Table([[2.0], ['foo']], names=['field2', 'field1'])
        # Should either succeed with conversion or raise clear error
        try:
            result = vstack([t1, t2])
            assert len(result) == 2
        except (TypeError, ValueError) as e:
            assert 'incompatible' in str(e).lower() or 'dtype' in str(e).lower()

    def test_vstack_structured_multiple_tables(self):
        """Scenario 5: Multiple tables with varying structured column presence."""
        t1 = Table([np.array([(1., 0.5, 1.5)], dtype=[('val', 'f4'), ('min', 'f4'), ('max', 'f4')]),
                    [1.0]], names=['s', 'x'])
        t2 = Table([[2.0]], names=['x'])
        t3 = Table([np.array([(3., 1.5, 2.5)], dtype=[('val', 'f4'), ('min', 'f4'), ('max', 'f4')]),
                    [3.0]], names=['s', 'x'])
        result = vstack([t1, t2, t3])
        assert len(result) == 3
        # Rows from t2 should have masked structured column
        assert np.ma.is_masked(result['s'][1]) or np.all(result['s'][1] == 0)

    def test_vstack_structured_different_field_count(self):
        """Scenario 6: Structured columns with different number of fields but same names."""
        t1 = Table([np.array([(1., 0.5, 1.5)], dtype=[('val', 'f4'), ('min', 'f4'), ('max', 'f4')]),
                    ['test']], names=['field2', 'field1'])
        t2 = Table([np.array([(2., 1.0)], dtype=[('val', 'f4'), ('min', 'f4')]),
                    ['foo']], names=['field2', 'field1'])
        # Should either pad missing fields or raise clear error
        try:
            result = vstack([t1, t2])
            assert len(result) == 2
        except (TypeError, ValueError) as e:
            assert 'field' in str(e).lower() or 'incompatible' in str(e).lower()

    def test_vstack_structured_field_order(self):
        """Scenario 7: Structured columns with fields in different order."""
        t1 = Table([np.array([(1., 0.5, 1.5)], dtype=[('val', 'f4'), ('min', 'f4'), ('max', 'f4')]),
                    ['test']], names=['field2', 'field1'])
        t2 = Table([np.array([(1.5, 0.5, 1.)], dtype=[('max', 'f4'), ('min', 'f4'), ('val', 'f4')]),
                    ['foo']], names=['field2', 'field1'])
        result = vstack([t1, t2])
        assert len(result) == 2
        # Fields should be reordered to match first table
        np.testing.assert_array_equal(result['field2']['val'], [1., 1.])

    def test_vstack_structured_mixed_types(self):
        """Scenario 8: Structured column with mixed float and integer fields."""
        t1 = Table([np.array([(1.5, 10), (2.5, 20)], dtype=[('val', 'f4'), ('count', 'i4')]),
                    ['one', 'two']], names=['field2', 'field1'])
        t2 = Table([np.array([(3.5, 30), (4.5, 40)], dtype=[('val', 'f4'), ('count', 'i4')]),
                    ['three', 'four']], names=['field2', 'field1'])
        result = vstack([t1, t2])
        assert len(result) == 4
        assert result['field2'].dtype.names == ('val', 'count')
        np.testing.assert_array_equal(result['field2']['count'], [10, 20, 30, 40])


class TestJoinStructuredColumn:
    """Regression tests for gh-13306: join with structured columns."""

    def test_join_structured_column(self):
        """Join two tables with matching structured column."""
        t1 = Table([np.array([(1., 1), (2., 2)], dtype=[('f', 'f8'), ('i', 'i8')]),
                    ['one', 'two']], names=['structured', 'string'])
        t2 = Table([np.array([(2., 2), (4., 4)], dtype=[('f', 'f8'), ('i', 'i8')]),
                    ['three', 'four']], names=['structured', 'string'])
        result = join(t1, t2, ['structured'], join_type='outer')
        assert len(result) == 3


class TestDStackStructuredColumn:
    """Regression tests for gh-13306: dstack with structured columns."""

    def test_dstack_structured_column(self):
        """dstack two tables with matching structured column."""
        t1 = Table([np.array([(1., 1), (2., 2)], dtype=[('f', 'f8'), ('i', 'i8')]),
                    ['one', 'two']], names=['structured', 'string'])
        t2 = Table([np.array([(3., 3), (4., 4)], dtype=[('f', 'f8'), ('i', 'i8')]),
                    ['three', 'four']], names=['structured', 'string'])
        result = dstack([t1, t2])
        assert result['structured'].shape == (2, 2)