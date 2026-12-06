import numpy as np
from astropy.table import Table, vstack, hstack, dstack, join
import pytest


class TestVStackStructuredColumn:
    """Regression tests for gh-13306: vstack'ing structured array tables fails with casting error."""

    def test_vstack_both_structured_same_dtype(self):
        """Scenario 1: vstack two tables where both have a structured column with identical dtype."""
        t1 = Table([np.array([(1., 1), (2., 2)], dtype=[('f', 'f8'), ('i', 'i8')]),
                    ['one', 'two']], names=['structured', 'string'])
        t2 = Table([np.array([(3., 3), (4., 4)], dtype=[('f', 'f8'), ('i', 'i8')]),
                    ['three', 'four']], names=['structured', 'string'])
        t12 = vstack([t1, t2])
        assert len(t12) == 4
        assert t12['structured'].dtype == np.dtype([('f', 'f8'), ('i', 'i8')])
        assert t12['structured'][0] == (1., 1)
        assert t12['structured'][3] == (4., 4)

    def test_vstack_one_missing_structured(self):
        """Scenario 2: vstack two tables where one has a structured column and the other lacks it."""
        t1 = Table([np.array([(1., 0.5, 1.5)], dtype=[('val', 'f4'), ('min', 'f4'), ('max', 'f4')]),
                    ['test']], names=['field2', 'field1'])
        t2 = Table([['foo']], names=['field1'])
        t12 = vstack([t1, t2])
        assert len(t12) == 2
        # The missing structured column should be filled with masked/None
        assert t12['field2'][1] is np.ma.masked or t12['field2'][1] is None

    def test_vstack_structured_different_field_names(self):
        """Scenario 3: vstack two tables where both have a structured column but with different field names."""
        t1 = Table([np.array([(1.,)], dtype=[('a', 'f4')]), ['x']], names=['struct', 'label'])
        t2 = Table([np.array([(2.,)], dtype=[('b', 'f4')]), ['y']], names=['struct', 'label'])
        # Should either succeed or raise a clear error, not a cryptic casting error
        try:
            t12 = vstack([t1, t2])
            # If it succeeds, check that the result is reasonable
            assert len(t12) == 2
        except TypeError as e:
            if 'Cannot cast' in str(e):
                pytest.fail(f"Unexpected casting error: {e}")
            else:
                raise

    def test_vstack_structured_different_field_types(self):
        """Scenario 4: vstack two tables where both have a structured column with same field names but different types."""
        t1 = Table([np.array([(1.,)], dtype=[('val', 'f4')]), ['x']], names=['struct', 'label'])
        t2 = Table([np.array([(2.,)], dtype=[('val', 'f8')]), ['y']], names=['struct', 'label'])
        # Should either succeed (with type promotion) or raise a clear error
        try:
            t12 = vstack([t1, t2])
            assert len(t12) == 2
        except TypeError as e:
            if 'Cannot cast' in str(e):
                pytest.fail(f"Unexpected casting error: {e}")
            else:
                raise

    def test_vstack_structured_different_field_count(self):
        """Scenario 5: vstack two tables where both have a structured column with same dtype but different number of fields."""
        t1 = Table([np.array([(1., 2.)], dtype=[('a', 'f4'), ('b', 'f4')]), ['x']], names=['struct', 'label'])
        t2 = Table([np.array([(3.,)], dtype=[('a', 'f4')]), ['y']], names=['struct', 'label'])
        # Should either succeed (with missing fields filled) or raise a clear error
        try:
            t12 = vstack([t1, t2])
            assert len(t12) == 2
        except TypeError as e:
            if 'Cannot cast' in str(e):
                pytest.fail(f"Unexpected casting error: {e}")
            else:
                raise

    def test_vstack_only_structured_column(self):
        """Scenario 6: vstack two tables where the structured column is the only column in both tables."""
        t1 = Table([np.array([(1., 0.5, 1.5)], dtype=[('val', 'f4'), ('min', 'f4'), ('max', 'f4')])],
                   names=['field2'])
        t2 = Table([np.array([(2., 1.0, 2.0)], dtype=[('val', 'f4'), ('min', 'f4'), ('max', 'f4')])],
                   names=['field2'])
        t12 = vstack([t1, t2])
        assert len(t12) == 2
        assert t12['field2'].dtype == np.dtype([('val', 'f4'), ('min', 'f4'), ('max', 'f4')])

    def test_vstack_multiple_tables_mixed_structured(self):
        """Scenario 7: vstack three or more tables where some have structured columns and some do not."""
        t1 = Table([np.array([(1., 0.5, 1.5)], dtype=[('val', 'f4'), ('min', 'f4'), ('max', 'f4')]),
                    ['test']], names=['field2', 'field1'])
        t2 = Table([['foo']], names=['field1'])
        t3 = Table([np.array([(2., 1.0, 2.0)], dtype=[('val', 'f4'), ('min', 'f4'), ('max', 'f4')]),
                    ['bar']], names=['field2', 'field1'])
        t123 = vstack([t1, t2, t3])
        assert len(t123) == 3
        # Check that the structured column is present and properly masked for the missing row
        assert t123['field2'][1] is np.ma.masked or t123['field2'][1] is None

    def test_vstack_structured_with_subarray(self):
        """Scenario 8: vstack tables where the structured column has a multi-dimensional sub-array."""
        t1 = Table([np.array([((1., 2., 3.),)], dtype=[('pos', 'f4', (3,))]), ['x']],
                   names=['struct', 'label'])
        t2 = Table([np.array([((4., 5., 6.),)], dtype=[('pos', 'f4', (3,))]), ['y']],
                   names=['struct', 'label'])
        t12 = vstack([t1, t2])
        assert len(t12) == 2
        assert t12['struct'].dtype == np.dtype([('pos', 'f4', (3,))])
        assert np.all(t12['struct'][0]['pos'] == [1., 2., 3.])
        assert np.all(t12['struct'][1]['pos'] == [4., 5., 6.])


class TestJoinStructuredColumn:
    """Regression tests for gh-13306: join with structured columns."""

    def test_join_structured_column(self):
        """Join two tables with matching structured column."""
        t1 = Table([np.array([(1., 1), (2., 2)], dtype=[('f', 'f8'), ('i', 'i8')]),
                    ['one', 'two']], names=['structured', 'string'])
        t2 = Table([np.array([(2., 2), (4., 4)], dtype=[('f', 'f8'), ('i', 'i8')]),
                    ['three', 'four']], names=['structured', 'string'])
        t12 = join(t1, t2, ['structured'], join_type='outer')
        assert len(t12) == 3


class TestDStackStructuredColumn:
    """Regression tests for gh-13306: dstack with structured columns."""

    def test_dstack_structured_column(self):
        """dstack two tables with matching structured column."""
        t1 = Table([np.array([(1., 1), (2., 2)], dtype=[('f', 'f8'), ('i', 'i8')]),
                    ['one', 'two']], names=['structured', 'string'])
        t2 = Table([np.array([(3., 3), (4., 4)], dtype=[('f', 'f8'), ('i', 'i8')]),
                    ['three', 'four']], names=['structured', 'string'])
        t12 = dstack([t1, t2])
        assert t12['structured'].shape == (2, 2)