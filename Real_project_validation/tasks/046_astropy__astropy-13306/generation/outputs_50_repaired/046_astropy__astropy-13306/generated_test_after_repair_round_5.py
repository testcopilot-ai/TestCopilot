import numpy as np
from astropy.table import Table, vstack, dstack, join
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
        assert t12.pformat() == [
            'structured [f, i] string',
            '----------------- ------',
            '          (1., 1)    one',
            '          (2., 2)    two',
            '          (3., 3)  three',
            '          (4., 4)   four']

    def test_vstack_one_missing_structured(self):
        """Scenario 2: vstack two tables where one has a structured column and the other lacks it."""
        t1 = Table([np.array([(1., 0.5, 1.5)], dtype=[('val', 'f4'), ('min', 'f4'), ('max', 'f4')]),
                    ['test']], names=['field2', 'field1'])
        t2 = Table([['foo']], names=['field1'])
        t12 = vstack([t1, t2])
        assert t12.pformat() == [
            'field2 [val, min, max] field1',
            '---------------------- ------',
            '      (1.0, 0.5, 1.5)   test',
            '                   --    foo']

    def test_vstack_only_structured_column(self):
        """Scenario 6: vstack two tables where the structured column is the only column in both tables."""
        t1 = Table([np.array([(1., 0.5, 1.5)], dtype=[('val', 'f4'), ('min', 'f4'), ('max', 'f4')])],
                   names=['field2'])
        t2 = Table([np.array([(2., 1.0, 2.0)], dtype=[('val', 'f4'), ('min', 'f4'), ('max', 'f4')])],
                   names=['field2'])
        t12 = vstack([t1, t2])
        assert t12.pformat() == [
            'field2 [val, min, max]',
            '----------------------',
            '      (1.0, 0.5, 1.5)',
            '      (2.0, 1.0, 2.0)']

    def test_vstack_multiple_tables_mixed_structured(self):
        """Scenario 7: vstack three or more tables where some have structured columns and some do not."""
        t1 = Table([np.array([(1., 0.5, 1.5)], dtype=[('val', 'f4'), ('min', 'f4'), ('max', 'f4')]),
                    ['test']], names=['field2', 'field1'])
        t2 = Table([['foo']], names=['field1'])
        t3 = Table([np.array([(2., 1.0, 2.0)], dtype=[('val', 'f4'), ('min', 'f4'), ('max', 'f4')]),
                    ['bar']], names=['field2', 'field1'])
        t123 = vstack([t1, t2, t3])
        assert t123.pformat() == [
            'field2 [val, min, max] field1',
            '---------------------- ------',
            '      (1.0, 0.5, 1.5)   test',
            '                   --    foo',
            '      (2.0, 1.0, 2.0)   bar']


class TestJoinStructuredColumn:
    """Regression tests for gh-13306: join with structured columns."""

    def test_join_structured_column(self):
        """Join two tables with matching structured column."""
        t1 = Table([np.array([(1., 1), (2., 2)], dtype=[('f', 'f8'), ('i', 'i8')]),
                    ['one', 'two']], names=['structured', 'string'])
        t2 = Table([np.array([(2., 2), (4., 4)], dtype=[('f', 'f8'), ('i', 'i8')]),
                    ['three', 'four']], names=['structured', 'string'])
        t12 = join(t1, t2, ['structured'], join_type='outer')
        assert t12.pformat() == [
            'structured [f, i] string_1 string_2',
            '----------------- -------- --------',
            '          (1., 1)      one       --',
            '          (2., 2)      two    three',
            '          (4., 4)       --     four']


class TestDStackStructuredColumn:
    """Regression tests for gh-13306: dstack with structured columns."""

    def test_dstack_structured_column(self):
        """dstack two tables with matching structured column."""
        t1 = Table([np.array([(1., 1), (2., 2)], dtype=[('f', 'f8'), ('i', 'i8')]),
                    ['one', 'two']], names=['structured', 'string'])
        t2 = Table([np.array([(3., 3), (4., 4)], dtype=[('f', 'f8'), ('i', 'i8')]),
                    ['three', 'four']], names=['structured', 'string'])
        t12 = dstack([t1, t2])
        assert t12.pformat() == [
            'structured [f, i]     string   ',
            '------------------ ------------',
            '(1., 1) .. (3., 3) one .. three',
            '(2., 2) .. (4., 4)  two .. four']

    def test_dstack_one_missing_structured(self):
        """dstack two tables where one has a structured column and the other lacks it."""
        t1 = Table([np.array([(1., 1), (2., 2)], dtype=[('f', 'f8'), ('i', 'i8')]),
                    ['one', 'two']], names=['structured', 'string'])
        t2 = Table([['three', 'four']], names=['string'])
        t12 = dstack([t1, t2])
        assert t12.pformat() == [
            'structured [f, i]    string   ',
            '----------------- ------------',
            '   (1.0, 1) .. -- one .. three',
            '   (2.0, 2) .. --  two .. four']