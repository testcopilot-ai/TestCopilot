import pytest
import numpy as np
from astropy.table import Table, vstack, dstack, join


def test_vstack_structured_column_missing():
    """
    Test that vstack works when one table has a structured column
    and the other does not (regression test for gh-13306).
    """
    a = Table([dict(field1='test', field2=(1., 0.5, 1.5))],
              dtype=[str, [('val', 'f4'), ('min', 'f4'), ('max', 'f4')]])
    b = Table([dict(field1='foo')])
    result = vstack((a, b))
    assert len(result) == 2
    assert result['field1'][0] == 'test'
    assert result['field1'][1] == 'foo'
    # The missing structured column should be filled with zeros
    assert result['field2'][0] == (1.0, 0.5, 1.5)
    assert result['field2'][1] == (0.0, 0.0, 0.0)


def test_vstack_structured_column_both_present():
    """
    Test that vstack works when both tables have the same structured column.
    """
    t1 = Table([np.array([(1., 1), (2., 2)], dtype=[('f', 'f8'), ('i', 'i8')]),
                ['one', 'two']], names=['structured', 'string'])
    t2 = Table([np.array([(3., 3), (4., 4)], dtype=[('f', 'f8'), ('i', 'i8')]),
                ['three', 'four']], names=['structured', 'string'])
    result = vstack([t1, t2])
    assert len(result) == 4
    assert result['structured'][0] == (1.0, 1)
    assert result['structured'][1] == (2.0, 2)
    assert result['structured'][2] == (3.0, 3)
    assert result['structured'][3] == (4.0, 4)


def test_dstack_structured_column_missing():
    """
    Test that dstack works when one table has a structured column
    and the other does not (regression test for gh-13306).
    """
    a = Table([dict(field1='test', field2=(1., 0.5, 1.5))],
              dtype=[str, [('val', 'f4'), ('min', 'f4'), ('max', 'f4')]])
    b = Table([dict(field1='foo')])
    result = dstack((a, b))
    assert len(result) == 1
    # The missing structured column should be filled with zeros
    assert result['field2'][0][0] == (1.0, 0.5, 1.5)
    assert result['field2'][0][1] == (0.0, 0.0, 0.0)


def test_dstack_structured_column_both_present():
    """
    Test that dstack works when both tables have the same structured column.
    """
    t1 = Table([np.array([(1., 1), (2., 2)], dtype=[('f', 'f8'), ('i', 'i8')]),
                ['one', 'two']], names=['structured', 'string'])
    t2 = Table([np.array([(3., 3), (4., 4)], dtype=[('f', 'f8'), ('i', 'i8')]),
                ['three', 'four']], names=['structured', 'string'])
    result = dstack([t1, t2])
    assert len(result) == 2
    assert result['structured'][0][0] == (1.0, 1)
    assert result['structured'][0][1] == (3.0, 3)
    assert result['structured'][1][0] == (2.0, 2)
    assert result['structured'][1][1] == (4.0, 4)


def test_join_structured_column_missing():
    """
    Test that join works when one table has a structured column
    and the other does not (regression test for gh-13306).
    """
    t1 = Table([np.array([(1., 1), (2., 2)], dtype=[('f', 'f8'), ('i', 'i8')]),
                ['one', 'two']], names=['structured', 'string'])
    t2 = Table([np.array([(2., 2), (4., 4)], dtype=[('f', 'f8'), ('i', 'i8')]),
                ['three', 'four']], names=['structured', 'string'])
    result = join(t1, t2, ['structured'], join_type='outer')
    assert len(result) == 3
    # Check that the structured column values are correct
    assert result['structured'][0] == (1.0, 1)
    assert result['structured'][1] == (2.0, 2)
    assert result['structured'][2] == (4.0, 4)
    # Check that missing string values are masked
    assert result['string_1'][0] == 'one'
    assert result['string_1'][1] == 'two'
    assert result['string_1'][2] is np.ma.masked
    assert result['string_2'][0] is np.ma.masked
    assert result['string_2'][1] == 'three'
    assert result['string_2'][2] == 'four'