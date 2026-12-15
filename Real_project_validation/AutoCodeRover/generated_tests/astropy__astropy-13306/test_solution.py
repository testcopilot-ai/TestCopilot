import pytest
import numpy as np
from astropy.table import Table, vstack

def test_vstack_structured_array_with_missing_field():
    a = Table([dict(field1='test', field2=(1., 0.5, 1.5))],
              dtype=[str, [('val', 'f4'), ('min', 'f4'), ('max', 'f4')]])
    b = Table([dict(field1='foo')])
    result = vstack((a, b))
    assert len(result) == 2
    assert result['field1'][0] == 'test'
    assert result['field1'][1] == 'foo'
    assert result['field2'][0] == (1., 0.5, 1.5)

def test_vstack_structured_array_with_all_fields():
    a = Table([dict(field1='test', field2=(1., 0.5, 1.5))],
              dtype=[str, [('val', 'f4'), ('min', 'f4'), ('max', 'f4')]])
    b = Table([dict(field1='foo', field2=(2., 1.0, 2.5))],
              dtype=[str, [('val', 'f4'), ('min', 'f4'), ('max', 'f4')]])
    result = vstack((a, b))
    assert len(result) == 2
    assert result['field2'][0] == (1., 0.5, 1.5)
    assert result['field2'][1] == (2., 1.0, 2.5)

def test_vstack_structured_array_with_none_field():
    a = Table([dict(field1='test', field2=(1., 0.5, 1.5))],
              dtype=[str, [('val', 'f4'), ('min', 'f4'), ('max', 'f4')]])
    b = Table([dict(field1='foo', field2=None)])
    result = vstack((a, b))
    assert len(result) == 2
    assert result['field2'][0] == (1., 0.5, 1.5)
    assert result['field2'][1] is None

def test_vstack_structured_array_multiple_rows():
    a = Table([dict(field1='test', field2=(1., 0.5, 1.5)),
               dict(field1='test2', field2=(2., 1.0, 2.5))],
              dtype=[str, [('val', 'f4'), ('min', 'f4'), ('max', 'f4')]])
    b = Table([dict(field1='foo')])
    result = vstack((a, b))
    assert len(result) == 3
    assert result['field2'][0] == (1., 0.5, 1.5)
    assert result['field2'][1] == (2., 1.0, 2.5)
    assert result['field2'][2] is None

def test_vstack_structured_array_reverse_order():
    a = Table([dict(field1='foo')])
    b = Table([dict(field1='test', field2=(1., 0.5, 1.5))],
              dtype=[str, [('val', 'f4'), ('min', 'f4'), ('max', 'f4')]])
    result = vstack((a, b))
    assert len(result) == 2
    assert result['field1'][0] == 'foo'
    assert result['field1'][1] == 'test'
    assert result['field2'][1] == (1., 0.5, 1.5)

def test_vstack_structured_array_with_different_dtype_order():
    a = Table([dict(field1='test', field2=(1., 0.5, 1.5))],
              dtype=[str, [('val', 'f4'), ('min', 'f4'), ('max', 'f4')]])
    b = Table([dict(field1='foo', field2=(2., 1.0, 2.5))],
              dtype=[str, [('min', 'f4'), ('val', 'f4'), ('max', 'f4')]])
    result = vstack((a, b))
    assert len(result) == 2
    assert result['field2'][0] == (1., 0.5, 1.5)
    assert result['field2'][1] == (2., 1.0, 2.5)

def test_vstack_structured_array_with_extra_field():
    a = Table([dict(field1='test', field2=(1., 0.5, 1.5))],
              dtype=[str, [('val', 'f4'), ('min', 'f4'), ('max', 'f4')]])
    b = Table([dict(field1='foo', field2=(2., 1.0, 2.5), field3='extra')],
              dtype=[str, [('val', 'f4'), ('min', 'f4'), ('max', 'f4')], str])
    result = vstack((a, b))
    assert len(result) == 2
    assert result['field2'][0] == (1., 0.5, 1.5)
    assert result['field2'][1] == (2., 1.0, 2.5)
    assert result['field3'][1] == 'extra'
