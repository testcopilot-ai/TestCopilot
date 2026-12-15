import pytest
from sympy import MatrixSymbol, ZeroMatrix, BlockMatrix, block_collapse, Matrix, Symbol, Identity, Zero

def test_block_mul_twice_with_zero_blocks():
    a = MatrixSymbol("a", 2, 2)
    z = ZeroMatrix(2, 2)
    b = BlockMatrix([[a, z], [z, z]])
    result = block_collapse(b * b * b)
    expected = Matrix([[a**3, 0], [0, 0]])
    assert result == expected

def test_block_mul_chain_with_zero_blocks():
    a = MatrixSymbol("a", 2, 2)
    z = ZeroMatrix(2, 2)
    b = BlockMatrix([[a, z], [z, z]])
    result = b._blockmul(b)._blockmul(b)
    expected = Matrix([[a**3, 0], [0, 0]])
    assert result == expected

def test_block_mul_three_times_with_zero_blocks():
    a = MatrixSymbol("a", 2, 2)
    z = ZeroMatrix(2, 2)
    b = BlockMatrix([[a, z], [z, z]])
    result = block_collapse(b * b * b * b)
    expected = Matrix([[a**4, 0], [0, 0]])
    assert result == expected

def test_block_mul_with_mixed_zero_blocks():
    a = MatrixSymbol("a", 2, 2)
    b = MatrixSymbol("b", 2, 2)
    z = ZeroMatrix(2, 2)
    m = BlockMatrix([[a, z], [z, b]])
    result = block_collapse(m * m * m)
    expected = Matrix([[a**3, 0], [0, b**3]])
    assert result == expected

def test_block_mul_with_identity_and_zero_blocks():
    a = MatrixSymbol("a", 2, 2)
    i = Identity(2)
    z = ZeroMatrix(2, 2)
    m = BlockMatrix([[a, z], [z, i]])
    result = block_collapse(m * m * m)
    expected = Matrix([[a**3, 0], [0, i]])
    assert result == expected

def test_block_mul_after_collapse_with_zero_blocks():
    a = MatrixSymbol("a", 2, 2)
    z = ZeroMatrix(2, 2)
    b = BlockMatrix([[a, z], [z, z]])
    collapsed = block_collapse(b * b)
    result = block_collapse(collapsed * b)
    expected = Matrix([[a**3, 0], [0, 0]])
    assert result == expected

def test_block_mul_with_zero_blocks_different_sizes():
    a = MatrixSymbol("a", 3, 3)
    z = ZeroMatrix(3, 3)
    b = BlockMatrix([[a, z], [z, z]])
    result = block_collapse(b * b * b)
    expected = Matrix([[a**3, 0], [0, 0]])
    assert result == expected
