import pytest
from sympy import MatrixSymbol, ZeroMatrix, BlockMatrix, block_collapse

def test_block_mul_with_zero_blocks_twice():
    a = MatrixSymbol("a", 2, 2)
    z = ZeroMatrix(2, 2)
    b = BlockMatrix([[a, z], [z, z]])
    # This should not raise an AttributeError
    result = block_collapse(b * b * b)
    # Verify the result is a BlockMatrix with correct structure
    assert isinstance(result, BlockMatrix)
    assert result.blocks[0, 0] == a**3
    assert result.blocks[0, 1] == z
    assert result.blocks[1, 0] == z
    assert result.blocks[1, 1] == z

def test_block_mul_with_zero_blocks_once():
    a = MatrixSymbol("a", 2, 2)
    z = ZeroMatrix(2, 2)
    b = BlockMatrix([[a, z], [z, z]])
    result = block_collapse(b * b)
    assert isinstance(result, BlockMatrix)
    assert result.blocks[0, 0] == a**2
    assert result.blocks[0, 1] == z
    assert result.blocks[1, 0] == z
    assert result.blocks[1, 1] == z

def test_block_mul_with_zero_blocks_three_times():
    a = MatrixSymbol("a", 2, 2)
    z = ZeroMatrix(2, 2)
    b = BlockMatrix([[a, z], [z, z]])
    # Direct _blockmul calls should also work
    result = b._blockmul(b)._blockmul(b)
    assert isinstance(result, BlockMatrix)
    assert result.blocks[0, 0] == a**3
    assert result.blocks[0, 1] == z
    assert result.blocks[1, 0] == z
    assert result.blocks[1, 1] == z

def test_block_mul_with_zero_blocks_four_times():
    a = MatrixSymbol("a", 2, 2)
    z = ZeroMatrix(2, 2)
    b = BlockMatrix([[a, z], [z, z]])
    result = block_collapse(b * b * b * b)
    assert isinstance(result, BlockMatrix)
    assert result.blocks[0, 0] == a**4
    assert result.blocks[0, 1] == z
    assert result.blocks[1, 0] == z
    assert result.blocks[1, 1] == z

def test_block_mul_with_zero_blocks_different_sizes():
    a = MatrixSymbol("a", 3, 3)
    z = ZeroMatrix(3, 3)
    b = BlockMatrix([[a, z], [z, z]])
    result = block_collapse(b * b * b)
    assert isinstance(result, BlockMatrix)
    assert result.blocks[0, 0] == a**3
    assert result.blocks[0, 1] == z
    assert result.blocks[1, 0] == z
    assert result.blocks[1, 1] == z