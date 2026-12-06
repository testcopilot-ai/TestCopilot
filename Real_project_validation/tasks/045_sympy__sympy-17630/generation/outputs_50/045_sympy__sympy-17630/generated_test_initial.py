from sympy import MatrixSymbol, ZeroMatrix, BlockMatrix, block_collapse
from sympy.core.numbers import Zero

def test_issue_17630():
    a = MatrixSymbol("a", 2, 2)
    z = ZeroMatrix(2, 2)
    b = BlockMatrix([[a, z], [z, z]])

    # Scenario 1: block_collapse(b * b * b) should not raise AttributeError
    result = block_collapse(b * b * b)
    assert result == BlockMatrix([[a**3, z], [z, z]])

    # Scenario 2: b._blockmul(b)._blockmul(b) should not raise AttributeError
    result2 = b._blockmul(b)._blockmul(b)
    assert result2 == BlockMatrix([[a**3, z], [z, z]])

    # Scenario 3: After b * b, zero blocks should be ZeroMatrix, not Zero
    intermediate = b._blockmul(b)
    assert isinstance(intermediate.blocks[0, 1], ZeroMatrix)
    assert not isinstance(intermediate.blocks[0, 1], Zero)

    # Scenario 4: After block_collapse(b * b), all blocks should be matrix expressions
    collapsed_intermediate = block_collapse(b * b)
    for i in range(collapsed_intermediate.blockshape[0]):
        for j in range(collapsed_intermediate.blockshape[1]):
            block = collapsed_intermediate.blocks[i, j]
            assert hasattr(block, 'rows') and hasattr(block, 'cols'), \
                f"Block at ({i},{j}) is {type(block)} without rows/cols"

    # Scenario 5: block_collapse(b * b * b) should complete without error
    result3 = block_collapse(b * b * b)
    assert result3 == BlockMatrix([[a**3, z], [z, z]])

    # Scenario 6: colblocksizes should work after b * b
    col_sizes = intermediate.colblocksizes
    assert col_sizes == [2, 2]

    # Scenario 7: All blocks in intermediate should have .rows and .cols
    for i in range(intermediate.blockshape[0]):
        for j in range(intermediate.blockshape[1]):
            block = intermediate.blocks[i, j]
            assert hasattr(block, 'rows') and hasattr(block, 'cols'), \
                f"Block at ({i},{j}) is {type(block)} without rows/cols"

    # Scenario 8: Test with a 3x3 block matrix with zero blocks
    a2 = MatrixSymbol("a2", 2, 2)
    z2 = ZeroMatrix(2, 2)
    b3 = BlockMatrix([[a2, z2, z2], [z2, z2, z2], [z2, z2, z2]])
    result4 = block_collapse(b3 * b3 * b3)
    expected = BlockMatrix([[a2**3, z2, z2], [z2, z2, z2], [z2, z2, z2]])
    assert result4 == expected