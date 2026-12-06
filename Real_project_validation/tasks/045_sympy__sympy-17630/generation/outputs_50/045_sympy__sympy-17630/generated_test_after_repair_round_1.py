from sympy import MatrixSymbol, ZeroMatrix, BlockMatrix, block_collapse

def test_issue_17630():
    a = MatrixSymbol("a", 2, 2)
    z = ZeroMatrix(2, 2)
    b = BlockMatrix([[a, z], [z, z]])

    # Scenario 1: block_collapse(b * b * b) should not raise AttributeError
    result = block_collapse(b * b * b)
    assert result == BlockMatrix([[a**3, z], [z, z]])

    # Scenario 2: b._blockmul(b)._blockmul(b) should succeed
    result2 = b._blockmul(b)._blockmul(b)
    assert result2 == BlockMatrix([[a**3, z], [z, z]])

    # Scenario 3: After b * b, zero blocks should be ZeroMatrix, not Zero
    intermediate = block_collapse(b * b)
    assert isinstance(intermediate.blocks[0, 1], ZeroMatrix)

    # Scenario 5: block_collapse(b * b * b) should complete without error
    result5 = block_collapse(b * b * b)
    assert result5 == BlockMatrix([[a**3, z], [z, z]])