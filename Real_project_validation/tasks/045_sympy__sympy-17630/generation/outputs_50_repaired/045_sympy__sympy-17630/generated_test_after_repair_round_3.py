from sympy import MatrixSymbol, ZeroMatrix, BlockMatrix, block_collapse

def test_issue_17630():
    a = MatrixSymbol("a", 2, 2)
    z = ZeroMatrix(2, 2)
    b = BlockMatrix([[a, z], [z, z]])

    # Single multiplication via block_collapse should succeed
    result1 = block_collapse(b * b)
    expected1 = BlockMatrix([[a**2, z], [z, z]])
    assert result1 == expected1, "Single block multiplication failed"

    # Double multiplication via block_collapse should succeed
    result2 = block_collapse(b * b * b)
    expected2 = BlockMatrix([[a**3, z], [z, z]])
    assert result2 == expected2, "Double block multiplication via block_collapse failed"

    # Triple multiplication via block_collapse should succeed
    result3 = block_collapse(b * b * b * b)
    expected3 = BlockMatrix([[a**4, z], [z, z]])
    assert result3 == expected3, "Triple block multiplication via block_collapse failed"

    # Zero blocks in result should be ZeroMatrix, not Zero
    assert isinstance(result1.args[0][0, 1], ZeroMatrix), "Zero block is not ZeroMatrix after single multiplication"
    assert isinstance(result1.args[0][1, 0], ZeroMatrix), "Zero block is not ZeroMatrix after single multiplication"
    assert isinstance(result1.args[0][1, 1], ZeroMatrix), "Zero block is not ZeroMatrix after single multiplication"