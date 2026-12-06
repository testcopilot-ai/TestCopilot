from sympy import MatrixSymbol, ZeroMatrix, BlockMatrix, block_collapse
from sympy.core.numbers import Zero
from sympy.matrices.expressions.blockmatrix import BlockMatrix

def test_issue_17630():
    a = MatrixSymbol("a", 2, 2)
    z = ZeroMatrix(2, 2)
    b = BlockMatrix([[a, z], [z, z]])

    # Scenario 5: Single multiplication should work
    result1 = block_collapse(b * b)
    expected1 = BlockMatrix([[a**2, z], [z, z]])
    assert result1 == expected1, "Single block multiplication failed"

    # Scenario 6: Zero blocks in result should be ZeroMatrix, not Zero
    assert isinstance(result1.blocks[0, 1], ZeroMatrix), "Zero block is not ZeroMatrix after single multiplication"
    assert isinstance(result1.blocks[1, 0], ZeroMatrix), "Zero block is not ZeroMatrix after single multiplication"
    assert isinstance(result1.blocks[1, 1], ZeroMatrix), "Zero block is not ZeroMatrix after single multiplication"

    # Scenario 1: Double multiplication via block_collapse should succeed
    result2 = block_collapse(b * b * b)
    expected2 = BlockMatrix([[a**3, z], [z, z]])
    assert result2 == expected2, "Double block multiplication via block_collapse failed"

    # Scenario 2: Double multiplication via _blockmul should succeed
    result3 = b._blockmul(b)._blockmul(b)
    expected3 = BlockMatrix([[a**3, z], [z, z]])
    assert result3 == expected3, "Double block multiplication via _blockmul failed"

    # Scenario 3: Zero blocks after single _blockmul should be ZeroMatrix
    result4 = b._blockmul(b)
    assert isinstance(result4.blocks[0, 1], ZeroMatrix), "Zero block is not ZeroMatrix after single _blockmul"
    assert isinstance(result4.blocks[1, 0], ZeroMatrix), "Zero block is not ZeroMatrix after single _blockmul"
    assert isinstance(result4.blocks[1, 1], ZeroMatrix), "Zero block is not ZeroMatrix after single _blockmul"

    # Scenario 4: Triple multiplication via block_collapse should succeed
    result5 = block_collapse(b * b * b * b)
    expected5 = BlockMatrix([[a**4, z], [z, z]])
    assert result5 == expected5, "Triple block multiplication via block_collapse failed"

    # Scenario 7: Double multiplication result should match explicit BlockMatrix
    assert result2 == BlockMatrix([[a**3, z], [z, z]]), "Double multiplication result mismatch"