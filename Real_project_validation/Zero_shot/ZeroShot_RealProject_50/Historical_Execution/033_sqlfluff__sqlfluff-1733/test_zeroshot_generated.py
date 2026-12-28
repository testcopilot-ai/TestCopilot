import pytest
from sqlfluff.core import Linter

def test_issue_1733():
    """Test that SQL with multiple CTEs and a trailing comma in the last CTE is handled correctly."""
    sql = """
    WITH
        cte1 AS (
            SELECT 1 AS col1
        ),
        cte2 AS (
            SELECT 2 AS col2
        ),
    SELECT *
    FROM cte1
    JOIN cte2 ON cte1.col1 = cte2.col2
    """
    linter = Linter(dialect="ansi")
    result = linter.lint_string(sql)
    # The bug was that this SQL would cause an unhandled exception or incorrect parsing.
    # After the fix, it should parse without error and produce at least one lint violation
    # (the trailing comma is a syntax issue).
    assert result.violations, "Expected at least one lint violation for trailing comma in CTE"
    # Also ensure no exception was raised during parsing
    assert result.tree is not None, "Parsing should produce a tree, not None"

def test_issue_1733_no_trailing_comma():
    """Test that valid SQL with multiple CTEs (no trailing comma) passes without violations."""
    sql = """
    WITH
        cte1 AS (
            SELECT 1 AS col1
        ),
        cte2 AS (
            SELECT 2 AS col2
        )
    SELECT *
    FROM cte1
    JOIN cte2 ON cte1.col1 = cte2.col2
    """
    linter = Linter(dialect="ansi")
    result = linter.lint_string(sql)
    # This valid SQL should have no violations
    assert not result.violations, "Expected no lint violations for valid CTE syntax"
    assert result.tree is not None, "Parsing should produce a tree"

def test_issue_1733_single_cte_trailing_comma():
    """Test that a single CTE with a trailing comma is also caught."""
    sql = """
    WITH
        cte1 AS (
            SELECT 1 AS col1
        ),
    SELECT *
    FROM cte1
    """
    linter = Linter(dialect="ansi")
    result = linter.lint_string(sql)
    # Should also produce a violation for the trailing comma
    assert result.violations, "Expected at least one lint violation for trailing comma in single CTE"
    assert result.tree is not None, "Parsing should produce a tree"