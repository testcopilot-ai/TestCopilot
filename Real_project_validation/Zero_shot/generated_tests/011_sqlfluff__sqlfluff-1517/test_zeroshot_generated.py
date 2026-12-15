import pytest
from sqlfluff.core import Linter

def test_issue_1517():
    """Test that SQL with a single backtick in a string literal does not cause an infinite loop."""
    # This SQL contains a string literal with a single backtick inside.
    # The bug caused the parser to hang (infinite loop) when encountering this.
    sql = "SELECT '`' AS test_col;"
    linter = Linter(dialect="ansi")
    # The linter should complete without hanging and return a result.
    result = linter.lint_string(sql)
    # We expect no violations for this simple valid SQL.
    assert len(result.violations) == 0, f"Unexpected lint violations: {result.violations}"

def test_issue_1517_multiple_backticks():
    """Test that SQL with multiple backticks in a string literal does not cause an infinite loop."""
    sql = "SELECT '`a`b`' AS test_col;"
    linter = Linter(dialect="ansi")
    result = linter.lint_string(sql)
    assert len(result.violations) == 0, f"Unexpected lint violations: {result.violations}"

def test_issue_1517_backtick_in_quoted_identifier():
    """Test that SQL with a backtick in a quoted identifier does not cause an infinite loop."""
    # Some dialects allow backtick quoting; this should also not hang.
    sql = "SELECT `test_col` FROM some_table;"
    linter = Linter(dialect="mysql")
    result = linter.lint_string(sql)
    # No violations expected for this simple valid SQL.
    assert len(result.violations) == 0, f"Unexpected lint violations: {result.violations}"

def test_issue_1517_mixed_quotes():
    """Test that SQL with mixed quote types including backtick does not cause an infinite loop."""
    sql = "SELECT '`' AS a, \"`\" AS b, `c` AS d;"
    linter = Linter(dialect="mysql")
    result = linter.lint_string(sql)
    assert len(result.violations) == 0, f"Unexpected lint violations: {result.violations}"