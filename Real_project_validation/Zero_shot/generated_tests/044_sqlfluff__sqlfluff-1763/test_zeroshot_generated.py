import pytest
from sqlfluff.core import Linter

def test_issue_1763():
    """Test that SQL with a comment after a comma in a SELECT statement is parsed correctly.
    
    This test reproduces the bug described in issue #1763 where a comment after a comma
    in a SELECT statement causes a parse error.
    """
    sql = """
    SELECT
        a, -- comment
        b
    FROM foo
    """
    linter = Linter(dialect="ansi")
    result = linter.lint_string(sql)
    # The lint should not produce any parsing errors
    violations = [v for v in result.violations if v.rule_code() == "L003"]
    # There should be no parsing errors
    assert not any(v.rule_code() == "L000" for v in result.violations), (
        f"Parsing error found: {[v for v in result.violations if v.rule_code() == 'L000']}"
    )
    # The SQL should be parseable without errors
    parsed = linter.parse_string(sql)
    assert parsed.tree is not None, "SQL should be parseable"
    assert len(parsed.violations) == 0, f"Parse violations: {parsed.violations}"

def test_issue_1763_multiple_comments():
    """Test multiple comments after commas in a SELECT statement."""
    sql = """
    SELECT
        a, -- first comment
        b, -- second comment
        c
    FROM foo
    """
    linter = Linter(dialect="ansi")
    result = linter.lint_string(sql)
    # Should not have parsing errors
    assert not any(v.rule_code() == "L000" for v in result.violations), (
        f"Parsing error found: {[v for v in result.violations if v.rule_code() == 'L000']}"
    )
    parsed = linter.parse_string(sql)
    assert parsed.tree is not None
    assert len(parsed.violations) == 0

def test_issue_1763_inline_comment_after_comma():
    """Test inline comment after comma without newline."""
    sql = "SELECT a, -- comment\nb FROM foo"
    linter = Linter(dialect="ansi")
    result = linter.lint_string(sql)
    assert not any(v.rule_code() == "L000" for v in result.violations), (
        f"Parsing error found: {[v for v in result.violations if v.rule_code() == 'L000']}"
    )
    parsed = linter.parse_string(sql)
    assert parsed.tree is not None
    assert len(parsed.violations) == 0

def test_issue_1763_comment_after_last_comma():
    """Test comment after the last comma in a SELECT list."""
    sql = """
    SELECT
        a,
        b, -- trailing comment
        c
    FROM foo
    """
    linter = Linter(dialect="ansi")
    result = linter.lint_string(sql)
    assert not any(v.rule_code() == "L000" for v in result.violations), (
        f"Parsing error found: {[v for v in result.violations if v.rule_code() == 'L000']}"
    )
    parsed = linter.parse_string(sql)
    assert parsed.tree is not None
    assert len(parsed.violations) == 0