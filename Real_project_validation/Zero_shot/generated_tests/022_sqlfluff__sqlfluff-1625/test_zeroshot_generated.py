import pytest
from sqlfluff.core import Linter

def test_issue_1625():
    """Test that SQLFluff correctly handles inline comments in CREATE TABLE statements."""
    sql = """
    CREATE TABLE foo (
        a INT, -- comment
        b INT
    );
    """
    linter = Linter()
    result = linter.lint_string(sql)
    # The bug was that inline comments in CREATE TABLE caused a parse error.
    # After the fix, the SQL should parse without violations.
    assert len(result.violations) == 0, f"Expected no violations, got: {result.violations}"

def test_issue_1625_multiple_comments():
    """Test multiple inline comments in CREATE TABLE."""
    sql = """
    CREATE TABLE bar (
        id INT PRIMARY KEY, -- primary key
        name VARCHAR(100), -- name column
        created_at TIMESTAMP -- timestamp
    );
    """
    linter = Linter()
    result = linter.lint_string(sql)
    assert len(result.violations) == 0, f"Expected no violations, got: {result.violations}"

def test_issue_1625_comment_after_column_type():
    """Test inline comment directly after column type without comma."""
    sql = """
    CREATE TABLE baz (
        col1 INT -- comment
    );
    """
    linter = Linter()
    result = linter.lint_string(sql)
    assert len(result.violations) == 0, f"Expected no violations, got: {result.violations}"

def test_issue_1625_comment_before_comma():
    """Test inline comment before comma (edge case)."""
    sql = """
    CREATE TABLE qux (
        a INT -- comment
        , b INT
    );
    """
    linter = Linter()
    result = linter.lint_string(sql)
    assert len(result.violations) == 0, f"Expected no violations, got: {result.violations}"

def test_issue_1625_comment_with_default():
    """Test inline comment with DEFAULT value."""
    sql = """
    CREATE TABLE quux (
        status VARCHAR(20) DEFAULT 'active' -- default status
    );
    """
    linter = Linter()
    result = linter.lint_string(sql)
    assert len(result.violations) == 0, f"Expected no violations, got: {result.violations}"