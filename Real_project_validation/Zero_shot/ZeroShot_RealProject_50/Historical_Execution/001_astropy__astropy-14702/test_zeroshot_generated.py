import pytest
from astropy.io.votable import parse
from astropy.io.votable.tree import Table as VOTable
from astropy.table import Table
from io import BytesIO

# Minimal VOTable XML for testing
VOTABLE_XML = b"""<?xml version="1.0" encoding="utf-8"?>
<VOTABLE version="1.4" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
  <RESOURCE>
    <TABLE name="test_table">
      <FIELD name="a" datatype="int"/>
      <DATA>
        <TABLEDATA>
          <TR><TD>1</TD></TR>
          <TR><TD>2</TD></TR>
        </TABLEDATA>
      </DATA>
    </TABLE>
  </RESOURCE>
</VOTABLE>"""


def test_votable_repr_starts_with_votable():
    """Test that VOTable repr starts with '<VOTable' instead of '<Table'."""
    votable = parse(BytesIO(VOTABLE_XML))
    table = votable.get_first_table()
    assert repr(table).startswith("<VOTable"), (
        f"Expected repr to start with '<VOTable', got: {repr(table)}"
    )


def test_votable_repr_not_table():
    """Test that VOTable repr is not identical to astropy Table repr."""
    votable = parse(BytesIO(VOTABLE_XML))
    table = votable.get_first_table()
    table_repr = repr(table.to_table())
    votable_repr = repr(table)
    assert votable_repr != table_repr, (
        "VOTable repr should differ from Table repr"
    )


def test_votable_repr_contains_length():
    """Test that VOTable repr still contains length information."""
    votable = parse(BytesIO(VOTABLE_XML))
    table = votable.get_first_table()
    assert "length=2" in repr(table), (
        f"Expected 'length=2' in repr, got: {repr(table)}"
    )


def test_votable_repr_after_conversion():
    """Test that converted Table has standard repr."""
    votable = parse(BytesIO(VOTABLE_XML))
    table = votable.get_first_table()
    astropy_table = table.to_table()
    assert repr(astropy_table).startswith("<Table"), (
        f"Expected astropy Table repr to start with '<Table', got: {repr(astropy_table)}"
    )


def test_votable_repr_not_instance_of_table():
    """Test that VOTable is not an instance of astropy Table."""
    votable = parse(BytesIO(VOTABLE_XML))
    table = votable.get_first_table()
    assert not isinstance(table, Table), (
        "VOTable should not be an instance of astropy Table"
    )


def test_votable_repr_after_to_table_is_table():
    """Test that .to_table() returns an actual astropy Table."""
    votable = parse(BytesIO(VOTABLE_XML))
    table = votable.get_first_table()
    astropy_table = table.to_table()
    assert isinstance(astropy_table, Table), (
        "to_table() should return an astropy Table instance"
    )


def test_votable_repr_empty_table():
    """Test repr of empty VOTable."""
    empty_xml = b"""<?xml version="1.0" encoding="utf-8"?>
<VOTABLE version="1.4" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
  <RESOURCE>
    <TABLE name="empty_table">
      <FIELD name="a" datatype="int"/>
      <DATA>
        <TABLEDATA>
        </TABLEDATA>
      </DATA>
    </TABLE>
  </RESOURCE>
</VOTABLE>"""
    votable = parse(BytesIO(empty_xml))
    table = votable.get_first_table()
    assert repr(table).startswith("<VOTable"), (
        f"Expected repr to start with '<VOTable', got: {repr(table)}"
    )
    assert "length=0" in repr(table), (
        f"Expected 'length=0' in repr, got: {repr(table)}"
    )