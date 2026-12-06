import os
import tempfile
from io import StringIO

from astropy.io.votable import parse, from_table
from astropy.table import Table
from astropy.io.votable.tree import Table as VOTableTable
import numpy as np

# Minimal VOTable XML for testing
SIMPLE_VOTABLE = """<?xml version="1.0" encoding="utf-8"?>
<VOTABLE version="1.4" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
  <RESOURCE>
    <TABLE name="test_table">
      <FIELD name="col1" datatype="int"/>
      <DATA>
        <TABLEDATA>
          <TR><TD>1</TD></TR>
          <TR><TD>2</TD></TR>
          <TR><TD>3</TD></TR>
          <TR><TD>4</TD></TR>
        </TABLEDATA>
      </DATA>
    </TABLE>
  </RESOURCE>
</VOTABLE>"""

EMPTY_VOTABLE = """<?xml version="1.0" encoding="utf-8"?>
<VOTABLE version="1.4" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
  <RESOURCE>
    <TABLE name="empty_table">
      <FIELD name="col1" datatype="int"/>
      <DATA>
        <TABLEDATA>
        </TABLEDATA>
      </DATA>
    </TABLE>
  </RESOURCE>
</VOTABLE>"""

NO_COLUMN_VOTABLE = """<?xml version="1.0" encoding="utf-8"?>
<VOTABLE version="1.4" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
  <RESOURCE>
    <TABLE name="no_col_table">
      <DATA>
        <TABLEDATA>
        </TABLEDATA>
      </DATA>
    </TABLE>
  </RESOURCE>
</VOTABLE>"""

MULTI_COL_VOTABLE = """<?xml version="1.0" encoding="utf-8"?>
<VOTABLE version="1.4" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
  <RESOURCE>
    <TABLE name="multi_col_table">
      <FIELD name="a" datatype="int"/>
      <FIELD name="b" datatype="double"/>
      <FIELD name="c" datatype="string"/>
      <DATA>
        <TABLEDATA>
          <TR><TD>1</TD><TD>1.5</TD><TD>foo</TD></TR>
          <TR><TD>2</TD><TD>2.5</TD><TD>bar</TD></TR>
        </TABLEDATA>
      </DATA>
    </TABLE>
  </RESOURCE>
</VOTABLE>"""


class TestVOTableRepr:
    """Regression tests for VOTable Table repr change from <Table to <VOTable."""

    def setup_method(self):
        # Parse simple VOTable
        self.votable = parse(StringIO(SIMPLE_VOTABLE))
        self.table = self.votable.get_first_table()

        # Parse empty table
        self.empty_votable = parse(StringIO(EMPTY_VOTABLE))
        self.empty_table = self.empty_votable.get_first_table()

        # Parse multi-column table
        self.multi_votable = parse(StringIO(MULTI_COL_VOTABLE))
        self.multi_table = self.multi_votable.get_first_table()

        # Parse no-column table
        self.nocol_votable = parse(StringIO(NO_COLUMN_VOTABLE))
        self.nocol_table = self.nocol_votable.get_first_table()

    def test_repr_starts_with_votable(self):
        """Scenario 1: Verify that the repr of a VOTable Table object starts with '<VOTable'."""
        assert repr(self.table).startswith("<VOTable"), (
            f"Expected repr to start with '<VOTable', got: {repr(self.table)}"
        )

    def test_repr_contains_same_data_as_table(self):
        """Scenario 2: Verify that the repr contains the same data as the astropy Table repr."""
        votable_repr = repr(self.table)
        astropy_table = self.table.to_table()
        astropy_repr = repr(astropy_table)
        # Replace '<VOTable' with '<Table' to compare the rest
        modified_votable_repr = votable_repr.replace("<VOTable", "<Table", 1)
        assert modified_votable_repr == astropy_repr, (
            f"VOTable repr data differs from astropy Table repr.\n"
            f"VOTable repr: {votable_repr}\n"
            f"Astropy repr: {astropy_repr}"
        )

    def test_repr_empty_table(self):
        """Scenario 3: Verify that the repr of an empty VOTable Table starts with '<VOTable length=0>'."""
        assert repr(self.empty_table).startswith("<VOTable length=0>"), (
            f"Expected repr to start with '<VOTable length=0>', got: {repr(self.empty_table)}"
        )

    def test_repr_multi_column_table(self):
        """Scenario 4: Verify that the repr of a multi-column table starts with '<VOTable'."""
        assert repr(self.multi_table).startswith("<VOTable"), (
            f"Expected repr to start with '<VOTable', got: {repr(self.multi_table)}"
        )

    def test_repr_astropy_table_unchanged(self):
        """Scenario 5: Verify that the repr of astropy Table still starts with '<Table'."""
        astropy_table = self.table.to_table()
        assert repr(astropy_table).startswith("<Table"), (
            f"Expected astropy Table repr to start with '<Table', got: {repr(astropy_table)}"
        )

    def test_repr_is_string(self):
        """Scenario 6: Verify that the repr is a non-empty string."""
        r = repr(self.table)
        assert isinstance(r, str), "repr should be a string"
        assert len(r) > 0, "repr should not be empty"

    def test_repr_no_columns_table(self):
        """Scenario 7: Verify that the repr of a table with no columns starts with '<VOTable'."""
        r = repr(self.nocol_table)
        assert r.startswith("<VOTable"), (
            f"Expected repr to start with '<VOTable', got: {r}"
        )

    def test_repr_through_binary(self):
        """Scenario 8: Verify that the repr works for binary encoding."""
        # Create a VOTable with binary encoding
        t = Table({'a': [1, 2, 3]})
        votable = from_table(t)
        votable.get_first_table().format = 'binary'
        # Write to string and re-parse to get binary encoding
        buf = StringIO()
        votable.to_xml(buf)
        buf.seek(0)
        parsed = parse(buf)
        table = parsed.get_first_table()
        assert repr(table).startswith("<VOTable"), (
            f"Expected repr to start with '<VOTable' for binary encoding, got: {repr(table)}"
        )

    def test_repr_through_binary2(self):
        """Scenario 8: Verify that the repr works for binary2 encoding."""
        t = Table({'a': [1, 2, 3]})
        votable = from_table(t)
        votable.get_first_table().format = 'binary2'
        buf = StringIO()
        votable.to_xml(buf)
        buf.seek(0)
        parsed = parse(buf)
        table = parsed.get_first_table()
        assert repr(table).startswith("<VOTable"), (
            f"Expected repr to start with '<VOTable' for binary2 encoding, got: {repr(table)}"
        )

    def test_repr_through_tabledata(self):
        """Scenario 8: Verify that the repr works for tabledata encoding."""
        t = Table({'a': [1, 2, 3]})
        votable = from_table(t)
        votable.get_first_table().format = 'tabledata'
        buf = StringIO()
        votable.to_xml(buf)
        buf.seek(0)
        parsed = parse(buf)
        table = parsed.get_first_table()
        assert repr(table).startswith("<VOTable"), (
            f"Expected repr to start with '<VOTable' for tabledata encoding, got: {repr(table)}"
        )