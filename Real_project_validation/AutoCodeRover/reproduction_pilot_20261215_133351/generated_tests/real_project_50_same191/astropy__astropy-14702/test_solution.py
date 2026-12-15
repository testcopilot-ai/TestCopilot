import pytest
from astropy.table import Table as AstropyTable
from pyvo.dal.adhoc import DatalinkResults
from pyvo.dal.sia2 import SIAResource
from pyvo.dal.tap import TAPResults
from pyvo.dal.query import DALResults
from pyvo.io.vosi.votable import VOTableFile, Resource, Table as VOSITable
from pyvo.io.vosi.tables import Table as VOSITableElement


def _make_votable_results():
    """Create a minimal VOTableFile-based results object for testing repr."""
    from pyvo.dal.query import DALResults
    from pyvo.io.vosi.votable import VOTableFile, Resource, Table as VOSITable
    from pyvo.io.vosi.tables import Table as VOSITableElement
    from pyvo.io.vosi.tables import Field

    votable = VOTableFile()
    resource = Resource()
    votable.resources.append(resource)
    table = VOSITable()
    resource.tables.append(table)
    table.fields.append(Field(name="col1", datatype="char", arraysize="*"))
    table.fields.append(Field(name="col2", datatype="int"))
    table.create_arrays(2)
    table.array[0] = ("a", 1)
    table.array[1] = ("b", 2)
    return votable, table


def test_votable_table_repr_does_not_say_table():
    """The repr of a VOTable table should not be '<Table length=...>'."""
    votable, table = _make_votable_results()
    repr_str = repr(table)
    assert not repr_str.startswith("<Table length="), (
        f"VOTable table repr should not look like astropy Table: {repr_str}"
    )


def test_votable_table_repr_contains_votable():
    """The repr of a VOTable table should indicate it is a VOTable."""
    votable, table = _make_votable_results()
    repr_str = repr(table)
    assert "VOTable" in repr_str, (
        f"VOTable table repr should mention VOTable: {repr_str}"
    )


def test_votable_table_repr_differs_from_astropy_table_repr():
    """VOTable table repr must be distinguishable from astropy Table repr."""
    votable, table = _make_votable_results()
    astropy_table = AstropyTable({"col1": ["a", "b"], "col2": [1, 2]})
    votable_repr = repr(table)
    astropy_repr = repr(astropy_table)
    assert votable_repr != astropy_repr, (
        "VOTable table repr should differ from astropy Table repr"
    )


def test_votable_table_repr_includes_length():
    """The repr should still include the length information."""
    votable, table = _make_votable_results()
    repr_str = repr(table)
    assert "length=2" in repr_str, (
        f"VOTable table repr should include length: {repr_str}"
    )


def test_votable_table_repr_has_angle_brackets():
    """The repr should be wrapped in angle brackets like astropy tables."""
    votable, table = _make_votable_results()
    repr_str = repr(table)
    assert repr_str.startswith("<") and repr_str.endswith(">"), (
        f"VOTable table repr should be wrapped in angle brackets: {repr_str}"
    )


def test_votable_table_repr_not_astropy_table_instance():
    """A VOTable table is not an astropy Table, and repr should reflect that."""
    votable, table = _make_votable_results()
    assert not isinstance(table, AstropyTable)
    repr_str = repr(table)
    assert not repr_str.startswith("<Table length="), (
        f"Non-astropy VOTable table should not use astropy Table repr: {repr_str}"
    )


def test_votable_table_repr_contains_column_names():
    """The repr should still display column names."""
    votable, table = _make_votable_results()
    repr_str = repr(table)
    assert "col1" in repr_str and "col2" in repr_str, (
        f"VOTable table repr should include column names: {repr_str}"
    )
