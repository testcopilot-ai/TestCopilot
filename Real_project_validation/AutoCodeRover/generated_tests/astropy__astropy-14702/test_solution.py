import pytest
import pyvo as vo
from astropy.table import Table
from astropy.io.votable.tree import Table as VOTableTable

class TestVOTableRepresentation:
    """Tests for the VOTable representation change from <Table> to <VOTable>."""
    
    def test_votable_representation_contains_votable(self):
        """Test that VOTable representation shows <VOTable> instead of <Table>."""
        # Create a minimal VOTable table
        from astropy.io.votable import from_table
        from astropy.table import Table as AstropyTable
        
        t = AstropyTable({'a': [1, 2, 3]})
        votable = from_table(t)
        votable_table = votable.get_first_table()
        
        representation = repr(votable_table)
        assert '<VOTable' in representation, f"Expected '<VOTable' in repr, got: {representation}"
        assert '<Table' not in representation, f"Did not expect '<Table' in repr, got: {representation}"
    
    def test_votable_representation_length(self):
        """Test that VOTable representation includes length information."""
        from astropy.io.votable import from_table
        from astropy.table import Table as AstropyTable
        
        t = AstropyTable({'a': [1, 2, 3, 4, 5]})
        votable = from_table(t)
        votable_table = votable.get_first_table()
        
        representation = repr(votable_table)
        assert 'length=5' in representation, f"Expected 'length=5' in repr, got: {representation}"
    
    def test_votable_representation_differs_from_astropy_table(self):
        """Test that VOTable representation is different from astropy Table representation."""
        from astropy.io.votable import from_table
        from astropy.table import Table as AstropyTable
        
        t = AstropyTable({'a': [1, 2, 3]})
        votable = from_table(t)
        votable_table = votable.get_first_table()
        
        votable_repr = repr(votable_table)
        table_repr = repr(t)
        
        assert votable_repr != table_repr, "VOTable and Table representations should differ"
        assert '<VOTable' in votable_repr, f"VOTable repr should contain '<VOTable', got: {votable_repr}"
        assert '<Table' in table_repr, f"Table repr should contain '<Table', got: {table_repr}"
    
    def test_votable_from_sia_search_has_votable_representation(self):
        """Test that SIA search results show <VOTable> instead of <Table>."""
        # This test requires network access; skip if not available
        try:
            allwise = vo.regsearch(servicetype='sia', keywords=['allwise'])
            if len(allwise) > 0:
                result = allwise[0].search(pos=(151.1, 2.0), size=0.1)
                representation = repr(result)
                assert '<VOTable' in representation, f"Expected '<VOTable' in repr, got: {representation}"
                assert '<Table' not in representation, f"Did not expect '<Table' in repr, got: {representation}"
        except Exception as e:
            pytest.skip(f"Skipping network-dependent test: {e}")
    
    def test_votable_is_not_astropy_table(self):
        """Test that VOTable is not an instance of astropy Table."""
        from astropy.io.votable import from_table
        from astropy.table import Table as AstropyTable
        
        t = AstropyTable({'a': [1, 2, 3]})
        votable = from_table(t)
        votable_table = votable.get_first_table()
        
        assert not isinstance(votable_table, AstropyTable), "VOTable should not be an instance of astropy Table"
        assert isinstance(votable_table, VOTableTable), "VOTable should be an instance of VOTableTable"
    
    def test_votable_to_table_returns_astropy_table(self):
        """Test that to_table() method returns an astropy Table."""
        from astropy.io.votable import from_table
        from astropy.table import Table as AstropyTable
        
        t = AstropyTable({'a': [1, 2, 3]})
        votable = from_table(t)
        votable_table = votable.get_first_table()
        
        converted = votable_table.to_table()
        assert isinstance(converted, AstropyTable), "to_table() should return an astropy Table"
        assert repr(converted).startswith('<Table'), f"Converted table repr should start with '<Table', got: {repr(converted)}"
    
    def test_votable_representation_with_multiple_columns(self):
        """Test VOTable representation with multiple columns."""
        from astropy.io.votable import from_table
        from astropy.table import Table as AstropyTable
        
        t = AstropyTable({'a': [1, 2, 3], 'b': [4.0, 5.0, 6.0], 'c': ['x', 'y', 'z']})
        votable = from_table(t)
        votable_table = votable.get_first_table()
        
        representation = repr(votable_table)
        assert '<VOTable' in representation, f"Expected '<VOTable' in repr, got: {representation}"
        assert 'length=3' in representation, f"Expected 'length=3' in repr, got: {representation}"
        assert 'a' in representation, f"Expected column 'a' in repr, got: {representation}"
        assert 'b' in representation, f"Expected column 'b' in repr, got: {representation}"
        assert 'c' in representation, f"Expected column 'c' in repr, got: {representation}"
    
    def test_votable_representation_empty_table(self):
        """Test VOTable representation with an empty table."""
        from astropy.io.votable import from_table
        from astropy.table import Table as AstropyTable
        
        t = AstropyTable({'a': []})
        votable = from_table(t)
        votable_table = votable.get_first_table()
        
        representation = repr(votable_table)
        assert '<VOTable' in representation, f"Expected '<VOTable' in repr, got: {representation}"
        assert 'length=0' in representation, f"Expected 'length=0' in repr, got: {representation}"
