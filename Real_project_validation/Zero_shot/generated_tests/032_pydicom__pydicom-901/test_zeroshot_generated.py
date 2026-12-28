import pytest
from pydicom.dataset import Dataset
from pydicom.sequence import Sequence
from pydicom.tag import Tag
from pydicom.dataelem import DataElement


def test_sequence_item_removal_does_not_affect_other_items():
    """Test that removing an item from a Sequence does not corrupt other items."""
    ds = Dataset()
    seq = Sequence()
    
    # Create three items with different data
    item1 = Dataset()
    item1.PatientName = "Test^One"
    item1.PatientID = "001"
    
    item2 = Dataset()
    item2.PatientName = "Test^Two"
    item2.PatientID = "002"
    
    item3 = Dataset()
    item3.PatientName = "Test^Three"
    item3.PatientID = "003"
    
    seq.append(item1)
    seq.append(item2)
    seq.append(item3)
    
    ds.ReferencedStudySequence = seq
    
    # Remove the second item
    del ds.ReferencedStudySequence[1]
    
    # Check remaining items are correct
    assert len(ds.ReferencedStudySequence) == 2
    assert ds.ReferencedStudySequence[0].PatientID == "001"
    assert ds.ReferencedStudySequence[1].PatientID == "003"
    
    # Check that the remaining items still have correct attributes
    assert ds.ReferencedStudySequence[0].PatientName == "Test^One"
    assert ds.ReferencedStudySequence[1].PatientName == "Test^Three"


def test_sequence_item_insertion_maintains_order():
    """Test that inserting an item into a Sequence maintains correct ordering."""
    ds = Dataset()
    seq = Sequence()
    
    item1 = Dataset()
    item1.PatientName = "First"
    item1.PatientID = "001"
    
    item2 = Dataset()
    item2.PatientName = "Third"
    item2.PatientID = "003"
    
    seq.append(item1)
    seq.append(item2)
    
    ds.ReferencedStudySequence = seq
    
    # Insert an item in the middle
    item_mid = Dataset()
    item_mid.PatientName = "Second"
    item_mid.PatientID = "002"
    
    ds.ReferencedStudySequence.insert(1, item_mid)
    
    # Check order is correct
    assert len(ds.ReferencedStudySequence) == 3
    assert ds.ReferencedStudySequence[0].PatientID == "001"
    assert ds.ReferencedStudySequence[1].PatientID == "002"
    assert ds.ReferencedStudySequence[2].PatientID == "003"
    
    # Check names match
    assert ds.ReferencedStudySequence[0].PatientName == "First"
    assert ds.ReferencedStudySequence[1].PatientName == "Second"
    assert ds.ReferencedStudySequence[2].PatientName == "Third"


def test_sequence_clear_empties_sequence():
    """Test that clearing a Sequence removes all items."""
    ds = Dataset()
    seq = Sequence()
    
    for i in range(5):
        item = Dataset()
        item.PatientID = str(i)
        seq.append(item)
    
    ds.ReferencedStudySequence = seq
    
    assert len(ds.ReferencedStudySequence) == 5
    
    ds.ReferencedStudySequence.clear()
    
    assert len(ds.ReferencedStudySequence) == 0


def test_sequence_pop_returns_correct_item():
    """Test that popping an item from a Sequence returns the correct item."""
    ds = Dataset()
    seq = Sequence()
    
    item1 = Dataset()
    item1.PatientName = "First"
    item1.PatientID = "001"
    
    item2 = Dataset()
    item2.PatientName = "Second"
    item2.PatientID = "002"
    
    seq.append(item1)
    seq.append(item2)
    
    ds.ReferencedStudySequence = seq
    
    # Pop the last item
    popped = ds.ReferencedStudySequence.pop()
    
    assert popped.PatientID == "002"
    assert popped.PatientName == "Second"
    assert len(ds.ReferencedStudySequence) == 1
    assert ds.ReferencedStudySequence[0].PatientID == "001"


def test_sequence_remove_removes_first_occurrence():
    """Test that remove() removes the first occurrence of an item."""
    ds = Dataset()
    seq = Sequence()
    
    item_a = Dataset()
    item_a.PatientName = "Duplicate"
    item_a.PatientID = "A"
    
    item_b = Dataset()
    item_b.PatientName = "Unique"
    item_b.PatientID = "B"
    
    item_c = Dataset()
    item_c.PatientName = "Duplicate"
    item_c.PatientID = "C"
    
    seq.append(item_a)
    seq.append(item_b)
    seq.append(item_c)
    
    ds.ReferencedStudySequence = seq
    
    # Remove the first "Duplicate" item
    ds.ReferencedStudySequence.remove(item_a)
    
    assert len(ds.ReferencedStudySequence) == 2
    assert ds.ReferencedStudySequence[0].PatientID == "B"
    assert ds.ReferencedStudySequence[1].PatientID == "C"


def test_sequence_extend_adds_multiple_items():
    """Test that extend() adds multiple items to the end of a Sequence."""
    ds = Dataset()
    seq = Sequence()
    
    item1 = Dataset()
    item1.PatientID = "001"
    
    seq.append(item1)
    
    ds.ReferencedStudySequence = seq
    
    # Create items to extend
    item2 = Dataset()
    item2.PatientID = "002"
    
    item3 = Dataset()
    item3.PatientID = "003"
    
    ds.ReferencedStudySequence.extend([item2, item3])
    
    assert len(ds.ReferencedStudySequence) == 3
    assert ds.ReferencedStudySequence[0].PatientID == "001"
    assert ds.ReferencedStudySequence[1].PatientID == "002"
    assert ds.ReferencedStudySequence[2].PatientID == "003"


def test_sequence_reverse_reverses_order():
    """Test that reverse() reverses the order of items in a Sequence."""
    ds = Dataset()
    seq = Sequence()
    
    for i in range(3):
        item = Dataset()
        item.PatientID = str(i)
        seq.append(item)
    
    ds.ReferencedStudySequence = seq
    
    ds.ReferencedStudySequence.reverse()
    
    assert ds.ReferencedStudySequence[0].PatientID == "2"
    assert ds.ReferencedStudySequence[1].PatientID == "1"
    assert ds.ReferencedStudySequence[2].PatientID == "0"


def test_sequence_sort_sorts_items():
    """Test that sort() sorts items in a Sequence based on a key function."""
    ds = Dataset()
    seq = Sequence()
    
    item_c = Dataset()
    item_c.PatientName = "Charlie"
    item_c.PatientID = "003"
    
    item_a = Dataset()
    item_a.PatientName = "Alpha"
    item_a.PatientID = "001"
    
    item_b = Dataset()
    item_b.PatientName = "Bravo"
    item_b.PatientID = "002"
    
    seq.append(item_c)
    seq.append(item_a)
    seq.append(item_b)
    
    ds.ReferencedStudySequence = seq
    
    ds.ReferencedStudySequence.sort(key=lambda x: x.PatientName)
    
    assert ds.ReferencedStudySequence[0].PatientName == "Alpha"
    assert ds.ReferencedStudySequence[1].PatientName == "Bravo"
    assert ds.ReferencedStudySequence[2].PatientName == "Charlie"


def test_sequence_count_counts_occurrences():
    """Test that count() returns the correct number of occurrences."""
    ds = Dataset()
    seq = Sequence()
    
    item1 = Dataset()
    item1.PatientID = "001"
    
    item2 = Dataset()
    item2.PatientID = "002"
    
    seq.append(item1)
    seq.append(item2)
    seq.append(item1)  # Duplicate
    
    ds.ReferencedStudySequence = seq
    
    assert ds.ReferencedStudySequence.count(item1) == 2
    assert ds.ReferencedStudySequence.count(item2) == 1


def test_sequence_index_finds_correct_position():
    """Test that index() returns the correct index of an item."""
    ds = Dataset()
    seq = Sequence()
    
    item1 = Dataset()
    item1.PatientID = "001"
    
    item2 = Dataset()
    item2.PatientID = "002"
    
    seq.append(item1)
    seq.append(item2)
    
    ds.ReferencedStudySequence = seq
    
    assert ds.ReferencedStudySequence.index(item1) == 0
    assert ds.ReferencedStudySequence.index(item2) == 1


def test_sequence_contains_checks_membership():
    """Test that 'in' operator works correctly for Sequence."""
    ds = Dataset()
    seq = Sequence()
    
    item1 = Dataset()
    item1.PatientID = "001"
    
    item2 = Dataset()
    item2.PatientID = "002"
    
    seq.append(item1)
    
    ds.ReferencedStudySequence = seq
    
    assert item1 in ds.ReferencedStudySequence
    assert item2 not in ds.ReferencedStudySequence


def test_sequence_iteration_yields_all_items():
    """Test that iterating over a Sequence yields all items."""
    ds = Dataset()
    seq = Sequence()
    
    items = []
    for i in range(3):
        item = Dataset()
        item.PatientID = str(i)
        items.append(item)
        seq.append(item)
    
    ds.ReferencedStudySequence = seq
    
    iterated_items = list(ds.ReferencedStudySequence)
    assert len(iterated_items) == 3
    for original, iterated in zip(items, iterated_items):
        assert original is iterated


def test_sequence_length_after_operations():
    """Test that len() returns correct length after various operations."""
    ds = Dataset()
    seq = Sequence()
    
    ds.ReferencedStudySequence = seq
    
    assert len(ds.ReferencedStudySequence) == 0
    
    # Add items
    for i in range(3):
        item = Dataset()
        item.PatientID = str(i)
        ds.ReferencedStudySequence.append(item)
    
    assert len(ds.ReferencedStudySequence) == 3
    
    # Remove one
    ds.ReferencedStudySequence.pop()
    assert len(ds.ReferencedStudySequence) == 2
    
    # Clear
    ds.ReferencedStudySequence.clear()
    assert len(ds.ReferencedStudySequence) == 0