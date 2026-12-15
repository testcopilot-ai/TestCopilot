import pytest
from pydicom.dataset import Dataset
from pydicom.sequence import Sequence
from pydicom.datadict import tag_for_keyword
from pydicom.tag import Tag

def test_sequence_item_removal_does_not_affect_other_items():
    """Test that removing an item from a sequence does not corrupt other items."""
    ds = Dataset()
    # Create a sequence with two items
    seq = Sequence()
    
    item1 = Dataset()
    item1.PatientName = "Test^Patient1"
    item1.PatientID = "ID1"
    
    item2 = Dataset()
    item2.PatientName = "Test^Patient2"
    item2.PatientID = "ID2"
    
    seq.append(item1)
    seq.append(item2)
    
    ds.ReferencedStudySequence = seq
    
    # Remove the first item
    del ds.ReferencedStudySequence[0]
    
    # The remaining item should still have correct data
    remaining = ds.ReferencedStudySequence[0]
    assert remaining.PatientName == "Test^Patient2"
    assert remaining.PatientID == "ID2"

def test_sequence_item_insertion_preserves_order():
    """Test that inserting an item into a sequence preserves order of other items."""
    ds = Dataset()
    seq = Sequence()
    
    item1 = Dataset()
    item1.PatientName = "First"
    item2 = Dataset()
    item2.PatientName = "Second"
    item3 = Dataset()
    item3.PatientName = "Third"
    
    seq.append(item1)
    seq.append(item3)
    
    # Insert item2 at position 1
    seq.insert(1, item2)
    
    ds.ReferencedStudySequence = seq
    
    assert ds.ReferencedStudySequence[0].PatientName == "First"
    assert ds.ReferencedStudySequence[1].PatientName == "Second"
    assert ds.ReferencedStudySequence[2].PatientName == "Third"

def test_sequence_clear_removes_all_items():
    """Test that clearing a sequence removes all items."""
    ds = Dataset()
    seq = Sequence()
    
    item1 = Dataset()
    item1.PatientName = "Test"
    item2 = Dataset()
    item2.PatientName = "Test2"
    
    seq.append(item1)
    seq.append(item2)
    
    ds.ReferencedStudySequence = seq
    
    ds.ReferencedStudySequence.clear()
    
    assert len(ds.ReferencedStudySequence) == 0

def test_sequence_pop_returns_correct_item():
    """Test that popping an item from a sequence returns the correct item."""
    ds = Dataset()
    seq = Sequence()
    
    item1 = Dataset()
    item1.PatientName = "First"
    item2 = Dataset()
    item2.PatientName = "Second"
    
    seq.append(item1)
    seq.append(item2)
    
    ds.ReferencedStudySequence = seq
    
    popped = ds.ReferencedStudySequence.pop(0)
    
    assert popped.PatientName == "First"
    assert len(ds.ReferencedStudySequence) == 1
    assert ds.ReferencedStudySequence[0].PatientName == "Second"

def test_sequence_remove_by_value():
    """Test that removing an item by value from a sequence works correctly."""
    ds = Dataset()
    seq = Sequence()
    
    item1 = Dataset()
    item1.PatientName = "Test1"
    item2 = Dataset()
    item2.PatientName = "Test2"
    item3 = Dataset()
    item3.PatientName = "Test3"
    
    seq.append(item1)
    seq.append(item2)
    seq.append(item3)
    
    ds.ReferencedStudySequence = seq
    
    ds.ReferencedStudySequence.remove(item2)
    
    assert len(ds.ReferencedStudySequence) == 2
    assert ds.ReferencedStudySequence[0].PatientName == "Test1"
    assert ds.ReferencedStudySequence[1].PatientName == "Test3"

def test_sequence_extend_works_correctly():
    """Test that extending a sequence with another sequence works."""
    ds = Dataset()
    seq1 = Sequence()
    seq2 = Sequence()
    
    item1 = Dataset()
    item1.PatientName = "A"
    item2 = Dataset()
    item2.PatientName = "B"
    item3 = Dataset()
    item3.PatientName = "C"
    
    seq1.append(item1)
    seq1.append(item2)
    seq2.append(item3)
    
    ds.ReferencedStudySequence = seq1
    ds.ReferencedStudySequence.extend(seq2)
    
    assert len(ds.ReferencedStudySequence) == 3
    assert ds.ReferencedStudySequence[0].PatientName == "A"
    assert ds.ReferencedStudySequence[1].PatientName == "B"
    assert ds.ReferencedStudySequence[2].PatientName == "C"

def test_sequence_reverse_works_correctly():
    """Test that reversing a sequence works correctly."""
    ds = Dataset()
    seq = Sequence()
    
    item1 = Dataset()
    item1.PatientName = "First"
    item2 = Dataset()
    item2.PatientName = "Second"
    item3 = Dataset()
    item3.PatientName = "Third"
    
    seq.append(item1)
    seq.append(item2)
    seq.append(item3)
    
    ds.ReferencedStudySequence = seq
    ds.ReferencedStudySequence.reverse()
    
    assert ds.ReferencedStudySequence[0].PatientName == "Third"
    assert ds.ReferencedStudySequence[1].PatientName == "Second"
    assert ds.ReferencedStudySequence[2].PatientName == "First"

def test_sequence_sort_works_correctly():
    """Test that sorting a sequence works correctly."""
    ds = Dataset()
    seq = Sequence()
    
    item1 = Dataset()
    item1.PatientName = "Charlie"
    item2 = Dataset()
    item2.PatientName = "Alpha"
    item3 = Dataset()
    item3.PatientName = "Bravo"
    
    seq.append(item1)
    seq.append(item2)
    seq.append(item3)
    
    ds.ReferencedStudySequence = seq
    ds.ReferencedStudySequence.sort(key=lambda x: x.PatientName)
    
    assert ds.ReferencedStudySequence[0].PatientName == "Alpha"
    assert ds.ReferencedStudySequence[1].PatientName == "Bravo"
    assert ds.ReferencedStudySequence[2].PatientName == "Charlie"

def test_sequence_contains_works_correctly():
    """Test that 'in' operator works correctly for sequence."""
    ds = Dataset()
    seq = Sequence()
    
    item1 = Dataset()
    item1.PatientName = "Test"
    item2 = Dataset()
    item2.PatientName = "Test2"
    
    seq.append(item1)
    seq.append(item2)
    
    ds.ReferencedStudySequence = seq
    
    assert item1 in ds.ReferencedStudySequence
    assert item2 in ds.ReferencedStudySequence
    
    item3 = Dataset()
    item3.PatientName = "Test3"
    assert item3 not in ds.ReferencedStudySequence

def test_sequence_iteration_works_correctly():
    """Test that iterating over a sequence works correctly."""
    ds = Dataset()
    seq = Sequence()
    
    names = ["Test1", "Test2", "Test3"]
    for name in names:
        item = Dataset()
        item.PatientName = name
        seq.append(item)
    
    ds.ReferencedStudySequence = seq
    
    iterated_names = [item.PatientName for item in ds.ReferencedStudySequence]
    assert iterated_names == names