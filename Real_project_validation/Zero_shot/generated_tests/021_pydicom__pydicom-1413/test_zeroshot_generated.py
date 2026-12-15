import pytest
from pydicom.dataset import Dataset
from pydicom.uid import generate_uid

def test_dataset_private_tag_removal():
    """Test that removing a private tag from a dataset works correctly."""
    ds = Dataset()
    # Add a private tag (0x0041, 0x1010) with a private creator
    ds.add_new(0x00411010, "LO", "TestValue")
    ds[0x00411010].private_creator = "TEST_CREATOR"
    
    # Verify tag exists
    assert 0x00411010 in ds
    
    # Remove the tag
    del ds[0x00411010]
    
    # Verify tag is removed
    assert 0x00411010 not in ds

def test_dataset_private_tag_removal_with_multiple():
    """Test removing a private tag when multiple private tags exist."""
    ds = Dataset()
    # Add multiple private tags
    ds.add_new(0x00411010, "LO", "Value1")
    ds[0x00411010].private_creator = "CREATOR1"
    
    ds.add_new(0x00411020, "LO", "Value2")
    ds[0x00411020].private_creator = "CREATOR2"
    
    # Remove first tag
    del ds[0x00411010]
    
    # Verify first tag is removed but second still exists
    assert 0x00411010 not in ds
    assert 0x00411020 in ds
    assert ds[0x00411020].value == "Value2"

def test_dataset_private_tag_removal_does_not_affect_other_tags():
    """Test that removing a private tag doesn't affect other unrelated tags."""
    ds = Dataset()
    # Add a private tag
    ds.add_new(0x00411010, "LO", "PrivateValue")
    ds[0x00411010].private_creator = "CREATOR"
    
    # Add a standard tag
    ds.PatientName = "Test^Patient"
    
    # Remove private tag
    del ds[0x00411010]
    
    # Verify standard tag is unaffected
    assert ds.PatientName == "Test^Patient"
    assert 0x00411010 not in ds

def test_dataset_private_tag_removal_with_private_blocks():
    """Test removing a private tag that is part of a private block."""
    ds = Dataset()
    # Add a private tag with a specific private creator
    ds.add_new(0x00411010, "LO", "TestValue")
    ds[0x00411010].private_creator = "MY_CREATOR"
    
    # Verify the private block exists
    private_block = ds.private_block(0x0041, "MY_CREATOR")
    assert private_block is not None
    
    # Remove the tag
    del ds[0x00411010]
    
    # Verify tag is removed from dataset
    assert 0x00411010 not in ds
    
    # Verify private block still exists but tag is gone
    private_block = ds.private_block(0x0041, "MY_CREATOR")
    assert private_block is not None
    # The private block should still exist but the specific tag should be gone
    assert 0x1010 not in private_block

def test_dataset_private_tag_removal_with_sequence():
    """Test removing a private tag from within a sequence."""
    ds = Dataset()
    # Create a sequence with a private tag
    seq_ds = Dataset()
    seq_ds.add_new(0x00411010, "LO", "SeqValue")
    seq_ds[0x00411010].private_creator = "SEQ_CREATOR"
    
    from pydicom.sequence import Sequence
    ds.ReferencedStudySequence = [seq_ds]
    
    # Remove the private tag from the sequence item
    del ds.ReferencedStudySequence[0][0x00411010]
    
    # Verify tag is removed from the sequence item
    assert 0x00411010 not in ds.ReferencedStudySequence[0]