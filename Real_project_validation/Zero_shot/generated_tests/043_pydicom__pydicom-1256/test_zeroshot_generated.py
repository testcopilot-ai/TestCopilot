import pytest
from pydicom.dataset import Dataset
from pydicom.sequence import Sequence
from pydicom.sr.coding import Code
from pydicom.sr.template import Template, TemplateAttributes
from pydicom.sr.codedconcept import CodeSequence


def test_sr_template_contains_raises_typeerror():
    """Test that Template.__contains__ raises TypeError for non-TemplateAttributes."""
    template = Template("test_template")
    # Create a Dataset that is not a TemplateAttributes
    ds = Dataset()
    ds.add_new((0x0008, 0x0100), "SH", "test")
    
    with pytest.raises(TypeError, match="must be a TemplateAttributes instance"):
        _ = ds in template


def test_sr_template_contains_with_valid_attributes():
    """Test that Template.__contains__ works correctly with TemplateAttributes."""
    template = Template("test_template")
    # Create a valid TemplateAttributes
    attrs = TemplateAttributes()
    attrs.add_new((0x0008, 0x0100), "SH", "test")
    
    # Should not raise and should return False (since not actually in template)
    result = attrs in template
    assert result is False


def test_sr_template_contains_with_none():
    """Test that Template.__contains__ raises TypeError for None."""
    template = Template("test_template")
    
    with pytest.raises(TypeError, match="must be a TemplateAttributes instance"):
        _ = None in template


def test_sr_template_contains_with_sequence():
    """Test that Template.__contains__ raises TypeError for Sequence."""
    template = Template("test_template")
    seq = Sequence([Dataset()])
    
    with pytest.raises(TypeError, match="must be a TemplateAttributes instance"):
        _ = seq in template


def test_sr_template_contains_with_code_sequence():
    """Test that Template.__contains__ raises TypeError for CodeSequence."""
    template = Template("test_template")
    code_seq = CodeSequence(Code("12345", "DCM", "Test Code"))
    
    with pytest.raises(TypeError, match="must be a TemplateAttributes instance"):
        _ = code_seq in template


def test_sr_template_contains_with_int():
    """Test that Template.__contains__ raises TypeError for int."""
    template = Template("test_template")
    
    with pytest.raises(TypeError, match="must be a TemplateAttributes instance"):
        _ = 42 in template


def test_sr_template_contains_with_string():
    """Test that Template.__contains__ raises TypeError for string."""
    template = Template("test_template")
    
    with pytest.raises(TypeError, match="must be a TemplateAttributes instance"):
        _ = "test" in template