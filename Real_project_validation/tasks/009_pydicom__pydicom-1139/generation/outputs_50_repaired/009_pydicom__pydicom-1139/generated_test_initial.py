import unittest
import tempfile
import os
from io import BytesIO
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.tag import Tag
from pydicom.dataelem import DataElement
from pydicom.uid import ExplicitVRLittleEndian, generate_uid


class TestPrivateTagInvalidVR(unittest.TestCase):
    """Regression tests for handling private tags with invalid VRs."""

    def _create_dataset_with_private_tag(self, vr: str, value: bytes, group: int = 0x0029, element: int = 0x1001) -> Dataset:
        """Helper to create a minimal dataset with a private tag."""
        ds = Dataset()
        ds.is_little_endian = True
        ds.is_implicit_VR = False
        ds.file_meta = FileMetaDataset()
        ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.2"  # CT Image Storage
        ds.SOPInstanceUID = generate_uid()
        ds.PatientName = "Test^Patient"
        ds.PatientID = "12345"
        # Add a private tag with the given VR and value
        private_tag = Tag(group, element)
        ds[private_tag] = DataElement(private_tag, vr, value)
        return ds

    def _write_and_read(self, ds: Dataset) -> Dataset:
        """Write dataset to bytes and read it back."""
        with BytesIO() as buffer:
            ds.save_as(buffer, write_like_original=False)
            buffer.seek(0)
            from pydicom import dcmread
            return dcmread(buffer)

    def test_private_tag_invalid_vr_top_level(self):
        """Test reading a dataset with a private tag having an invalid VR (e.g., 'ZZ')."""
        ds = self._create_dataset_with_private_tag("ZZ", b"test_value")
        try:
            result = self._write_and_read(ds)
        except Exception as e:
            self.fail(f"Reading dataset with invalid VR raised exception: {e}")
        # Verify the private tag is accessible
        tag = Tag(0x0029, 0x1001)
        self.assertIn(tag, result)
        self.assertEqual(result[tag].value, b"test_value")

    def test_private_tag_invalid_vr_in_sequence(self):
        """Test reading a dataset with a private tag having invalid VR inside a sequence."""
        ds = Dataset()
        ds.is_little_endian = True
        ds.is_implicit_VR = False
        ds.file_meta = FileMetaDataset()
        ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
        ds.SOPInstanceUID = generate_uid()
        ds.PatientName = "Test^Patient"
        ds.PatientID = "12345"
        # Create a sequence with an item containing a private tag with invalid VR
        item = Dataset()
        item.add(DataElement(Tag(0x0029, 0x1001), "ZZ", b"seq_value"))
        seq = Sequence([item])
        ds.ReferencedPerformedProcedureStepSequence = seq
        try:
            result = self._write_and_read(ds)
        except Exception as e:
            self.fail(f"Reading dataset with invalid VR in sequence raised exception: {e}")
        # Verify the sequence and private tag are accessible
        seq_result = result.ReferencedPerformedProcedureStepSequence
        self.assertEqual(len(seq_result), 1)
        tag = Tag(0x0029, 0x1001)
        self.assertIn(tag, seq_result[0])
        self.assertEqual(seq_result[0][tag].value, b"seq_value")

    def test_private_tag_unexpected_vr(self):
        """Test reading a dataset where a private tag has a valid VR but not the expected one."""
        ds = self._create_dataset_with_private_tag("SH", b"short_value")
        try:
            result = self._write_and_read(ds)
        except Exception as e:
            self.fail(f"Reading dataset with unexpected VR raised exception: {e}")
        tag = Tag(0x0029, 0x1001)
        self.assertIn(tag, result)
        self.assertEqual(result[tag].VR, "SH")
        self.assertEqual(result[tag].value, b"short_value")

    def test_multiple_private_tags_mixed_vr(self):
        """Test reading a dataset with multiple private tags, some valid, some invalid."""
        ds = Dataset()
        ds.is_little_endian = True
        ds.is_implicit_VR = False
        ds.file_meta = FileMetaDataset()
        ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
        ds.SOPInstanceUID = generate_uid()
        ds.PatientName = "Test^Patient"
        ds.PatientID = "12345"
        # Add a valid private tag (LO)
        ds.add(DataElement(Tag(0x0029, 0x1001), "LO", "valid_value"))
        # Add an invalid private tag (ZZ)
        ds.add(DataElement(Tag(0x0029, 0x1002), "ZZ", b"invalid_value"))
        try:
            result = self._write_and_read(ds)
        except Exception as e:
            self.fail(f"Reading dataset with mixed VRs raised exception: {e}")
        # Both tags should be accessible
        tag1 = Tag(0x0029, 0x1001)
        tag2 = Tag(0x0029, 0x1002)
        self.assertIn(tag1, result)
        self.assertIn(tag2, result)
        self.assertEqual(result[tag1].value, "valid_value")
        self.assertEqual(result[tag2].value, b"invalid_value")

    def test_private_tag_numeric_vr_non_numeric_value(self):
        """Test reading a dataset where a private tag has numeric VR but non-numeric value."""
        ds = self._create_dataset_with_private_tag("DS", b"not_a_number")
        try:
            result = self._write_and_read(ds)
        except Exception as e:
            self.fail(f"Reading dataset with numeric VR and non-numeric value raised exception: {e}")
        tag = Tag(0x0029, 0x1001)
        self.assertIn(tag, result)
        # The value should be stored as raw bytes, not converted
        self.assertEqual(result[tag].value, b"not_a_number")

    def test_private_tag_empty_value_invalid_vr(self):
        """Test reading a dataset with a private tag having empty value and invalid VR."""
        ds = self._create_dataset_with_private_tag("ZZ", b"")
        try:
            result = self._write_and_read(ds)
        except Exception as e:
            self.fail(f"Reading dataset with empty value and invalid VR raised exception: {e}")
        tag = Tag(0x0029, 0x1001)
        self.assertIn(tag, result)
        self.assertEqual(result[tag].value, b"")

    def test_private_tag_unknown_vr_with_private_dict_override(self):
        """Test reading a dataset where a private tag has VR 'UN' but is known in private dictionary."""
        # This test requires a private dictionary entry. We'll simulate by adding a known private tag
        # with VR 'UN' and checking that it's read correctly.
        ds = Dataset()
        ds.is_little_endian = True
        ds.is_implicit_VR = False
        ds.file_meta = FileMetaDataset()
        ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
        ds.SOPInstanceUID = generate_uid()
        ds.PatientName = "Test^Patient"
        ds.PatientID = "12345"
        # Add a private tag with VR 'UN' (Unknown)
        ds.add(DataElement(Tag(0x0029, 0x1001), "UN", b"\x00\x01\x02\x03"))
        try:
            result = self._write_and_read(ds)
        except Exception as e:
            self.fail(f"Reading dataset with UN VR raised exception: {e}")
        tag = Tag(0x0029, 0x1001)
        self.assertIn(tag, result)
        # The VR should remain 'UN' if no private dictionary override applies
        self.assertEqual(result[tag].VR, "UN")
        self.assertEqual(result[tag].value, b"\x00\x01\x02\x03")


if __name__ == "__main__":
    unittest.main()