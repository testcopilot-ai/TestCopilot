import sys
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

from django.test import SimpleTestCase


class TestInstallStubs(SimpleTestCase):
    """Regression tests for stub creation during astropy installation."""

    def setUp(self):
        self.build_lib = tempfile.mkdtemp()
        self.output_dir = tempfile.mkdtemp()
        self.project_dir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil
        shutil.rmtree(self.build_lib, ignore_errors=True)
        shutil.rmtree(self.output_dir, ignore_errors=True)
        shutil.rmtree(self.project_dir, ignore_errors=True)

    def test_install_stubs_imports_create_stubs(self):
        """Test that install_stubs can import create_stubs from astropy.units.typing_utils."""
        from setup import install_stubs

        # Create a mock astropy package in build_lib to simulate installed package
        units_dir = Path(self.build_lib) / 'astropy' / 'units'
        units_dir.mkdir(parents=True, exist_ok=True)
        typing_utils_file = units_dir / 'typing_utils.py'
        typing_utils_file.write_text("""
def create_stubs(output_dir):
    pass
""")
        # Add __init__.py files
        (Path(self.build_lib) / 'astropy' / '__init__.py').write_text("")
        (Path(self.build_lib) / 'astropy' / 'units' / '__init__.py').write_text("")

        # Test that install_stubs can import create_stubs without ImportError
        try:
            install_stubs(self.build_lib, self.output_dir)
        except ImportError as e:
            self.fail(f"install_stubs raised ImportError: {e}")

    def test_install_stubs_creates_stubs_in_output_dir(self):
        """Test that create_stubs is called with the correct output directory."""
        from setup import install_stubs

        # Create a mock astropy package in build_lib
        units_dir = Path(self.build_lib) / 'astropy' / 'units'
        units_dir.mkdir(parents=True, exist_ok=True)
        typing_utils_file = units_dir / 'typing_utils.py'
        typing_utils_file.write_text(""")
def create_stubs(output_dir):
    # Create a marker file to verify stub creation
    (output_dir / 'stubs_created.marker').touch()
""")
        (Path(self.build_lib) / 'astropy' / '__init__.py').write_text("")
        (Path(self.build_lib) / 'astropy' / 'units' / '__init__.py').write_text("")

        install_stubs(self.build_lib, self.output_dir)

        # Verify that stubs were created in the output directory
        marker_file = Path(self.output_dir) / 'stubs_created.marker'
        self.assertTrue(marker_file.exists(), "Stubs were not created in the output directory")

    def test_install_stubs_cleans_sys_path(self):
        """Test that install_stubs removes build_lib from sys.path after execution."""
        from setup import install_stubs

        # Create a mock astropy package in build_lib
        units_dir = Path(self.build_lib) / 'astropy' / 'units'
        units_dir.mkdir(parents=True, exist_ok=True)
        typing_utils_file = units_dir / 'typing_utils.py'
        typing_utils_file.write_text("""
def create_stubs(output_dir):
    pass
""")
        (Path(self.build_lib) / 'astropy' / '__init__.py').write_text("")
        (Path(self.build_lib) / 'astropy' / 'units' / '__init__.py').write_text("")

        original_sys_path = sys.path.copy()
        install_stubs(self.build_lib, self.output_dir)
        self.assertEqual(sys.path, original_sys_path, "sys.path was not restored after install_stubs")

    def test_install_stubs_cleans_sys_path_on_error(self):
        """Test that sys.path is cleaned even if create_stubs raises an exception."""
        from setup import install_stubs

        # Create a mock astropy package in build_lib that raises an error
        units_dir = Path(self.build_lib) / 'astropy' / 'units'
        units_dir.mkdir(parents=True, exist_ok=True)
        typing_utils_file = units_dir / 'typing_utils.py'
        typing_utils_file.write_text("""
def create_stubs(output_dir):
    raise RuntimeError("Stub creation failed")
""")
        (Path(self.build_lib) / 'astropy' / '__init__.py').write_text("")
        (Path(self.build_lib) / 'astropy' / 'units' / '__init__.py').write_text("")

        original_sys_path = sys.path.copy()
        with self.assertRaises(RuntimeError):
            install_stubs(self.build_lib, self.output_dir)
        self.assertEqual(sys.path, original_sys_path, "sys.path was not restored after error in install_stubs")

    def test_install_with_stubs_calls_super_run(self):
        """Test that InstallWithStubs.run() calls super().run() first."""
        from setup import InstallWithStubs

        # Create a mock distribution and command
        with patch.object(InstallWithStubs, 'run') as mock_super_run:
            install_cmd = InstallWithStubs(MagicMock())
            install_cmd.build_lib = self.build_lib
            install_cmd.root = self.output_dir

            # Mock install_stubs to avoid actual import
            with patch('setup.install_stubs') as mock_install_stubs:
                install_cmd.run()
                mock_super_run.assert_called_once()
                mock_install_stubs.assert_called_once_with(self.build_lib, self.output_dir)

    def test_editable_install_with_stubs_calls_super_run(self):
        """Test that EditableInstallWithStubs.run() calls super().run() first."""
        from setup import EditableInstallWithStubs

        with patch.object(EditableInstallWithStubs, 'run') as mock_super_run:
            editable_cmd = EditableInstallWithStubs(MagicMock())
            editable_cmd.project_dir = self.project_dir

            with patch('setup.install_stubs') as mock_install_stubs:
                editable_cmd.run()
                mock_super_run.assert_called_once()
                mock_install_stubs.assert_called_once_with(self.project_dir, self.project_dir)

    def test_install_stubs_with_nonexistent_build_lib(self):
        """Test that install_stubs handles missing build_lib gracefully."""
        from setup import install_stubs

        nonexistent_dir = '/nonexistent/path'
        with self.assertRaises(ImportError):
            install_stubs(nonexistent_dir, self.output_dir)

    def test_install_stubs_with_nonwritable_output_dir(self):
        """Test that install_stubs handles non-writable output directory."""
        from setup import install_stubs

        # Create a mock astropy package in build_lib
        units_dir = Path(self.build_lib) / 'astropy' / 'units'
        units_dir.mkdir(parents=True, exist_ok=True)
        typing_utils_file = units_dir / 'typing_utils.py'
        typing_utils_file.write_text("""
def create_stubs(output_dir):
    raise PermissionError("Cannot write to output directory")
""")
        (Path(self.build_lib) / 'astropy' / '__init__.py').write_text("")
        (Path(self.build_lib) / 'astropy' / 'units' / '__init__.py').write_text("")

        with self.assertRaises(PermissionError):
            install_stubs(self.build_lib, self.output_dir)