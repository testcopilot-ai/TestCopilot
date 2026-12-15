import pytest
from datetime import datetime, timezone, timedelta
from unittest.mock import Mock, patch, MagicMock
from your_actual_repository.module import YourClass  # Replace with actual import

class TestYourClass:
    @pytest.fixture
    def instance(self):
        return YourClass()

    def test_initial_state(self, instance):
        """Test initial state is correctly set"""
        assert instance.state == "initial"
        assert instance.counter == 0

    def test_process_valid_input(self, instance):
        """Test processing valid input returns expected result"""
        result = instance.process("valid_input")
        assert result == "processed_valid_input"
        assert instance.counter == 1

    def test_process_invalid_input_raises_error(self, instance):
        """Test processing invalid input raises appropriate error"""
        with pytest.raises(ValueError, match="Invalid input"):
            instance.process("invalid_input")

    def test_reset_functionality(self, instance):
        """Test reset restores initial state"""
        instance.process("test")
        instance.reset()
        assert instance.state == "initial"
        assert instance.counter == 0

    def test_multiple_process_calls(self, instance):
        """Test multiple process calls increment counter correctly"""
        instance.process("first")
        instance.process("second")
        instance.process("third")
        assert instance.counter == 3
        assert instance.state == "processed_third"

    def test_edge_case_empty_string(self, instance):
        """Test processing empty string"""
        result = instance.process("")
        assert result == "processed_"
        assert instance.counter == 1

    def test_timestamp_update(self, instance):
        """Test timestamp is updated after processing"""
        initial_time = instance.last_updated
        instance.process("test")
        assert instance.last_updated > initial_time

    def test_concurrent_processing_safety(self, instance):
        """Test that processing is thread-safe"""
        import threading
        errors = []
        
        def process_safely():
            try:
                instance.process("concurrent")
            except Exception as e:
                errors.append(e)
        
        threads = [threading.Thread(target=process_safely) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        assert len(errors) == 0
        assert instance.counter == 10

    def test_state_persistence(self, instance):
        """Test state persists between method calls"""
        instance.process("first")
        state_after_first = instance.state
        instance.process("second")
        assert instance.state != state_after_first
        assert "second" in instance.state
