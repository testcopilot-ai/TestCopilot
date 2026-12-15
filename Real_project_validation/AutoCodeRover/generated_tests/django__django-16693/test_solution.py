import pytest
from django.template import engines
from django.template.context import make_context
from django.template.backends.django import DjangoTemplates
from django.http import HttpRequest

class TestContextProcessorErrorMessages:
    """Tests for improved error messages when context processors return wrong types."""
    
    def test_context_processor_returns_none(self):
        """Test that returning None from a context processor gives a clear error."""
        engine = engines['django']
        template = engine.from_string("Hello {{ name }}")
        
        def bad_processor(request):
            # Missing return statement - returns None
            data = {"name": "World"}
        
        request = HttpRequest()
        request.META['SERVER_NAME'] = 'testserver'
        request.META['SERVER_PORT'] = '80'
        
        with pytest.raises(TypeError) as excinfo:
            template.render({}, request, context_processors=[bad_processor])
        
        error_msg = str(excinfo.value)
        assert "context processor" in error_msg.lower() or "returned None" in error_msg
        assert "NoneType" in error_msg or "None" in error_msg
    
    def test_context_processor_returns_string(self):
        """Test that returning a string from a context processor gives a clear error."""
        engine = engines['django']
        template = engine.from_string("Hello {{ name }}")
        
        def bad_processor(request):
            return "not a dict"
        
        request = HttpRequest()
        request.META['SERVER_NAME'] = 'testserver'
        request.META['SERVER_PORT'] = '80'
        
        with pytest.raises(TypeError) as excinfo:
            template.render({}, request, context_processors=[bad_processor])
        
        error_msg = str(excinfo.value)
        assert "context processor" in error_msg.lower()
        assert "dict" in error_msg or "iterable" in error_msg
    
    def test_context_processor_returns_list(self):
        """Test that returning a list from a context processor gives a clear error."""
        engine = engines['django']
        template = engine.from_string("Hello {{ name }}")
        
        def bad_processor(request):
            return ["item1", "item2"]
        
        request = HttpRequest()
        request.META['SERVER_NAME'] = 'testserver'
        request.META['SERVER_PORT'] = '80'
        
        with pytest.raises(TypeError) as excinfo:
            template.render({}, request, context_processors=[bad_processor])
        
        error_msg = str(excinfo.value)
        assert "context processor" in error_msg.lower()
        assert "dict" in error_msg or "mapping" in error_msg
    
    def test_context_processor_returns_integer(self):
        """Test that returning an integer from a context processor gives a clear error."""
        engine = engines['django']
        template = engine.from_string("Hello {{ name }}")
        
        def bad_processor(request):
            return 42
        
        request = HttpRequest()
        request.META['SERVER_NAME'] = 'testserver'
        request.META['SERVER_PORT'] = '80'
        
        with pytest.raises(TypeError) as excinfo:
            template.render({}, request, context_processors=[bad_processor])
        
        error_msg = str(excinfo.value)
        assert "context processor" in error_msg.lower()
        assert "int" in error_msg or "integer" in error_msg
    
    def test_context_processor_returns_empty_dict(self):
        """Test that returning an empty dict from a context processor works fine."""
        engine = engines['django']
        template = engine.from_string("Hello {{ name }}")
        
        def good_processor(request):
            return {}
        
        request = HttpRequest()
        request.META['SERVER_NAME'] = 'testserver'
        request.META['SERVER_PORT'] = '80'
        
        # This should not raise an error
        result = template.render({"name": "World"}, request, context_processors=[good_processor])
        assert result == "Hello World"
    
    def test_context_processor_raises_exception(self):
        """Test that exceptions from context processors are still propagated."""
        engine = engines['django']
        template = engine.from_string("Hello {{ name }}")
        
        def broken_processor(request):
            raise ValueError("Something went wrong in processor")
        
        request = HttpRequest()
        request.META['SERVER_NAME'] = 'testserver'
        request.META['SERVER_PORT'] = '80'
        
        with pytest.raises(ValueError) as excinfo:
            template.render({}, request, context_processors=[broken_processor])
        
        assert "Something went wrong in processor" in str(excinfo.value)
    
    def test_multiple_context_processors_one_bad(self):
        """Test that error message identifies which processor failed among many."""
        engine = engines['django']
        template = engine.from_string("Hello {{ name }}")
        
        def good_processor(request):
            return {"extra": "data"}
        
        def bad_processor(request):
            return None
        
        request = HttpRequest()
        request.META['SERVER_NAME'] = 'testserver'
        request.META['SERVER_PORT'] = '80'
        
        with pytest.raises(TypeError) as excinfo:
            template.render({}, request, context_processors=[good_processor, bad_processor])
        
        error_msg = str(excinfo.value)
        assert "context processor" in error_msg.lower()
        assert "bad_processor" in error_msg or "None" in error_msg
