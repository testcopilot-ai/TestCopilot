import pytest
import threading
from requests.auth import HTTPDigestAuth
from requests.exceptions import ConnectionError
from requests.adapters import HTTPAdapter
import requests


class TestDigestAuthThreadSafety:
    """Test that HTTPDigestAuth is thread-safe and doesn't share state between threads."""

    def test_digest_auth_thread_local_state(self):
        """Verify that each thread gets its own state in HTTPDigestAuth."""
        auth = HTTPDigestAuth('user', 'pass')
        
        # Check that initial state is not shared at instance level
        assert not hasattr(auth, 'last_nonce')
        assert not hasattr(auth, 'nonce_count')
        assert not hasattr(auth, 'chal')
        assert not hasattr(auth, 'pos')
        assert not hasattr(auth, 'num_401_calls')
        
        # Verify thread-local storage is used
        assert hasattr(auth, '_thread_local')
        
        # Initialize state in main thread
        auth.init_per_thread_state()
        assert auth._thread_local.last_nonce == ''
        assert auth._thread_local.nonce_count == 0
        assert auth._thread_local.chal == {}
        assert auth._thread_local.pos is None
        assert auth._thread_local.num_401_calls is None
        
        # Verify that state is not shared across threads
        results = []
        def check_thread_state():
            auth.init_per_thread_state()
            results.append((
                auth._thread_local.last_nonce,
                auth._thread_local.nonce_count,
                auth._thread_local.chal,
                auth._thread_local.pos,
                auth._thread_local.num_401_calls
            ))
        
        thread = threading.Thread(target=check_thread_state)
        thread.start()
        thread.join()
        
        # Thread should have its own initialized state
        assert len(results) == 1
        assert results[0] == ('', 0, {}, None, None)


class TestClosedPoolError:
    """Test that ClosedPoolError is properly caught and converted to ConnectionError."""

    def test_closed_pool_connection_error(self):
        """Verify that using a closed connection pool raises ConnectionError."""
        session = requests.Session()
        adapter = HTTPAdapter(pool_connections=0, pool_maxsize=0)
        session.mount('http://', adapter)
        
        with pytest.raises(ConnectionError) as excinfo:
            session.get('http://httpbin.org/status/200')
        
        error_message = str(excinfo.value)
        assert 'Pool is closed' in error_message or 'Connection pool is closed' in error_message


class TestPackagesModule:
    """Test that the packages module properly handles unbundled dependencies."""

    def test_packages_urllib3_import(self):
        """Verify that requests.packages.urllib3 can be imported."""
        from requests.packages import urllib3
        assert urllib3 is not None

    def test_packages_chardet_import(self):
        """Verify that requests.packages.chardet can be imported."""
        from requests.packages import chardet
        assert chardet is not None


class TestUrllib3ConnectionPool:
    """Test urllib3 connection pool behavior."""

    def test_connection_pool_closed_error(self):
        """Verify that ClosedPoolError is raised when using a closed pool."""
        from requests.packages.urllib3 import HTTPConnectionPool
        from requests.packages.urllib3.exceptions import ClosedPoolError
        
        pool = HTTPConnectionPool(host='httpbin.org', port=80, maxsize=0)
        pool.close()
        
        with pytest.raises(ClosedPoolError):
            pool.request('GET', '/status/200')


class TestDigestAuthStateManagement:
    """Test that HTTPDigestAuth properly manages state."""

    def test_digest_auth_init_per_thread_state(self):
        """Verify init_per_thread_state only initializes once per thread."""
        auth = HTTPDigestAuth('user', 'pass')
        
        # First initialization
        auth.init_per_thread_state()
        assert auth._thread_local.init is True
        assert auth._thread_local.last_nonce == ''
        
        # Second initialization should not reset state
        auth._thread_local.last_nonce = 'test_nonce'
        auth.init_per_thread_state()
        assert auth._thread_local.last_nonce == 'test_nonce'  # Should not be reset

    def test_digest_auth_thread_isolation(self):
        """Verify that modifying state in one thread doesn't affect another."""
        auth = HTTPDigestAuth('user', 'pass')
        
        # Initialize in main thread
        auth.init_per_thread_state()
        auth._thread_local.nonce_count = 5
        
        # Check in another thread
        thread_values = []
        def check_values():
            auth.init_per_thread_state()
            thread_values.append(auth._thread_local.nonce_count)
        
        thread = threading.Thread(target=check_values)
        thread.start()
        thread.join()
        
        # Main thread should still have its value
        assert auth._thread_local.nonce_count == 5
        # Other thread should have default value
        assert thread_values[0] == 0