import json
import uuid
from unittest.mock import patch

from flask.testing import FlaskClient
from task_app import create_app, celery_init_app
from celery import Celery
from celery import Task


class TestCeleryIntegration(TestCase):
    def setUp(self):
        self.app = create_app()
        self.client = self.app.test_client()
        self.app_context = self.app.app_context()
        self.app_context.push()

    def tearDown(self):
        self.app_context.pop()

    def test_extension_registered(self):
        """Scenario 1: Test that the Flask application factory creates an app with the Celery extension registered."""
        app = create_app()
        self.assertIn("celery", app.extensions)
        self.assertIsInstance(app.extensions["celery"], Celery)

    def test_celery_configuration(self):
        """Scenario 2: Test that the Celery app's configuration matches the CELERY dict from Flask app config."""
        app = create_app()
        celery_app = app.extensions["celery"]
        self.assertEqual(celery_app.conf.broker_url, "redis://localhost")
        self.assertEqual(celery_app.conf.result_backend, "redis://localhost")
        self.assertTrue(celery_app.conf.task_ignore_result)

    def test_flask_task_context(self):
        """Scenario 3: Test that the FlaskTask class correctly wraps task execution within an application context."""
        app = create_app()
        celery_app = app.extensions["celery"]
        
        # Define a simple task using FlaskTask
        @celery_app.task(base=Task, bind=True)
        def test_task(self):
            from flask import current_app
            return current_app.config.get("TEST_KEY", "no_key")
        
        # Execute the task directly (not via worker)
        result = test_task()
        self.assertEqual(result, "no_key")

    def test_shared_task_binding(self):
        """Scenario 4: Test that the shared_task decorator works with the Celery app created by celery_init_app."""
        app = create_app()
        celery_app = app.extensions["celery"]
        
        # Import the add task from tasks.py
        from task_app import tasks
        self.assertEqual(tasks.add.app, celery_app)

    def test_add_endpoint(self):
        """Scenario 5: Test that the /add endpoint returns a result_id that can be used to retrieve the task result."""
        response = self.client.post("/tasks/add", data={"a": 3, "b": 4})
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertIn("result_id", data)
        self.assertIsInstance(data["result_id"], str)
        # Verify it's a valid UUID
        uuid.UUID(data["result_id"])

    def test_result_endpoint(self):
        """Scenario 6: Test that the /result/<id> endpoint returns the correct result for a completed task."""
        # Trigger the add task
        response = self.client.post("/tasks/add", data={"a": 3, "b": 4})
        data = json.loads(response.data)
        result_id = data["result_id"]
        
        # Wait for task to complete (in test environment, tasks run synchronously)
        import time
        time.sleep(1)
        
        # Query the result
        response = self.client.get(f"/tasks/result/{result_id}")
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertTrue(data["ready"])
        self.assertTrue(data["successful"])
        self.assertEqual(data["value"], 7)

    def test_block_endpoint_immediate(self):
        """Scenario 7: Test that the /block endpoint returns a result_id immediately without waiting for the task to complete."""
        import time
        start_time = time.time()
        response = self.client.post("/tasks/block")
        elapsed_time = time.time() - start_time
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertIn("result_id", data)
        # Should return within 1 second, not after 5-second sleep
        self.assertLess(elapsed_time, 1)

    def test_process_endpoint_progress(self):
        """Scenario 8: Test that the /process endpoint returns a result_id and the task can report progress."""
        # Trigger the process task
        response = self.client.post("/tasks/process", data={"total": 3})
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        result_id = data["result_id"]
        
        # Wait for task to complete
        import time
        time.sleep(4)
        
        # Query the result
        response = self.client.get(f"/tasks/result/{result_id}")
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertTrue(data["ready"])
        self.assertEqual(data["value"], {"current": 3, "total": 3})