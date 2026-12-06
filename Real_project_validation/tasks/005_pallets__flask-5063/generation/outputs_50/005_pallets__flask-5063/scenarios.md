1. Scenario: Test that the Flask application factory creates an app with the Celery extension registered.
   Condition: Call create_app() from task_app/__init__.py.
   Expected behavior: The returned Flask app object should have an "celery" key in its extensions dictionary, and the value should be a Celery application instance.
   Why it exposes the issue: The buggy version relies on app.extensions["celery"] being set by celery_init_app, but if the extension registration fails or is not called, accessing it will raise a KeyError. This scenario verifies the extension is properly initialized.

2. Scenario: Test that the Celery app's configuration matches the CELERY dict from Flask app config.
   Condition: After create_app() is called, inspect the Celery app's configuration.
   Expected behavior: The Celery app should have broker_url set to "redis://localhost", result_backend set to "redis://localhost", and task_ignore_result set to True.
   Why it exposes the issue: The buggy version uses app.config["CELERY"] to configure the Celery app; if the config is not properly passed or the dict is malformed, the Celery app will have incorrect settings, leading to runtime failures.

3. Scenario: Test that the FlaskTask class correctly wraps task execution within an application context.
   Condition: Define a simple Celery task using the FlaskTask class and call it directly (not via worker).
   Expected behavior: The task should execute without raising an error about working outside of application context, and should be able to access app.config or other Flask extensions.
   Why it exposes the issue: The buggy version's FlaskTask.__call__ method uses app.app_context() to push context; if this is broken or the app reference is stale, tasks will fail with "working outside of application context" errors.

4. Scenario: Test that the shared_task decorator works with the Celery app created by celery_init_app.
   Condition: Import the add task from task_app/tasks.py and check its app binding.
   Expected behavior: The add task should be bound to the Celery app created in celery_init_app, not a default or different Celery instance.
   Why it exposes the issue: The buggy version calls celery_app.set_default() to make the app the default; if this is not done correctly, shared_task might bind to a different Celery instance, causing tasks to not be registered or executed properly.

5. Scenario: Test that the /add endpoint returns a result_id that can be used to retrieve the task result.
   Condition: Send a POST request to /add with parameters a=3 and b=4.
   Expected behavior: The response should be a JSON object with a "result_id" key containing a string (the task ID). The task ID should be a valid UUID.
   Why it exposes the issue: The buggy version's views.py uses tasks.add.delay(a, b) which depends on the Celery app being correctly configured; if the app is not set up, delay() will fail or return an invalid ID.

6. Scenario: Test that the /result/<id> endpoint returns the correct result for a completed task.
   Condition: First trigger the add task via /add, then query /result/<id> with the returned ID after a short wait.
   Expected behavior: The response should include "ready": true, "successful": true, and "value": 7 (the sum of 3 and 4).
   Why it exposes the issue: The buggy version's result endpoint relies on AsyncResult to fetch task status; if the Celery backend is not configured or the task is not properly tracked, the result will be incorrect or raise an error.

7. Scenario: Test that the /block endpoint returns a result_id immediately without waiting for the task to complete.
   Condition: Send a POST request to /block.
   Expected behavior: The response should be a JSON object with a "result_id" key, and the response should be returned quickly (within a second), not after the 5-second sleep.
   Why it exposes the issue: The buggy version's block task sleeps for 5 seconds; if the endpoint waits for the task to finish (e.g., due to synchronous execution), it would hang, exposing a misconfiguration in Celery's task execution mode.

8. Scenario: Test that the /process endpoint returns a result_id and the task can report progress.
   Condition: Send a POST request to /process with total=3, then query /result/<id> after a short delay.
   Expected behavior: The result endpoint should eventually return "ready": true and "value": {"current": 3, "total": 3}. During execution, the task should have updated its state to "PROGRESS".
   Why it exposes the issue: The buggy version's process task uses self.update_state to report progress; if the Celery app is not configured to support result backends or state updates, this will fail silently or raise an error, breaking the progress reporting feature.