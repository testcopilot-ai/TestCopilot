

---

STRICT RERUN REQUIREMENTS:

1. Generate only standalone Python regression tests.
2. Do not import imaginary modules such as task_app, app, main, solution, or tools.* unless they visibly exist in the repository.
3. Do not invent application factories, endpoints, Celery apps, or helper modules.
4. Do not write files into source directories, call git, call subprocess, or modify production code.
5. Test only public observable behavior: return values, exceptions, warnings, rendered output, status code, parsed result, object state, or public API behavior.
6. Do not assert private implementation details unless the issue explicitly requires it.
7. The test must be specific enough to fail on the buggy checkout and pass on the fixed checkout.
8. Prefer minimal focused tests over broad scenario collections.
9. Keep imports minimal and valid for the checked-out repository.
10. If unsure, use only public APIs shown in the repository source or issue.


---

TEST REPAIR INSTRUCTIONS:

The previous generated test was invalid. Repair it.

Validation rule:
A repaired test is accepted only if the SAME test:
1. FAILS on the buggy checkout.
2. PASSES on the fixed checkout after applying the official patch.

Important rules:
1. Generate only a standalone Python regression test file.
2. Do not import imaginary modules such as task_app, app, main, solution, or tools.* unless they visibly exist in the repository.
3. Do not invent Flask apps, Celery apps, endpoints, files, helper modules, or fixtures.
4. Do not call subprocess, git, shell commands, network, apply_patch, or modify production code.
5. Do not test private implementation details unless the issue explicitly requires it.
6. Use public observable behavior only: returned value, raised exception, warning, parsed output, HTTP status code, public object state, rendered output, or public API behavior.
7. Do not create a weak test that passes on both buggy and fixed versions.
8. Prefer one focused regression test over many broad tests.
9. If the previous test failed on the fixed version, correct the assertion or imports.
10. The output must be only valid Python test code.

BEGIN_PREVIOUS_GENERATED_TEST
from django.template import Template, RequestContext
from django.template.context import RenderContext
from django.http import HttpRequest
from django.test import RequestFactory, SimpleTestCase, override_settings


def context_process_returning_none(request):
    return None


class RequestContextTests(SimpleTestCase):
    request_factory = RequestFactory()

    @override_settings(
        TEMPLATES=[
            {
                "BACKEND": "django.template.backends.django.DjangoTemplates",
                "OPTIONS": {
                    "context_processors": [
                        "django.template.context_processors.request",
                        "template_tests.test_context.context_process_returning_none",
                    ],
                },
            }
        ],
    )
    def test_template_context_processor_returning_none(self):
        request_context = RequestContext(HttpRequest())
        msg = (
            "Context processor context_process_returning_none didn't return a "
            "dictionary."
        )
        with self.assertRaisesMessage(TypeError, msg):
            with request_context.bind_template(Template("")):
                pass
END_PREVIOUS_GENERATED_TEST

BEGIN_FIXED_VERSION_FAILURE_OUTPUT
Testing against Django installed in '[LOCAL_PATH_OMITTED]' with up to 32 processes
Importing application testcopilot_generated
Found 1 test(s).
Skipping setup of unused database(s): default, other.
System check identified no issues (0 silenced).

test_template_context_processor_returning_none (testcopilot_generated.test_generated.RequestContextTests) ... ERROR

======================================================================
ERROR: test_template_context_processor_returning_none (testcopilot_generated.test_generated.RequestContextTests)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "[LOCAL_PATH_OMITTED]", line 30, in import_string
    return cached_import(module_path, class_name)
  File "[LOCAL_PATH_OMITTED]", line 16, in cached_import
    return getattr(module, class_name)
AttributeError: module 'template_tests.test_context' has no attribute 'context_process_returning_none'

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "[LOCAL_PATH_OMITTED]", line 443, in inner
    return func(*args, **kwargs)
  File "[LOCAL_PATH_OMITTED]", line 34, in test_template_context_processor_returning_none
    with request_context.bind_template(Template("")):
  File "[LOCAL_PATH_OMITTED]", line 135, in __enter__
    return next(self.gen)
  File "[LOCAL_PATH_OMITTED]", line 251, in bind_template
    processors = template.engine.template_context_processors + self._processors
  File "[LOCAL_PATH_OMITTED]", line 47, in __get__
    res = instance.__dict__[self.name] = self.func(instance)
  File "[LOCAL_PATH_OMITTED]", line 116, in template_context_processors
    return tuple(import_string(path) for path in context_processors)
  File "[LOCAL_PATH_OMITTED]", line 116, in <genexpr>
    return tuple(import_string(path) for path in context_processors)
  File "[LOCAL_PATH_OMITTED]", line 32, in import_string
    raise ImportError(
ImportError: Module "template_tests.test_context" does not define a "context_process_returning_none" attribute/class

----------------------------------------------------------------------
Ran 1 test in 0.010s

FAILED (errors=1)

END_FIXED_VERSION_FAILURE_OUTPUT

BEGIN_BUGGY_VERSION_OUTPUT
Testing against Django installed in '[LOCAL_PATH_OMITTED]' with up to 32 processes
Importing application testcopilot_generated
Found 1 test(s).
Skipping setup of unused database(s): default, other.
System check identified no issues (0 silenced).

test_template_context_processor_returning_none (testcopilot_generated.test_generated.RequestContextTests) ... ERROR

======================================================================
ERROR: test_template_context_processor_returning_none (testcopilot_generated.test_generated.RequestContextTests)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "[LOCAL_PATH_OMITTED]", line 30, in import_string
    return cached_import(module_path, class_name)
  File "[LOCAL_PATH_OMITTED]", line 16, in cached_import
    return getattr(module, class_name)
AttributeError: module 'template_tests.test_context' has no attribute 'context_process_returning_none'

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "[LOCAL_PATH_OMITTED]", line 443, in inner
    return func(*args, **kwargs)
  File "[LOCAL_PATH_OMITTED]", line 34, in test_template_context_processor_returning_none
    with request_context.bind_template(Template("")):
  File "[LOCAL_PATH_OMITTED]", line 135, in __enter__
    return next(self.gen)
  File "[LOCAL_PATH_OMITTED]", line 251, in bind_template
    processors = template.engine.template_context_processors + self._processors
  File "[LOCAL_PATH_OMITTED]", line 47, in __get__
    res = instance.__dict__[self.name] = self.func(instance)
  File "[LOCAL_PATH_OMITTED]", line 116, in template_context_processors
    return tuple(import_string(path) for path in context_processors)
  File "[LOCAL_PATH_OMITTED]", line 116, in <genexpr>
    return tuple(import_string(path) for path in context_processors)
  File "[LOCAL_PATH_OMITTED]", line 32, in import_string
    raise ImportError(
ImportError: Module "template_tests.test_context" does not define a "context_process_returning_none" attribute/class

----------------------------------------------------------------------
Ran 1 test in 0.010s

FAILED (errors=1)

END_BUGGY_VERSION_OUTPUT

