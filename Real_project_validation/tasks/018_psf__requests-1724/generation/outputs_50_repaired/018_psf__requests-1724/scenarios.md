1. Scenario: Unicode method name with binary file data in POST request
   Condition: Call requests.request with method=u'POST', url=u'http://httpbin.org/post', and files containing a binary file opened in 'rb' mode.
   Expected behavior: The request should succeed without raising UnicodeDecodeError, and the response status code should be 200.
   Why it exposes the issue: The buggy code at sessions.py line 313 does `method.upper()` on a unicode string, which propagates unicode into the HTTP method header. When combined with binary file data, this causes a UnicodeDecodeError in httplib when constructing the request body. The fix converts the method to a native string before calling .upper().

2. Scenario: Unicode method name with BytesIO file-like object containing non-ASCII bytes
   Condition: Call requests.request with method=u'POST', url=u'http://httpbin.org/post', and files containing a BytesIO object with binary data including non-ASCII bytes (e.g., b'\xcf\x80').
   Expected behavior: The request should succeed without raising UnicodeDecodeError, and the response status code should be 200.
   Why it exposes the issue: The bug is triggered when the method is unicode and the request body contains non-ASCII binary data. The unicode method infects the header, causing httplib to attempt decoding the binary body as ASCII, which fails.

3. Scenario: Unicode method name with form-encoded data (no files)
   Condition: Call requests.request with method=u'POST', url=u'http://httpbin.org/post', and data={'key': 'value'}.
   Expected behavior: The request should succeed without raising UnicodeDecodeError, and the response status code should be 200.
   Why it exposes the issue: Even without files, a unicode method name can cause issues in certain code paths. This scenario tests that the fix handles unicode methods in all cases, not just with file uploads.

4. Scenario: Unicode method name via Session.request with binary file
   Condition: Create a requests.Session, then call session.request with method=u'POST', url=u'http://httpbin.org/post', and files containing a binary file.
   Expected behavior: The request should succeed without raising UnicodeDecodeError, and the response status code should be 200.
   Why it exposes the issue: The bug is in sessions.py, which is used by both the top-level request() function and Session.request(). This scenario ensures the fix works through the Session API as well.

5. Scenario: Unicode method name with GET request (no body)
   Condition: Call requests.request with method=u'GET', url=u'http://httpbin.org/get'.
   Expected behavior: The request should succeed without raising UnicodeDecodeError, and the response status code should be 200.
   Why it exposes the issue: While the original bug report focuses on POST with files, the root cause (unicode method not being converted to native string) affects all HTTP methods. This scenario verifies the fix works for methods without a request body.

6. Scenario: Unicode method name with lowercase method string
   Condition: Call requests.request with method=u'post', url=u'http://httpbin.org/post', and data={'key': 'value'}.
   Expected behavior: The request should succeed without raising UnicodeDecodeError, and the response status code should be 200.
   Why it exposes the issue: The buggy code does `method.upper()` on a unicode string. If the method is already lowercase unicode, the .upper() still produces a unicode result, which can cause the same issue. This scenario tests that the fix handles both uppercase and lowercase unicode method strings.