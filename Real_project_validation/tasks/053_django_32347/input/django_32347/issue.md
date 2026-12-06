# Django Ticket 32347

Issue: ModelChoiceField should include the invalid submitted value in the ValidationError for invalid_choice.

Expected behavior:
When ModelChoiceField validation fails because the selected value is invalid, the raised ValidationError should expose the invalid value through its error parameters.

Target component:
django.forms.models.ModelChoiceField.

Oracle:
A generated regression test should fail on the buggy version and pass after the official Django fix.
