# Django Ticket 32332

Issue: Saving a child model after saving a parent model can lose the parent relationship when the parent uses a non-numeric primary key.

Expected behavior:
When a parent object with a non-numeric primary key is saved and assigned to a child object, saving the child should preserve the parent ForeignKey relationship.

Target component:
Django ORM ForeignKey/model save behavior.

Oracle:
A generated regression test should fail on the buggy version and pass after the official Django fix.
