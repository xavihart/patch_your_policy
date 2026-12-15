"""Test-time controller: the base policy acts; failure-mode triggers hand control to the trained patch policy (after a re-init),
which acts until the mode's done test holds (or its budget elapses) and then hands control back."""
