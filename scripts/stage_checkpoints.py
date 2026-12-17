#!/usr/bin/env python3
"""Stage and policy-audit OpenWAM-alpha / Fast-WAM checkpoints for public release."""
import sys
from patchyourpolicy.train.checkpoints import main

if __name__ == "__main__":
    sys.exit(main())
