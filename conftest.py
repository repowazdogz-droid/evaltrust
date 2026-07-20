"""Make `pytest -q` work from a bare checkout without installing the package."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
