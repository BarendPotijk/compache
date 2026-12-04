"""The tests run strict: an error inside compache fails a test instead of letting a request pass."""

import os

os.environ.setdefault("COMPACHE_STRICT", "1")
