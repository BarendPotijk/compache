"""The tests run strict.

An error in reading a request, placing its conversation or applying the policy fails a test
instead of letting the request pass unchanged.
"""

import os

os.environ.setdefault("COMPACHE_STRICT", "1")
