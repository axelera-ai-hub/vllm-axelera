"""Split collection between the two suites under tests/.

The flat ``test_*.py`` files here are the on-device suite (real axelera-runtime
wheel, real compiled artifacts); ``fake_device/`` runs the same plugin code
against a fake ``axelera.runtime``. They must never be collected into one run:
the fake suite's conftest puts the fake ahead of site-packages for the whole
process, which would shadow the real runtime mid-session. Since axelera-runtime
is now a declared dependency, "importable" is always true, so the discriminator
is whether a Europa device is actually present.
"""

from glob import glob
from importlib.util import find_spec
from pathlib import Path

try:
    _real_runtime = find_spec("axelera.runtime") is not None
except ModuleNotFoundError:
    _real_runtime = False

_device = bool(glob("/dev/europa-*") or glob("/dev/metis-*"))

if _real_runtime and _device:
    collect_ignore = ["fake_device"]
else:
    collect_ignore = sorted(p.name for p in Path(__file__).parent.glob("test_*.py"))
