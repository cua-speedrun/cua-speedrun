"""Install the Modal client that agent.py uses to reach the Mac running Skydive."""

import subprocess
import sys

MODAL_VERSION = "1.5.5"

subprocess.check_call([
    sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
    f"modal=={MODAL_VERSION}",
])
print("skydive: ready", flush=True)
