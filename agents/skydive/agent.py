"""Skydive on a Mac completes the task over VNC.

The task desktop runs on Modal as usual. A run that sets ENV_VNC=1 also gets
the desktop served over VNC, and each observation then carries the address as
meta["vnc_url"]. This agent reads that address and puts it with the task on a
Modal Queue. mac_driver.py, running on the Mac, takes the request, opens the
address in Screen Sharing, gives the task to Skydive, and replies when the
Screen Sharing window closes. The agent prints that reply and ends the episode.

Run variables:
  ENV_VNC=1                           serve the task desktop over VNC
  SKYDIVE_MODAL_TOKEN_ID              Modal token for the workspace that
  SKYDIVE_MODAL_TOKEN_SECRET            holds the queue
  SKYDIVE_QUEUE_ENVIRONMENT           Modal environment of the queue
  SKYDIVE_QUEUE                       queue name, default skydive-tasks
  SKYDIVE_TIMEOUT_SEC                 seconds the Mac may take, default 3600

Contract: python agent.py <env_url> <task_description>
"""

import json
import os
import sys
import time
import uuid

# The Modal client reads its token from these variables when it is imported.
os.environ["MODAL_TOKEN_ID"] = os.environ["SKYDIVE_MODAL_TOKEN_ID"]
os.environ["MODAL_TOKEN_SECRET"] = os.environ["SKYDIVE_MODAL_TOKEN_SECRET"]

import modal  # noqa: E402

from cua_speedrun.client import Computer  # noqa: E402

QUEUE = os.environ.get("SKYDIVE_QUEUE", "skydive-tasks")
QUEUE_ENVIRONMENT = os.environ.get("SKYDIVE_QUEUE_ENVIRONMENT") or None
TIMEOUT_SEC = float(os.environ.get("SKYDIVE_TIMEOUT_SEC", "3600"))
REQUESTS = "requests"


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: agent.py <env_url> <task_description>")
    env_url, task = sys.argv[1], sys.argv[2]
    computer = Computer(env_url)
    vnc_url = computer.observe()["meta"].get("vnc_url")
    if not vnc_url:
        raise SystemExit("the task desktop has no VNC address; run with ENV_VNC=1")

    queue = modal.Queue.from_name(
        QUEUE, environment_name=QUEUE_ENVIRONMENT, create_if_missing=True
    )
    request_id = uuid.uuid4().hex
    queue.put(
        {
            "id": request_id,
            "vnc_url": vnc_url,
            "task": task,
            "timeout_sec": TIMEOUT_SEC,
            "queued_at": time.time(),
        },
        partition=REQUESTS,
    )
    print(json.dumps({"event": "queued", "id": request_id}), flush=True)

    reply = queue.get(partition=request_id, timeout=TIMEOUT_SEC + 120)
    if reply is None:
        raise RuntimeError(f"no reply from the Mac within {TIMEOUT_SEC + 120:.0f}s")
    print(json.dumps({"event": "reply", **reply}), flush=True)
    computer.done()


if __name__ == "__main__":
    main()
