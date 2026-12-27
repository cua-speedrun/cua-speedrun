"""Run Skydive on a Mac against the task desktops of a cua-speedrun run.

agent.py puts each task and the task desktop's VNC address on a Modal Queue.
For each request this driver opens the address in Screen Sharing on the Mac,
gives the task to Skydive through the Skydive bar, waits until Skydive closes
the Screen Sharing window, and replies on the queue. The reply carries the
time of each stage. agent.py prints it, so it is kept with the run.

Start the driver before the run, with the Modal token of the workspace that
holds the queue:

  pip install modal
  python mac_driver.py --environment <Modal environment of the queue> \\
      --key-command <command that presses a key on the Mac's keyboard>

It is not uploaded with a submission. It runs on the Mac that hosts Skydive,
with the Skydive bar open, or on another machine with --mac set to a command
that runs one shell command on that Mac, such as "ssh user@mac". Whatever
runs those commands on the Mac needs the Accessibility permission: the driver
writes the task into the Skydive bar through the Accessibility interface and
posts mouse clicks.

The Skydive bar takes its text that way, but it ignores posted key events, so
the Return that submits the task has to come from the Mac's keyboard itself.
--key-command names a command that presses one key there. The driver adds the
key's name, enter or escape, as the last argument. For a Mac in a virtual
machine, the host's virtual keyboard does this.

Another Mac agent needs its own PROMPT and send_task(). The rest is the same.
"""

import argparse
import json
import shlex
import subprocess
import time
from queue import Empty
from urllib.parse import urlparse

import modal

REQUESTS = "requests"
CONNECT_TIMEOUT_SEC = 90
# The task desktop's size. In full screen the Screen Sharing window shows it
# at its own scale, so the Mac's display has to be at least this large.
DESKTOP = (1920, 1080)
PROMPT = (
    "In the Screen Sharing window, complete this task: {task} "
    "Do not ask for any permissions. You are not being supervised by a human. "
    "If the task is infeasible, just say infeasible on the screen. "
    "When you are done, close the Screen Sharing window."
)
# Screen Sharing quits when its last window closes, so the process exiting is
# the window closing.
RUNNING = 'pgrep -x "Screen Sharing" >/dev/null'
CLICK_JS = """
ObjC.import("CoreGraphics");
function post(type) {
  $.CGEventPost($.kCGHIDEventTap,
                $.CGEventCreateMouseEvent(null, type, {x: %d, y: %d}, $.kCGMouseButtonLeft));
}
post($.kCGEventMouseMoved); delay(0.1);
post($.kCGEventLeftMouseDown); delay(0.07);
post($.kCGEventLeftMouseUp);
"""
# Click the Skydive bar's text field, so the keyboard goes to it, and write the
# task into it. Prints the field's centre.
BAR_TEXT_JS = """
var text = %s;
var all = Application("System Events").processes["Skydive"].windows["Skydive Launcher"].entireContents();
var field = null;
for (var i = 0; i < all.length; i++) {
  try { if (all[i].role() == "AXTextArea") field = all[i]; } catch (e) {}
}
if (!field) throw new Error("the Skydive bar has no text field");
var p = field.position(), s = field.size();
var x = Math.round(p[0] + s[0] / 2), y = Math.round(p[1] + s[1] / 2);
ObjC.import("CoreGraphics");
function post(type) {
  $.CGEventPost($.kCGHIDEventTap,
                $.CGEventCreateMouseEvent(null, type, {x: x, y: y}, $.kCGMouseButtonLeft));
}
post($.kCGEventMouseMoved); delay(0.1);
post($.kCGEventLeftMouseDown); delay(0.07);
post($.kCGEventLeftMouseUp); delay(0.4);
field.value = text;
delay(0.3);
if (field.value() != text) throw new Error("the Skydive bar did not take the text");
x + " " + y;
"""
# Bounds of Screen Sharing's normal windows, from the window server.
WINDOWS_JS = r"""
ObjC.import("CoreGraphics");
var l = ObjC.castRefToObject($.CGWindowListCopyWindowInfo($.kCGWindowListOptionOnScreenOnly, 0));
var out = [];
for (var i = 0; i < l.count; i++) {
  var w = l.objectAtIndex(i);
  if (ObjC.unwrap(w.objectForKey("kCGWindowOwnerName")) == "Screen Sharing"
      && ObjC.unwrap(w.objectForKey("kCGWindowLayer")) == 0) {
    var b = w.objectForKey("kCGWindowBounds");
    out.push(["X", "Y", "Width", "Height"].map(function (k) {
      return ObjC.unwrap(b.objectForKey(k)); }).join(" "));
  }
}
out.join("\n");
"""


class Mac:
    """The Mac that hosts Skydive: shell commands, scripts, clicks and its keyboard."""

    def __init__(self, prefix: str = "", key_command: str = "") -> None:
        self.prefix = shlex.split(prefix)
        self.key_command = shlex.split(key_command)

    def sh(self, command: str, timeout: float = 60, stdin: str | None = None):
        argv = [*self.prefix, command] if self.prefix else ["/bin/zsh", "-c", command]
        return subprocess.run(argv, input=stdin, capture_output=True, text=True, timeout=timeout)

    def js(self, script: str) -> str:
        result = self.sh("osascript -l JavaScript -", stdin=script)
        if result.returncode:
            raise RuntimeError(f"script failed on the Mac: {result.stderr.strip()}")
        return result.stdout

    def click(self, x: int, y: int) -> None:
        self.js(CLICK_JS % (x, y))

    def key(self, name: str) -> None:
        subprocess.run([*self.key_command, name], check=True, capture_output=True, timeout=30)


MAC = Mac()


def quit_screen_sharing() -> None:
    MAC.sh(f"{RUNNING} && osascript -e 'tell application \"Screen Sharing\" to quit'; "
           f"for i in $(seq 50); do {RUNNING} || exit 0; sleep 0.1; done; "
           "pkill -x 'Screen Sharing'; exit 0")


def open_vnc(vnc_url: str) -> float:
    """Open Screen Sharing on the task desktop and return when it is connected."""
    quit_screen_sharing()
    result = MAC.sh(f"open {shlex.quote(vnc_url)}")
    if result.returncode:
        raise RuntimeError(f"open failed: {result.stderr.strip()}")
    # Match the Screen Sharing process and the port, not the host name, which
    # can resolve to a different address on each lookup.
    connected = (f"lsof -nP -a -c Screen -iTCP:{urlparse(vnc_url).port} "
                 "-sTCP:ESTABLISHED >/dev/null 2>&1")
    wait = MAC.sh(
        f"for i in $(seq {CONNECT_TIMEOUT_SEC * 10}); do {connected} && exit 0; sleep 0.1; done; exit 1",
        timeout=CONNECT_TIMEOUT_SEC + 30,
    )
    if wait.returncode:
        raise RuntimeError("Screen Sharing did not connect")
    return time.time()


def screen_sharing_windows() -> list[tuple[int, ...]]:
    out = MAC.js(WINDOWS_JS)
    return [tuple(int(float(v)) for v in line.split()) for line in out.splitlines() if line.strip()]


def fills_display(bounds: tuple[int, ...]) -> bool:
    return bounds[2] >= DESKTOP[0] and bounds[3] >= DESKTOP[1]


def full_screen(attempts: int = 3) -> float:
    """Put the Screen Sharing window in full screen and return when it fills the display."""
    deadline = time.time() + 10
    while not screen_sharing_windows():
        if time.time() > deadline:
            raise RuntimeError("Screen Sharing opened no window")
        time.sleep(0.2)
    for _ in range(attempts):
        # Screen Sharing moves and resizes its window after opening it, so
        # wait until the window stays put for half a second before clicking.
        last, since, settle_deadline = None, time.time(), time.time() + 5
        while time.time() < settle_deadline:
            bounds = max(screen_sharing_windows(), key=lambda b: b[2] * b[3])
            if bounds != last:
                last, since = bounds, time.time()
            elif time.time() - since >= 0.5:
                break
            time.sleep(0.1)
        if fills_display(last):
            return time.time()
        # Control-Command-F would go to the remote desktop, so click the
        # window's green button, 69 px right and 24 px down from its corner.
        MAC.click(last[0] + 69, last[1] + 24)
        wait_until = time.time() + 4
        while time.time() < wait_until:
            if any(fills_display(bounds) for bounds in screen_sharing_windows()):
                return time.time()
            time.sleep(0.2)
    raise RuntimeError("Screen Sharing did not enter full screen")


def send_task(text: str) -> float:
    """Write the request into the Skydive bar and return the time Return went out."""
    MAC.js(BAR_TEXT_JS % json.dumps(text))
    MAC.key("enter")
    return time.time()


def wait_closed(timeout_sec: float) -> float | None:
    """Return the time the Screen Sharing window closed, or None at the timeout."""
    try:
        result = MAC.sh(f"while {RUNNING}; do sleep 0.1; done", timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        return None
    return time.time() if result.returncode == 0 else None


def handle(request: dict, full: bool) -> dict:
    """Run one task and return the reply as soon as the window closes."""
    task = " ".join(request["task"].split())
    reply = {"id": request["id"], "received_at": time.time()}
    try:
        reply["connected_at"] = open_vnc(request["vnc_url"])
        if full:
            reply["full_screen_at"] = full_screen()
        reply["sent_at"] = send_task(PROMPT.format(task=task))
        closed = wait_closed(float(request.get("timeout_sec", 3600)))
        if closed is None:
            reply["status"] = "timeout"
        else:
            reply.update(status="closed", closed_at=closed,
                         elapsed_sec=round(closed - reply["sent_at"], 3))
    except Exception as exc:  # reported to agent.py, which ends the episode
        reply.update(status="error", error=repr(exc))
    return reply


def clean_up() -> None:
    """Stop Skydive with Escape twice and close a window it left open."""
    MAC.key("escape")
    time.sleep(0.2)
    MAC.key("escape")
    quit_screen_sharing()


def main() -> None:
    global MAC
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--environment", required=True, help="Modal environment of the queue")
    parser.add_argument("--queue", default="skydive-tasks")
    parser.add_argument("--key-command", required=True,
                        help="command that presses one key on the Mac's keyboard; the driver adds "
                             "the key's name, enter or escape, as the last argument")
    parser.add_argument("--mac", default="",
                        help='command that runs one shell command on the Mac, such as "ssh user@mac"; '
                             "leave it out when this driver runs on that Mac")
    parser.add_argument("--full-screen", action="store_true",
                        help="put the Screen Sharing window in full screen before sending the task")
    parser.add_argument("--reset-command",
                        help="shell command to run here before each task, for example one that "
                             "restores the Mac to a saved state")
    args = parser.parse_args()
    MAC = Mac(args.mac, args.key_command)
    queue = modal.Queue.from_name(args.queue, environment_name=args.environment, create_if_missing=True)
    while True:
        if args.reset_command:
            subprocess.run(args.reset_command, shell=True, check=True)
        print(f"waiting for a task on {args.queue} ({args.environment})", flush=True)
        request = None
        while request is None:
            try:
                request = queue.get(partition=REQUESTS, timeout=60)
            except Empty:
                pass
        print(f"task {request['id']}: {request['task'][:80]}", flush=True)
        reply = handle(request, args.full_screen)
        # The reply goes out first, so the clean-up stays off the task's clock.
        queue.put(reply, partition=request["id"])
        clean_up()
        print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    main()
