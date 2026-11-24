"""Send a request body (JSON file) to the forward server and print the reply; --wait N polls until it is ready."""

import argparse
import json
import os
import socket
import sys
import time

from .ipc import recv_msg, send_msg


def call(path: str, body: dict) -> dict:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.connect(path)
        send_msg(s, body)
        return recv_msg(s)


ap = argparse.ArgumentParser()
ap.add_argument("--socket", default="/srv/lab/fwd.sock")
ap.add_argument("--body-file")
ap.add_argument("--wait", type=float, help="seconds to wait for the server to answer a ping")
ap.add_argument("--pid-file", default="/srv/lab/fwd.pid", help="with --wait: give up early if this process died")
args = ap.parse_args()

if args.wait is not None:
    deadline = time.time() + args.wait
    while True:
        try:
            print(json.dumps(call(args.socket, {"kind": "ping"})))
            sys.exit(0)
        except OSError as ex:
            pid = int(open(args.pid_file).read()) if os.path.exists(args.pid_file) else None
            dead = pid is not None and not os.path.exists(f"/proc/{pid}")
            if dead or time.time() > deadline:
                print(json.dumps({"ok": False, "error": f"forward server not ready: {ex}"}))
                sys.exit(1)
            time.sleep(3)
try:
    print(json.dumps(call(args.socket, json.load(open(args.body_file)))))
except OSError as ex:
    print(json.dumps({"ok": False, "unreachable": True, "error": f"forward server unreachable: {ex}"}))
    sys.exit(2)
