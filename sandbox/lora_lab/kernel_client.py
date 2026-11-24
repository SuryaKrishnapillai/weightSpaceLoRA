"""Send the code on stdin to the kernel server and print the output; exit 3 if the server is unreachable."""

import argparse
import socket
import sys

from .ipc import recv_msg, send_msg

ap = argparse.ArgumentParser()
ap.add_argument("--socket", required=True)
ap.add_argument("--timeout", type=int)
args = ap.parse_args()
try:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect(args.socket)
except OSError as ex:
    print(f"[kernel server unreachable: {ex}]")
    sys.exit(3)
with s:
    send_msg(s, {"code": sys.stdin.read(), "timeout": args.timeout})
    print(recv_msg(s), end="")
