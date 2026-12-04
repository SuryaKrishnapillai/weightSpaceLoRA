"""The agent's persistent Python kernel: a worker process keeps the namespace between code blocks; on a timeout or
crash it is replaced and the reply says the variables are lost. Runs as `agent`, CPU only."""

import argparse
import ast
import multiprocessing as mp
import os
import resource
import socket
import sys
import tempfile
import traceback
from dataclasses import dataclass

from .ipc import recv_msg, send_msg

RESTART = "[the kernel was restarted ({}); its variables are lost - load what you need again]"


@dataclass
class Worker:
    proc: mp.Process
    conn: object
    note: str = ""  # prepended to the next reply


def run_cell(code: str, ns: dict) -> None:
    tree = ast.parse(code)
    last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
    exec(compile(tree, "<cell>", "exec"), ns)
    if last is not None:
        value = eval(compile(ast.Expression(last.value), "<cell>", "eval"), ns)
        if value is not None:
            print(repr(value))


def print_user_traceback(ex: BaseException) -> None:
    tb = ex.__traceback__
    while tb is not None and tb.tb_frame.f_code.co_filename == __file__:
        tb = tb.tb_next
    traceback.print_exception(type(ex), ex, tb)


def worker_main(conn, mem_bytes: int, prelude: str) -> None:
    if mem_bytes:
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
    sys.stdout.reconfigure(line_buffering=True, write_through=True)
    sys.stderr.reconfigure(line_buffering=True, write_through=True)
    ns = {"__name__": "__main__"}
    try:
        exec(prelude, ns)
        conn.send("")
    except Exception:
        conn.send("[prelude failed]\n" + traceback.format_exc())
    while True:
        code = conn.recv()
        with tempfile.TemporaryFile() as out:  # capture at the fd level so C extensions' output is kept too
            saved = os.dup(1), os.dup(2)
            os.dup2(out.fileno(), 1)
            os.dup2(out.fileno(), 2)
            try:
                run_cell(code, ns)
            except BaseException as ex:  # noqa: BLE001 - everything goes back to the agent
                print_user_traceback(ex)
            finally:
                os.dup2(saved[0], 1)
                os.dup2(saved[1], 2)
                os.close(saved[0])
                os.close(saved[1])
            out.seek(0)
            conn.send(out.read().decode("utf-8", errors="replace"))


def start_worker(mem_bytes: int, prelude: str) -> Worker:
    parent, child = mp.get_context("spawn").Pipe()
    proc = mp.get_context("spawn").Process(target=worker_main, args=(child, mem_bytes, prelude), daemon=True)
    proc.start()
    note = parent.recv() if parent.poll(300) else "[the kernel prelude did not finish within 300 s]"
    return Worker(proc, parent, note)


def run(w: Worker, code: str, timeout: int, mem_bytes: int, prelude: str) -> tuple[Worker, str]:
    note, w.note = w.note, ""
    if not w.proc.is_alive():
        w = start_worker(mem_bytes, prelude)
        note += RESTART.format("it had stopped") + "\n"
    try:
        compile(code, "<cell>", "exec")
    except SyntaxError:
        return w, note + traceback.format_exc(limit=0)
    w.conn.send(code)
    out = None
    if w.conn.poll(timeout):
        try:
            out = w.conn.recv()
        except EOFError:
            pass
    if out is None:
        why = "it exited, probably out of memory" if not w.proc.is_alive() else f"time limit of {timeout} s"
        w.proc.kill()
        w.proc.join(10)
        return start_worker(mem_bytes, prelude), note + RESTART.format(why)
    return w, note + out


def clean(out: str, max_chars: int) -> str:
    out = out.encode("ascii", errors="replace").decode()  # MIT: ASCII only, other characters become '?'
    if len(out) > max_chars:
        out = out[:max_chars] + f"\n[output cut at {max_chars:,} characters]"
    return out if out.strip() else "(no output)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", required=True)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--mem-gb", type=float, default=48)
    ap.add_argument("--max-chars", type=int, default=10_000)
    ap.add_argument("--prelude", default="from lora_lab.prelude import *")
    args = ap.parse_args()
    mem_bytes = int(args.mem_gb * 2**30)
    worker = start_worker(mem_bytes, args.prelude)
    if os.path.exists(args.socket):
        os.remove(args.socket)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(args.socket)
    os.chmod(args.socket, 0o600)
    srv.listen()
    while True:
        conn, _ = srv.accept()
        with conn:
            req = recv_msg(conn)
            worker, out = run(worker, req["code"], min(req.get("timeout") or args.timeout, args.timeout),
                              mem_bytes, args.prelude)
            send_msg(conn, clean(out, args.max_chars))


if __name__ == "__main__":
    main()
