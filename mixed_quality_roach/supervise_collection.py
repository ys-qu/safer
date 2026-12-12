from __future__ import annotations

import argparse
import os
import signal
import socket
import subprocess
import time
from pathlib import Path


_stop_requested = False
_child: subprocess.Popen | None = None


def _carla_process_groups(ports: set[int], proc_root: Path = Path("/proc")) -> set[int]:
    markers = {f"-carla-rpc-port={port}".encode() for port in ports}
    groups: set[int] = set()
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            argv = set((entry / "cmdline").read_bytes().split(b"\0"))
            if argv.isdisjoint(markers):
                continue
            groups.add(os.getpgid(int(entry.name)))
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    groups.discard(os.getpgrp())
    return groups


def _signal_groups(groups: set[int], sig: signal.Signals) -> None:
    for group in sorted(groups):
        try:
            os.killpg(group, sig)
        except ProcessLookupError:
            pass


def _ports_in_use(ports: set[int]) -> set[int]:
    occupied = set()
    for port in ports:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                occupied.add(port)
        except OSError:
            pass
    return occupied


def _cleanup_carla(ports: set[int], timeout: float) -> None:
    groups = _carla_process_groups(ports)
    if groups:
        print(
            f"[collector_supervisor] stopping CARLA groups={sorted(groups)} "
            f"for ports={sorted(ports)}",
            flush=True,
        )
        _signal_groups(groups, signal.SIGTERM)
        deadline = time.monotonic() + timeout
        while _carla_process_groups(ports) and time.monotonic() < deadline:
            time.sleep(0.25)
        _signal_groups(_carla_process_groups(ports), signal.SIGKILL)

    deadline = time.monotonic() + timeout
    occupied = _ports_in_use(ports)
    while occupied and time.monotonic() < deadline:
        time.sleep(0.5)
        occupied = _ports_in_use(ports)
    if occupied:
        raise RuntimeError(
            "owned CARLA ports remain occupied after scoped cleanup: "
            f"{sorted(occupied)}"
        )


def _mounted(path: str) -> bool:
    return not path or (Path(path).is_dir() and os.path.ismount(path))


def _sleep(seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while not _stop_requested and time.monotonic() < deadline:
        time.sleep(min(0.5, max(0.0, deadline - time.monotonic())))


def _handle_signal(signum: int, _frame) -> None:
    global _stop_requested
    _stop_requested = True
    print(f"[collector_supervisor] received signal {signum}; stopping", flush=True)
    if _child is not None and _child.poll() is None:
        try:
            os.killpg(_child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


def supervise(args: argparse.Namespace) -> int:
    global _child
    ports = set(args.ports)
    attempt = 0
    _sleep(args.initial_delay)
    while not _stop_requested:
        while not _stop_requested and not _mounted(args.required_mount):
            print(
                f"[collector_supervisor:{args.name}] waiting for mounted storage "
                f"{args.required_mount}",
                flush=True,
            )
            _sleep(args.mount_retry_delay)
        if _stop_requested:
            break

        try:
            _cleanup_carla(ports, args.cleanup_timeout)
        except RuntimeError as exc:
            print(f"[collector_supervisor:{args.name}] {exc}", flush=True)
            _sleep(args.restart_delay)
            continue

        attempt += 1
        print(
            f"[collector_supervisor:{args.name}] launch attempt={attempt}: "
            + " ".join(args.command),
            flush=True,
        )
        _child = subprocess.Popen(args.command, start_new_session=True)
        mount_lost = False
        while _child.poll() is None and not _stop_requested:
            if not _mounted(args.required_mount):
                mount_lost = True
                print(
                    f"[collector_supervisor:{args.name}] storage unmounted; "
                    "terminating collector before retry",
                    flush=True,
                )
                os.killpg(_child.pid, signal.SIGTERM)
                break
            time.sleep(1.0)
        try:
            return_code = _child.wait(timeout=args.cleanup_timeout)
        except subprocess.TimeoutExpired:
            os.killpg(_child.pid, signal.SIGKILL)
            return_code = _child.wait()
        _child = None

        try:
            _cleanup_carla(ports, args.cleanup_timeout)
        except RuntimeError as exc:
            print(f"[collector_supervisor:{args.name}] {exc}", flush=True)
        if _stop_requested:
            break
        if return_code == 0 and not mount_lost:
            print(f"[collector_supervisor:{args.name}] collection complete", flush=True)
            return 0
        print(
            f"[collector_supervisor:{args.name}] collector exited rc={return_code}; "
            f"resume attempt={attempt + 1} in {args.restart_delay:.0f}s",
            flush=True,
        )
        _sleep(args.restart_delay)

    try:
        _cleanup_carla(ports, args.cleanup_timeout)
    except RuntimeError as exc:
        print(f"[collector_supervisor:{args.name}] warning: {exc}", flush=True)
    return 130


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Restart a mixed-quality collector without touching other CARLA ports."
    )
    parser.add_argument("--name", required=True)
    parser.add_argument("--ports", type=int, nargs="+", required=True)
    parser.add_argument("--required_mount", default="")
    parser.add_argument("--initial_delay", type=float, default=0.0)
    parser.add_argument("--restart_delay", type=float, default=30.0)
    parser.add_argument("--mount_retry_delay", type=float, default=30.0)
    parser.add_argument("--cleanup_timeout", type=float, default=15.0)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command and args.command[0] == "--":
        args.command = args.command[1:]
    if not args.command:
        parser.error("collector command is required after --")
    if len(args.ports) != len(set(args.ports)):
        parser.error("--ports contains duplicates")
    return args


def main() -> None:
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)
    raise SystemExit(supervise(parse_args()))


if __name__ == "__main__":
    main()
