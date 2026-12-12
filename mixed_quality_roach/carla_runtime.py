from __future__ import annotations

import os
import shlex
import signal
import socket
import subprocess
import time
from pathlib import Path


class CarlaProcessManager:
    """Own CARLA process groups and relaunch a failed synchronized worker wave."""

    def __init__(
        self,
        *,
        carla_sh_path: str,
        log_dir: Path,
        fps: int = 10,
        quality: str = "Epic",
        nullrhi: bool = True,
        cuda_device: int = 0,
        extra_args: str = "",
    ):
        self.carla_sh_path = str(carla_sh_path)
        self.log_dir = Path(log_dir)
        self.fps = int(fps)
        self.quality = str(quality)
        self.nullrhi = bool(nullrhi)
        self.cuda_device = int(cuda_device)
        self.extra_args = str(extra_args)
        self.procs: dict[int, subprocess.Popen] = {}
        self.logs = {}

    def command(self, port: int) -> list[str]:
        command = [
            "bash",
            self.carla_sh_path,
            f"-fps={self.fps}",
            f"-carla-rpc-port={int(port)}",
            "-RenderOffScreen",
            f"-quality-level={self.quality}",
            "-nosound",
        ]
        if self.nullrhi:
            command.insert(5, "-nullrhi")
        if self.extra_args:
            command.extend(shlex.split(self.extra_args))
        return command

    def start(self, port: int) -> None:
        if not self.carla_sh_path:
            raise ValueError("carla_sh_path is required")
        current = self.procs.get(int(port))
        if current is not None and current.poll() is None:
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_file = open(self.log_dir / f"carla_port_{int(port)}.log", "ab", buffering=0)
        env = os.environ.copy()
        env.setdefault("SDL_HINT_CUDA_DEVICE", str(self.cuda_device))
        command = self.command(port)
        print(f"[mixed_roach] Launching CARLA port {port}: {' '.join(command)}", flush=True)
        process = subprocess.Popen(
            command,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            env=env,
            preexec_fn=os.setsid,
        )
        self.procs[int(port)] = process
        self.logs[int(port)] = log_file

    def stop(self, port: int) -> None:
        port = int(port)
        process = self.procs.pop(port, None)
        pgid = process.pid if process is not None else None
        if process is not None:
            try:
                pgid = os.getpgid(process.pid)
            except Exception:
                pass
            if process.poll() is None:
                try:
                    os.killpg(int(pgid), signal.SIGTERM)
                    process.wait(timeout=10)
                except Exception:
                    pass
            try:
                os.killpg(int(pgid), signal.SIGKILL)
            except Exception:
                pass
            try:
                process.wait(timeout=2)
            except Exception:
                pass
        log_file = self.logs.pop(port, None)
        if log_file is not None:
            try:
                log_file.close()
            except Exception:
                pass

    def stop_all(self) -> None:
        for port in list(self.procs):
            self.stop(port)

    @staticmethod
    def kill_stale_servers() -> None:
        print("[mixed_roach] Cleaning stale CARLA servers before launch", flush=True)
        commands = (
            "killall -9 -r CarlaUE4-Linux",
            "pkill -9 CarlaUE4",
            "pkill -9 -f '/[C]arlaUE4-Linux-Shipping'",
            "pkill -9 -f '[C]arlaUE4.sh.*-carla-rpc-port'",
        )
        for command in commands:
            subprocess.run(
                command,
                shell=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        time.sleep(2.0)

    @staticmethod
    def wait_ports_free(ports: list[int], timeout: float = 60.0) -> None:
        pending = set(map(int, ports))
        deadline = time.monotonic() + float(timeout)
        while pending and time.monotonic() < deadline:
            for port in list(pending):
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.25):
                        pass
                except OSError:
                    pending.remove(port)
            if pending:
                time.sleep(0.5)
        if pending:
            raise RuntimeError(f"CARLA ports still occupied after {timeout}s: {sorted(pending)}")

    def wait_ready(self, ports: list[int], timeout: float = 180.0) -> None:
        try:
            import carla
        except ImportError as exc:
            raise ImportError("CARLA Python API is required") from exc
        pending = set(map(int, ports))
        deadline = time.monotonic() + float(timeout)
        errors = {}
        while pending and time.monotonic() < deadline:
            for port in list(pending):
                process = self.procs.get(port)
                if process is None or process.poll() is not None:
                    raise RuntimeError(
                        f"CARLA port {port} exited before ready; inspect "
                        f"{self.log_dir / f'carla_port_{port}.log'}"
                    )
                try:
                    client = carla.Client("localhost", port)
                    client.set_timeout(2.0)
                    client.get_server_version()
                    pending.remove(port)
                except RuntimeError as exc:
                    errors[port] = str(exc)
            if pending:
                time.sleep(1.0)
        if pending:
            details = "; ".join(f"{p}: {errors.get(p, 'not responding')}" for p in sorted(pending))
            raise RuntimeError(f"CARLA not ready after {timeout}s: {details}")
        print(f"[mixed_roach] CARLA RPC ready on ports={list(map(int, ports))}", flush=True)


def force_close_subproc_vec_env(vec_env) -> None:
    """Close a broken SubprocVecEnv without waiting for dead worker pipes."""
    if vec_env is None:
        return
    for remote in getattr(vec_env, "remotes", ()):
        try:
            remote.close()
        except Exception:
            pass
    processes = list(getattr(vec_env, "processes", ()))
    for process in processes:
        try:
            if process.is_alive():
                process.terminate()
        except Exception:
            pass
    for process in processes:
        try:
            process.join(timeout=5.0)
        except Exception:
            pass
    for process in processes:
        try:
            if process.is_alive():
                process.kill()
                process.join(timeout=2.0)
        except Exception:
            pass
    try:
        vec_env.closed = True
        vec_env.waiting = False
    except Exception:
        pass
