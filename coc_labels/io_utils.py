"""Small I/O helpers: atomic writes, hashes, provenance."""
import glob
import hashlib
import json
import os
import subprocess

from .paths import REPO_ROOT


def atomic_write_json(path, obj, indent=1):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=indent)
    os.replace(tmp, path)


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def code_hashes():
    here = os.path.dirname(os.path.abspath(__file__))
    return {os.path.basename(p): sha256_file(p) for p in sorted(glob.glob(os.path.join(here, "*.py")))}


def git_info():
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception:
            return None
    return {"head": run("rev-parse", "HEAD"), "coc_labels_dirty": bool(run("status", "--porcelain", "--", "coc_labels"))}
