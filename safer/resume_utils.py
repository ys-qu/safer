"""Shared helpers for resume-from-checkpoint across train_* scripts.

Unified resume interface
------------------------

All `train_*.py` scripts accept `--resume` with two forms:

    --resume                       # auto-load  {ckpt_dir}/latest.pt
    --resume /path/to/ckpt.pt      # explicit checkpoint path

Argparse contract (same across all scripts)::

    p.add_argument(
        "--resume",
        nargs="?",
        const=RESUME_LATEST_SENTINEL,
        default=None,
        help="Resume training. Pass without a value to auto-load "
             "{ckpt_dir}/latest.pt, or pass a path to load that checkpoint.",
    )

This is backward-compatible with both previous conventions:

* Scripts that used ``--resume PATH`` (tokenizer, dynamics) still work.
* Scripts that used ``--resume`` as a bare flag (bc, policy, ppo) still work.

Usage at load time::

    from safer.resume_utils import resolve_resume_path

    path = resolve_resume_path(args.resume, ckpt_dir)
    if path is not None:
        # ... torch.load(path) ...
    elif args.resume is not None:
        print(f"[resume] requested but checkpoint not found; starting fresh")

Atomic save helper
------------------

`atomic_torch_save(obj, path)` writes to `<path>.tmp` and then renames so a
crash mid-save cannot corrupt the previous checkpoint. Use this in place of a
bare `torch.save(obj, path)` for any latest/rolling checkpoint.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import torch

# Sentinel that `argparse` stores in `args.resume` when the user passes
# ``--resume`` with no accompanying path. Chosen to be a string that could
# never collide with a real filesystem path.
RESUME_LATEST_SENTINEL: str = "__latest__"


def resolve_resume_path(
    resume_arg: Optional[str],
    ckpt_dir: Union[str, Path],
    *,
    latest_name: str = "latest.pt",
) -> Optional[Path]:
    """Resolve a ``--resume`` argument to a concrete checkpoint path.

    Args:
        resume_arg: Value of ``args.resume`` (``None``, the sentinel, or a path).
        ckpt_dir:   Directory used to locate ``latest.pt`` when the sentinel is set.
        latest_name: Filename of the rolling checkpoint (default ``latest.pt``).

    Returns:
        ``Path`` to an existing checkpoint, or ``None`` if either no resume was
        requested or the requested file does not exist.
    """
    if resume_arg is None:
        return None
    if resume_arg in {RESUME_LATEST_SENTINEL, "latest", "latest.pt"}:
        candidate = Path(ckpt_dir) / latest_name
    else:
        candidate = Path(resume_arg)
    return candidate if candidate.is_file() else None


def describe_resume_target(
    resume_arg: Optional[str],
    ckpt_dir: Union[str, Path],
    *,
    latest_name: str = "latest.pt",
) -> Optional[Path]:
    """Return the path that ``--resume`` would target, whether it exists or not.

    Useful for error messages like "requested {X} but not found".
    """
    if resume_arg is None:
        return None
    if resume_arg in {RESUME_LATEST_SENTINEL, "latest", "latest.pt"}:
        return Path(ckpt_dir) / latest_name
    return Path(resume_arg)


def atomic_torch_save(obj, path: Union[str, Path]) -> None:
    """Write a torch checkpoint atomically.

    Writes to ``<path>.tmp`` first, then ``os.rename``s over ``<path>``. A crash
    during the save leaves the previous checkpoint intact.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


RESUME_ARG_HELP: str = (
    "Resume training. Pass without a value to auto-load {ckpt_dir}/latest.pt, "
    "or pass a path to load that specific checkpoint. Restores model weights, "
    "optimizer(s), grad scaler(s), step, and (where available) epoch/wandb run id."
)
