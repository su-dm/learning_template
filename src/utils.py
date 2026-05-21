"""Shared utilities: seeds, device, resume resolution, graceful shutdown."""

from __future__ import annotations

import os
import random
import signal
import sys
from pathlib import Path

import numpy as np
import torch
from loguru import logger


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    logger.info(f"Random seed set to {seed}.")


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def _has_resumable_checkpoint(run_dir: Path) -> bool:
    ckpt_dir = run_dir / "checkpoints"
    return any(
        (ckpt_dir / name).is_file()
        for name in ("last.pt", "best.pt", "policy_only.pt")
    )


def resolve_resume_path(
    resume: str,
    root: str | os.PathLike = "experiments",
) -> str:
    """Resolve --resume to a concrete path.

    Accepts:
      * An existing file path  (returned as-is).
      * An existing directory  (returned as-is).
      * A bare ``experiment_name`` (e.g. ``"01_cartpole_ppo"``): globs
        ``<root>/*_<experiment_name>__seed*/`` and returns the most
        recent match that has at least one checkpoint under
        ``checkpoints/``. Empty / killed-mid-run dirs are skipped so
        they cannot latch onto a sweep as the parent.
    """
    p = Path(resume)
    if p.exists():
        return str(p)

    root_path = Path(root)
    pattern = f"*_{resume}__seed*"
    all_candidates = sorted(c for c in root_path.glob(pattern) if c.is_dir())
    candidates = [c for c in all_candidates if _has_resumable_checkpoint(c)]

    if not candidates:
        if all_candidates:
            raise FileNotFoundError(
                f"Could not resolve --resume {resume!r}: matched "
                f"{len(all_candidates)} run dir(s) under {root_path} "
                f"but none have a checkpoint (last/best/policy_only.pt)."
            )
        raise FileNotFoundError(
            f"Could not resolve --resume {resume!r}: no path and no match for "
            f"{root_path / pattern}."
        )

    chosen = candidates[-1]
    if len(candidates) > 1:
        logger.info(
            f"Resume: {len(candidates)} resumable runs match {resume!r}, "
            f"picking most recent: {chosen.name}"
        )
    skipped = len(all_candidates) - len(candidates)
    if skipped:
        logger.info(
            f"Resume: skipped {skipped} matching run(s) without checkpoints."
        )
    return str(chosen)


def install_graceful_shutdown(
    trainer,
    checkpoint_dir: Path,
    *,
    writer=None,
    env=None,
) -> None:
    """SIGINT/SIGTERM handler that saves last.pt before exit."""
    state = {"triggered": False}

    def handler(signum, _frame):
        if state["triggered"]:
            logger.error("Second interrupt; aborting without save.")
            sys.exit(130)
        state["triggered"] = True
        logger.warning(
            f"Caught signal {signum}; saving checkpoint "
            f"(update={getattr(trainer, 'current_update', '?')}, "
            f"global_step={getattr(trainer, 'global_step', '?')})."
        )
        try:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            torch.save(trainer.state_dict(), checkpoint_dir / "last.pt")
            torch.save(trainer.policy.state_dict(), checkpoint_dir / "policy_only.pt")
            logger.warning(f"Saved last.pt + policy_only.pt to {checkpoint_dir}")
        except Exception as e:
            logger.error(f"Failed to save checkpoint on interrupt: {e}")
        try:
            if writer is not None:
                writer.close()
        except Exception:
            pass
        try:
            if env is not None:
                env.close()
        except Exception:
            pass
        sys.exit(130)

    signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGTERM, handler)
