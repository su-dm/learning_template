"""Unified experiment tracking for TensorBoard and Weights & Biases."""

from __future__ import annotations

from typing import Any, Protocol

from loguru import logger

from src.experiment import TrackingConfig


class MetricsWriter(Protocol):
    def add_scalar(self, tag: str, value: float, step: int) -> None: ...
    def flush(self) -> None: ...
    def close(self) -> None: ...


class _NoOpWriter:
    def add_scalar(self, tag: str, value: float, step: int) -> None:
        pass

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass


class TensorBoardWriter:
    def __init__(self, log_dir: str):
        from torch.utils.tensorboard import SummaryWriter

        self._writer = SummaryWriter(log_dir=log_dir)

    def add_scalar(self, tag: str, value: float, step: int) -> None:
        self._writer.add_scalar(tag, value, step)

    def flush(self) -> None:
        self._writer.flush()

    def close(self) -> None:
        self._writer.close()


class WandbWriter:
    def __init__(
        self,
        project: str,
        name: str,
        config: dict[str, Any],
        log_dir: str,
        entity: str | None = None,
        tags: list[str] | None = None,
    ):
        try:
            import wandb
        except ImportError as e:
            raise ImportError(
                "wandb is not installed. Install with: uv sync --extra wandb"
            ) from e

        self._wandb = wandb
        self._run = wandb.init(
            project=project,
            entity=entity,
            name=name,
            config=config,
            dir=log_dir,
            tags=tags or [],
            reinit=True,
        )

    def add_scalar(self, tag: str, value: float, step: int) -> None:
        self._wandb.log({tag: value}, step=step)

    def flush(self) -> None:
        # W&B auto-flushes on log; no-op kept for the Protocol.
        pass

    def close(self) -> None:
        if self._run is not None:
            self._run.finish()


class CompositeWriter:
    """Fan out scalars to multiple backends."""

    def __init__(self, writers: list[MetricsWriter]):
        self._writers = writers

    def add_scalar(self, tag: str, value: float, step: int) -> None:
        for w in self._writers:
            w.add_scalar(tag, value, step)

    def flush(self) -> None:
        import contextlib
        for w in self._writers:
            with contextlib.suppress(Exception):
                w.flush()

    def close(self) -> None:
        for w in self._writers:
            w.close()


def create_tracker(
    cfg: TrackingConfig,
    *,
    run_name: str,
    log_dir: str,
    hparams: dict[str, Any],
) -> MetricsWriter:
    """Build a metrics writer from tracking config."""
    backend = (cfg.backend or "tensorboard").lower()
    writers: list[MetricsWriter] = []

    if backend in ("tensorboard", "both"):
        writers.append(TensorBoardWriter(log_dir=log_dir))
    if backend in ("wandb", "both"):
        writers.append(
            WandbWriter(
                project=cfg.project,
                name=run_name,
                config=hparams,
                log_dir=log_dir,
                entity=cfg.entity,
                tags=cfg.tags,
            )
        )
    if backend == "none":
        return _NoOpWriter()
    if not writers:
        logger.warning(f"Unknown tracking backend {backend!r}; disabling logging.")
        return _NoOpWriter()
    if len(writers) == 1:
        return writers[0]
    return CompositeWriter(writers)
