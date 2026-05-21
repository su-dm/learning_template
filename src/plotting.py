"""Plot training CSVs into the run's plots/ directory."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd
from loguru import logger

_EPISODE_SERIES = [
    ("episode_return", "Episode return", "episode_return"),
    ("episode_length", "Episode length", "episode_length"),
    ("reward_per_step", "Reward per step", "reward_per_step"),
]

_UPDATE_SERIES = [
    ("policy_loss", "Policy loss"),
    ("value_loss", "Value loss (raw MSE)"),
    ("value_loss_scaled", "Value loss (optimized, scaled)"),
    ("entropy", "Policy entropy"),
    ("approx_kl", "Approx KL"),
    ("clip_fraction", "PPO clip fraction"),
    ("explained_variance", "Explained variance (pre-update)"),
    ("ev_delta", "Explained variance delta (post - pre)"),
    ("grad_norm_pre_clip_mean", "Grad norm (pre-clip, mean)"),
    ("clip_fired_fraction", "Grad clipping fired fraction"),
    ("actor_grad_norm", "Actor gradient norm"),
    ("critic_grad_norm", "Critic gradient norm"),
    ("mean_episode_return", "Mean episode return (rolling)"),
    ("learning_rate", "Learning rate"),
]


def _rolling(series: pd.Series, window: int = 20) -> pd.Series:
    w = max(1, min(window, max(1, len(series) // 5)))
    return series.rolling(w, min_periods=1).mean()


def _line_plot(x, y, ylabel: str, xlabel: str, out: Path) -> Path | None:
    if y.isna().all():
        return None
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(x, y, alpha=0.35, linewidth=1.0, label="raw")
    ax.plot(x, _rolling(y), linewidth=2.0, label="rolling")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize="small")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_training_metrics(
    metrics_csv: str | Path,
    plot_dir: str | Path,
    *,
    n_steps_per_update: int | None = None,
) -> list[Path]:
    path = Path(metrics_csv)
    if not path.is_file():
        logger.warning(f"No train metrics at {path}")
        return []
    df = pd.read_csv(path)
    if df.empty:
        return []
    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)
    x = df["global_step"].values if "global_step" in df.columns else df.index.values
    outputs: list[Path] = []
    for col, ylabel, suffix in _EPISODE_SERIES:
        if col not in df.columns:
            continue
        out = plot_dir / f"{suffix}.png"
        if _line_plot(x, df[col], ylabel, "global_step", out):
            outputs.append(out)
    if n_steps_per_update and "global_step" in df.columns:
        df = df.copy()
        df["update"] = (df["global_step"] // n_steps_per_update).astype(int)
        xu = df["update"].values
        for col, ylabel, suffix in _EPISODE_SERIES:
            if col not in df.columns:
                continue
            out = plot_dir / f"{suffix}_by_update.png"
            if _line_plot(xu, df[col], ylabel, "PPO update", out):
                outputs.append(out)
    return outputs


def plot_update_metrics(
    update_csv: str | Path,
    train_csv: str | Path,
    plot_dir: str | Path,
    *,
    n_steps_per_update: int | None = None,
) -> list[Path]:
    path = Path(update_csv)
    if not path.is_file():
        logger.warning(f"No update metrics at {path}")
        return []
    df = pd.read_csv(path)
    if df.empty:
        return []
    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)
    x = df["update"].values if "update" in df.columns else df.index.values
    outputs: list[Path] = []
    for col, ylabel in _UPDATE_SERIES:
        if col not in df.columns:
            continue
        out = plot_dir / f"update_{col}.png"
        if _line_plot(x, df[col], ylabel, "PPO update", out):
            outputs.append(out)
    _ = train_csv, n_steps_per_update
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=str)
    parser.add_argument("--n-steps", type=int, default=None)
    args = parser.parse_args()
    run = Path(args.run_dir)
    plot_training_metrics(run / "train_metrics.csv", run / "plots", n_steps_per_update=args.n_steps)
    plot_update_metrics(
        run / "update_metrics.csv",
        run / "train_metrics.csv",
        run / "plots",
        n_steps_per_update=args.n_steps,
    )


if __name__ == "__main__":
    main()
