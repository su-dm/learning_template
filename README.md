# RL Experiment Template

A small, opinionated PPO template for running reinforcement-learning
experiments on Gymnasium environments. Pure-PyTorch, YAML-driven,
timestamped run directories with full metric capture, checkpointing,
resume, optional TensorBoard / Weights & Biases tracking, and periodic
eval-during-training.

Out of the box it trains discrete-action PPO (`MLPActorCritic`) on any
Gymnasium env with a flat or flattenable observation. The
[Plugging in your environment](#plugging-in-your-environment) section
lists the few touch-points you'll edit for a custom task.

## Quick start

```bash
cd project_template
uv sync                                       # creates .venv and installs deps
                                              # or: pip install -e .

# Random-agent smoke test
uv run python -m src.train --config configs/experiments/00_smoke_random.yaml

# PPO on CartPole-v1
uv run python -m src.train --config configs/experiments/01_cartpole_ppo.yaml

# PPO + periodic eval-during-training + EV diagnostics on
uv run python -m src.train --config configs/experiments/03_cartpole_ppo_eval.yaml

# Override any config field from the CLI (YAML-parsed; dotted keys allowed)
uv run python -m src.train --config configs/experiments/01_cartpole_ppo.yaml \
    -o ppo.learning_rate=1e-4 -o ppo.compute_ev_diagnostics=true -o seed=7

# Multi-seed sweep (sequential, one process)
uv run python -m src.train --config configs/experiments/01_cartpole_ppo.yaml \
    --seeds 42 99 123

# Resume — accepts a .pt file, run dir, or bare experiment name
uv run python -m src.train --config <cfg> --resume 01_cartpole_ppo --resume-mode warm

# Evaluate
uv run python -m src.evaluate --checkpoint experiments/<run>/checkpoints/best.pt \
    --episodes 20
```

Optional extras: `uv sync --extra wandb` for Weights & Biases,
`uv sync --extra dev` for ruff + pytest.

## Run directory layout

```
experiments/<timestamp>_<experiment_name>__seed<N>/
  config.yaml                  resolved config snapshot (post-overrides)
  source_config.yaml           original YAML passed to --config
  summary.md, result.json      human-readable summary + final metrics
  train_metrics.csv            one row per episode
  update_metrics.csv           one row per PPO update (schema follows toggled diagnostics)
  evaluations/eval_metrics.csv one row per periodic eval (if enabled)
  checkpoints/
    last.pt, best.pt, policy_only.pt
    step_<N>_update_<U>.pt     step-keyed snapshots (optional)
  tb_logs/                     TensorBoard event files
  plots/                       auto-generated after training
  trajectories/                optional per-step CSVs
```

## Plugging in your environment

The template assumes a `Discrete` action space and a `Box` (or
flattenable) observation space. To run it on your own task you'll
typically edit one or two of the following:

1. **Register your env** with Gymnasium (or import a module that does)
   and set `env_id` / `env_kwargs` in the experiment YAML. If no
   changes are needed beyond a different env id, you're done.
2. **Custom wrappers** (reward shaping, observation injection, action
   masking, frame stacking, etc.): add them at the marked hook in
   `src/env.py::build_env` / `build_eval_env`.
3. **Custom policy architecture** (CNN, recurrent, dict-obs encoder,
   etc.): edit `src/networks.py::MLPActorCritic` or write a new
   `nn.Module` and point `src/train.py::build_policy` at it. The
   trainer only relies on these methods:
   - `policy.act(obs, deterministic) -> (action, log_prob, value)`
   - `policy.evaluate_actions(obs, actions) -> (log_prob, entropy, value)`
   - `policy.forward(obs) -> (logits, value)`
   - `policy.actor_params` / `policy.critic_params` (only required when
     `compute_grad_diagnostics: true`).
4. **Continuous action spaces** are not built in. The minimal change
   set: swap the `Categorical` in `MLPActorCritic` for e.g. a diagonal
   `Normal`, drop the `Discrete` check at the top of
   `src/ppo.py::PPOTrainer.__init__`, and update the action handling
   in `_collect_rollout` and `evaluate_actions` accordingly.
5. **Custom metrics**: forward keys you want logged via
   `log_info_keys: [...]` in the YAML; they show up as `info_<k>`
   columns in `train_metrics.csv`. For per-update metrics, edit
   `src/ppo.py::PPOTrainer._update` to add them to the returned dict —
   `update_metrics.csv` columns are derived from the dict's keys.

`build_env` already applies `RecordEpisodeStatistics` so
`info["episode"]` is populated on `done`, plus `FlattenObservation`
when needed.

## Configs

See `configs/experiments/01_cartpole_ppo.yaml` for a fully populated
example. Top-level keys:

| Field | Description |
|-------|-------------|
| `experiment_name` | Derived from the YAML filename stem; drives the run-dir name. |
| `description` | Free text for `summary.md`. |
| `agent` | `ppo` or `random`. |
| `env_id` / `env_kwargs` | Forwarded to `gym.make`. |
| `flatten_obs` | Apply `FlattenObservation` to non-flat observations. |
| `hidden_sizes` | MLP widths used for both the actor and the critic. |
| `episode_logging` / `save_trajectories` | Per-episode CSV / per-step trajectories. |
| `log_info_keys` | `info` keys to record as `info_<k>` columns. |
| `ppo` | All `PPOConfig` hyperparameters (see `src/ppo.py`). |
| `eval` | `{interval_updates, episodes, max_steps, deterministic}` — periodic eval during training. |
| `tracking` | `{backend: tensorboard\|wandb\|both\|none, project, entity, tags}`. |
| `checkpoint_metric` / `checkpoint_higher_is_better` | What `best.pt` tracks. |
| `resume_from` / `resume_mode` | Path or bare experiment name; `warm` or `full`. |

The interesting non-obvious knobs inside `ppo:`:

| Field | Default | Notes |
|-------|---------|-------|
| `value_loss_scale` | `none` | `none` / `running` / `batch` — divides the value MSE by the chosen variance estimate of returns. |
| `value_loss_batch_var_floor` | `1.0` | Floor on the batch-mode divisor. |
| `compute_grad_diagnostics` | `true` | Per-update actor / critic / `pg` / `vf` / `ent` gradient norms (coefficients baked in). ~+15-25 % wallclock on small nets. |
| `compute_ev_diagnostics` | `false` | Post-update EV + within-episode terciles + rollout distribution stats. ~+5 % wallclock. |
| `log_interval_minibatches` | `0` | Set to `N>0` to log one line every Nth minibatch inside the optimizer loop. |
| `checkpoint_interval_steps` | `50_000` | Step-keyed snapshot cadence. Set to `0` to disable. |
| `target_kl` | `0.03` | Approx-KL threshold for PPO epoch early-stopping; `null` disables. |

The always-on per-update CSV columns are: `update`, `global_step`,
`wall_time_s`, `steps_per_second`, `mean_episode_return`, `policy_loss`,
`value_loss` (raw MSE), `value_loss_scaled` (the actually-optimized
scaled loss), `entropy`, `approx_kl`, `clip_fraction`,
`explained_variance`, `learning_rate`, `early_stopped`, the grad-clip
observability (`grad_norm_pre_clip_{mean,max}`, `clip_fired_fraction`,
`max_grad_norm`), and the value-loss-scale diagnostics
(`return_var_used_for_scale`, `return_var_batch`). Toggled diagnostics
append columns on top of that set.

## Resume

`--resume` accepts a `.pt` file, a run dir, or a bare experiment name
(resolved to the most recent matching run that has a checkpoint).
`--resume-mode warm` loads policy weights only and resets the
optimizer + LR schedule + global step; `--resume-mode full` continues
the previous run from where it stopped. In a multi-seed sweep the
resume path is resolved **once** before the loop, so every seed warm-
starts from the same parent.

## License

MIT (or whatever you choose when forking this template).
