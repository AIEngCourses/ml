"""Train Booster T1 locomotion with Brax PPO in mujoco_playground 0.2.0."""

from __future__ import annotations

import argparse
import functools
import json
import pathlib
import time

from brax.io import model
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo
import jax
import jax.numpy as jnp
import mujoco.mjx.third_party.mujoco_warp as mjw
from mujoco_playground import registry
from mujoco_playground import wrapper
from mujoco_playground.config import locomotion_params
import numpy as np


def _silence_solver_iteration_warnings(env) -> None:
    """Disable mujoco_warp solver iteration overflow prints (expected at iterations=3)."""
    mjx_model = getattr(env, "_mjx_model", None)
    if mjx_model is None:
        return
    opt_impl = getattr(mjx_model.opt, "_impl", None)
    if opt_impl is None or not hasattr(opt_impl, "warn_overflow"):
        return
    mask = int(mjw.OverflowType.ITERATIONS) | int(mjw.OverflowType.LS_ITERATIONS)
    env._mjx_model = mjx_model.tree_replace(
        {"opt._impl.warn_overflow": int(opt_impl.warn_overflow) & ~mask}
    )


def _install_jax_compat_shims() -> None:
    """Restore jax.device_put_replicated removed in JAX 0.12 for brax 0.14.2."""
    if hasattr(jax, "device_put_replicated"):
        return

    def _device_put_replicated(x, devices):
        mesh = jax.sharding.Mesh(np.array(devices), ("_replicated",))
        sharding = jax.sharding.NamedSharding(
            mesh, jax.sharding.PartitionSpec("_replicated")
        )
        replicated = jax.tree.map(
            lambda a: jnp.broadcast_to(
                a, (len(devices), *jnp.asarray(a).shape)
            ),
            x,
        )
        return jax.device_put(replicated, sharding)

    jax.device_put_replicated = _device_put_replicated


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--env-name",
        default="T1JoystickFlatTerrain",
        choices=("T1JoystickFlatTerrain", "T1JoystickRoughTerrain"),
        help="Registered T1 environment name.",
    )
    parser.add_argument(
        "--num-timesteps",
        type=int,
        default=None,
        help="Override total training timesteps (default: config value, 200M).",
    )
    parser.add_argument(
        "--num-evals",
        type=int,
        default=None,
        help="Override number of periodic evaluations.",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=None,
        help="Override number of parallel environments (default: 8192).",
    )
    parser.add_argument(
        "--impl",
        default=None,
        choices=("warp", "jax"),
        help="Override MJX backend implementation.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=pathlib.Path("runs/t1_ppo"),
        help="Directory for checkpoints, final params, and metrics.",
    )
    return parser.parse_args()


def main() -> None:
    _install_jax_compat_shims()
    args = parse_args()
    output_dir = args.output_dir.resolve()
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    config_overrides = {"impl": args.impl} if args.impl else None
    env = registry.load(args.env_name, config_overrides=config_overrides)
    eval_env = registry.load(args.env_name, config_overrides=config_overrides)
    _silence_solver_iteration_warnings(env)
    _silence_solver_iteration_warnings(eval_env)

    ppo_params = locomotion_params.brax_ppo_config(args.env_name)
    if args.num_timesteps is not None:
        ppo_params.num_timesteps = args.num_timesteps
    if args.num_evals is not None:
        ppo_params.num_evals = args.num_evals
    if args.num_envs is not None:
        ppo_params.num_envs = args.num_envs

    train_params = dict(ppo_params)
    network_cfg = dict(train_params.pop("network_factory"))
    network_factory = functools.partial(
        ppo_networks.make_ppo_networks, **network_cfg
    )
    randomizer = registry.get_domain_randomizer(args.env_name)

    start_time = time.monotonic()
    history: list[dict[str, float]] = []

    def progress(num_steps: int, metrics: dict) -> None:
        elapsed = time.monotonic() - start_time
        reward = float(metrics.get("eval/episode_reward", float("nan")))
        reward_std = float(metrics.get("eval/episode_reward_std", float("nan")))
        ep_len = float(metrics.get("eval/avg_episode_length", float("nan")))
        print(
            f"[step={num_steps:>10,d}] "
            f"reward={reward:8.3f} +/- {reward_std:6.3f} | "
            f"ep_len={ep_len:6.1f} | elapsed={elapsed:6.1f}s",
            flush=True,
        )
        history.append(
            {
                "step": int(num_steps),
                "elapsed_s": round(elapsed, 2),
                "eval/episode_reward": reward,
                "eval/episode_reward_std": reward_std,
                "eval/avg_episode_length": ep_len,
            }
        )

    print(
        f"Training {args.env_name} (impl={env._config.impl}, "
        f"num_timesteps={ppo_params.num_timesteps:,}, "
        f"num_envs={ppo_params.num_envs}, seed={args.seed})"
    )

    _, params, final_metrics = ppo.train(
        environment=env,
        eval_env=eval_env,
        wrap_env_fn=wrapper.wrap_for_brax_training,
        randomization_fn=randomizer,
        network_factory=network_factory,
        progress_fn=progress,
        save_checkpoint_path=str(ckpt_dir),
        seed=args.seed,
        **train_params,
    )

    params_path = output_dir / "params.pkl"
    model.save_params(str(params_path), params)

    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "env_name": args.env_name,
                "seed": args.seed,
                "num_timesteps": ppo_params.num_timesteps,
                "history": history,
                "final": {k: float(v) for k, v in final_metrics.items()},
            },
            indent=2,
        )
    )
    print(f"Saved params to {params_path} and metrics to {metrics_path}")


if __name__ == "__main__":
    main()
