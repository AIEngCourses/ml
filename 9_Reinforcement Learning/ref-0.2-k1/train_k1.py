"""Train Booster K1 locomotion with Brax PPO in mujoco_playground 0.2.0."""

from __future__ import annotations

import argparse
import functools
import json
import pathlib
import time

from brax.io import model
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo
from mujoco_playground import wrapper

import k1
from k1 import compat


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--env-name",
        default=k1.ENV_NAME,
        choices=(k1.ENV_NAME,),
        help="Registered K1 environment name.",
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
    parser.add_argument(
        "--reward-scale",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="Override one reward weight, e.g. --reward-scale action_rate=-0.05 (repeatable).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=pathlib.Path("runs/k1_ppo"),
        help="Directory for checkpoints, final params, and metrics.",
    )
    return parser.parse_args()


def main() -> None:
    compat.install_jax_compat_shims()
    args = parse_args()
    output_dir = args.output_dir.resolve()
    if (output_dir / "params.pkl").exists():
        raise SystemExit(f"{output_dir} already holds a finished run; choose a new --output-dir.")
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    config_overrides = {}
    if args.impl:
        config_overrides["impl"] = args.impl
    known_scales = k1.joystick.default_config().reward_config.scales
    for item in args.reward_scale:
        name, sep, value = item.partition("=")
        if not sep or name not in known_scales:
            raise SystemExit(f"--reward-scale {item!r}: expected NAME=VALUE with NAME in {sorted(known_scales)}")
        config_overrides[f"reward_config.scales.{name}"] = float(value)
    config_overrides = config_overrides or None
    env = k1.load(config_overrides)
    eval_env = k1.load(config_overrides)
    compat.silence_solver_iteration_warnings(env)
    compat.silence_solver_iteration_warnings(eval_env)

    ppo_params = k1.brax_ppo_config()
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
    randomizer = k1.domain_randomize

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
                "reward_scale_overrides": args.reward_scale,
                "reward_scales": dict(env._config.reward_config.scales),
                "history": history,
                "final": {k: float(v) for k, v in final_metrics.items()},
            },
            indent=2,
        )
    )
    print(f"Saved params to {params_path} and metrics to {metrics_path}")


if __name__ == "__main__":
    main()
