"""Evaluate a trained Booster T1 PPO policy in mujoco_playground 0.2.0."""

from __future__ import annotations

import argparse
import pathlib

from brax.io import model
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks
import jax
import jax.numpy as jp
import mediapy as media
import mujoco.mjx.third_party.mujoco_warp as mjw
from mujoco_playground import registry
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--params-path",
        type=pathlib.Path,
        default=pathlib.Path("runs/t1_ppo/params.pkl"),
        help="Path to saved Brax params.pkl.",
    )
    parser.add_argument(
        "--env-name",
        default="T1JoystickFlatTerrain",
        choices=("T1JoystickFlatTerrain", "T1JoystickRoughTerrain"),
        help="Registered T1 environment name.",
    )
    parser.add_argument("--steps", type=int, default=500, help="Rollout steps (50 Hz).")
    parser.add_argument("--vx", type=float, default=0.5, help="Commanded forward velocity (m/s).")
    parser.add_argument("--vy", type=float, default=0.0, help="Commanded lateral velocity (m/s).")
    parser.add_argument("--vyaw", type=float, default=0.0, help="Commanded yaw rate (rad/s).")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--render-video",
        type=pathlib.Path,
        default=None,
        help="Optional MP4 output path (e.g. runs/t1_ppo/rollout.mp4).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    env = registry.load(args.env_name)
    _silence_solver_iteration_warnings(env)
    ppo_params = locomotion_params.brax_ppo_config(args.env_name)
    network_cfg = dict(ppo_params.network_factory)

    ppo_net = ppo_networks.make_ppo_networks(
        observation_size=env.observation_size,
        action_size=env.action_size,
        preprocess_observations_fn=running_statistics.normalize,
        **network_cfg,
    )
    make_policy = ppo_networks.make_inference_fn(ppo_net)
    params = model.load_params(str(args.params_path.resolve()))
    inference_fn = jax.jit(make_policy(params, deterministic=True))
    jit_reset = jax.jit(env.reset)
    jit_step = jax.jit(env.step)

    rng = jax.random.PRNGKey(args.seed)
    rng, reset_rng = jax.random.split(rng)
    state = jit_reset(reset_rng)
    command = jp.array([args.vx, args.vy, args.vyaw])
    state.info["command"] = command

    trajectory = [state]
    linvels = []
    angvels = []
    total_reward = 0.0
    survived = 0

    for _ in range(args.steps):
        rng, act_rng = jax.random.split(rng)
        state.info["command"] = command
        action, _ = inference_fn(state.obs, act_rng)
        state = jit_step(state, action)
        trajectory.append(state)
        linvels.append(np.asarray(env.get_local_linvel(state.data)))
        angvels.append(np.asarray(env.get_gyro(state.data)))
        total_reward += float(state.reward)
        survived += 1
        if float(state.done) > 0.5:
            break

    mean_linvel = np.mean(linvels, axis=0)
    mean_yaw = float(np.mean(np.asarray(angvels)[:, 2]))
    print(
        f"Rollout finished: survived={survived}/{args.steps} steps | "
        f"total_reward={total_reward:.3f}"
    )
    print(
        f"Command=[{args.vx:.2f}, {args.vy:.2f}, {args.vyaw:.2f}] | "
        f"Mean actual=[{mean_linvel[0]:.2f}, {mean_linvel[1]:.2f}, {mean_yaw:.2f}]"
    )

    if args.render_video is not None:
        args.render_video.parent.mkdir(parents=True, exist_ok=True)
        frames = env.render(trajectory, height=480, width=640, camera="track")
        media.write_video(str(args.render_video), frames, fps=int(1.0 / env.dt))
        print(f"Saved rollout video to {args.render_video}")


if __name__ == "__main__":
    main()
