"""Evaluate a trained Booster K1 PPO policy in mujoco_playground 0.2.0."""

from __future__ import annotations

import argparse
import pathlib

from brax.io import model
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks
import jax
import jax.numpy as jp
import mediapy as media
import numpy as np

import k1
from k1 import compat


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--params-path",
        type=pathlib.Path,
        default=pathlib.Path("runs/k1_ppo/params.pkl"),
        help="Path to saved Brax params.pkl.",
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
        help="Optional MP4 output path (e.g. runs/k1_ppo/rollout.mp4).",
    )
    return parser.parse_args()


def print_gait_stats(contacts: np.ndarray, foot_z: np.ndarray, dt: float, reward_cfg) -> None:
    """Summarise swing phases: time in the air before each touchdown and peak foot height.

    The `feet_air_time` reward pays (air_time - 0.2 s) at each touchdown, so swings
    shorter than 0.2 s (taps, bounces, shuffles) are penalised.
    """
    swings = []  # (air_time, peak_height)
    for foot in range(contacts.shape[1]):
        air, peak = None, -np.inf
        for t in range(len(contacts)):
            if not contacts[t, foot]:
                air = (air or 0.0) + dt
                peak = max(peak, foot_z[t, foot])
            elif air is not None:
                swings.append((air, peak))
                air, peak = None, -np.inf
    if not swings:
        print("Gait: no completed swings")
        return
    air, peak = np.array(swings).T
    stance_z = np.median(foot_z[contacts])
    n = len(air)
    print(
        f"Gait: {n} touchdowns ({n / (len(contacts) * dt):.1f}/s, both feet) | "
        f"air time median {np.median(air):.2f}s | "
        f"<0.1s {np.mean(air < 0.1) * 100:.0f}%, 0.1-0.2s {np.mean((air >= 0.1) & (air < 0.2)) * 100:.0f}%, "
        f">=0.2s {np.mean(air >= 0.2) * 100:.0f}%"
    )
    long = air >= 0.2
    if long.any():
        print(
            f"      swing height (>=0.2s swings) median {np.median(peak[long] - stance_z):.3f} m above stance "
            f"(feet_phase target {reward_cfg.max_foot_height:.2f} m on the foot site)"
        )


def main() -> None:
    args = parse_args()
    env = k1.load()
    compat.silence_solver_iteration_warnings(env)
    ppo_params = k1.brax_ppo_config()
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
    actions = []
    contacts = []  # per foot, after each step
    foot_z = []  # foot site height, per foot
    total_reward = 0.0
    survived = 0

    for _ in range(args.steps):
        rng, act_rng = jax.random.split(rng)
        state.info["command"] = command
        action, _ = inference_fn(state.obs, act_rng)
        actions.append(np.asarray(action))
        state = jit_step(state, action)
        contacts.append(np.asarray(state.info["last_contact"]))
        foot_z.append(np.asarray(state.data.site_xpos[env._feet_site_id, 2]))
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
    # Smoothness: mean absolute change of each joint's action between consecutive steps.
    action_jerk = float(np.mean(np.abs(np.diff(np.asarray(actions), axis=0))))
    print(f"Mean |action change| per joint per step = {action_jerk:.4f} (lower = smoother)")
    print_gait_stats(np.asarray(contacts), np.asarray(foot_z), env.dt, env._config.reward_config)

    if args.render_video is not None:
        args.render_video.parent.mkdir(parents=True, exist_ok=True)
        frames = env.render(trajectory, height=480, width=640, camera="track")
        media.write_video(str(args.render_video), frames, fps=int(1.0 / env.dt))
        print(f"Saved rollout video to {args.render_video}")


if __name__ == "__main__":
    main()
