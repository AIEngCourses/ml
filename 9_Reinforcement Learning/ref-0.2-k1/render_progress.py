"""Render a grid of K1 robots driven by PPO checkpoints from different training stages.

Training runs headless (8192 robots on the GPU, no rendering), so this does not
record the training itself. It replays the saved policy at a few stages, each
on a grid of robots with random commands. Robots that fall are reset, as in
training. Actions are sampled with exploration noise, like during training,
unless --deterministic is given.

Example:
    uv run python render_progress.py --run-dir runs/k1_flat_200m_airtime
"""

from __future__ import annotations

import argparse
import pathlib
import types

from brax.io import model
from brax.training import checkpoint
from brax.training.acme import specs
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks
import jax
import jax.numpy as jp
import mediapy as media
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import k1
from k1 import compat


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=pathlib.Path, default=pathlib.Path("runs/k1_flat_200m_airtime"))
    parser.add_argument(
        "--stages",
        nargs="+",
        default=["0", "000010649600", "000053248000", "final"],
        help="'0' = untrained network, a checkpoint folder name, or 'final' (params.pkl).",
    )
    parser.add_argument("--grid", type=int, default=3, help="Grid side: 3 -> 3x3 robots.")
    parser.add_argument("--seconds", type=float, default=3.0, help="Length of each stage.")
    parser.add_argument("--tile-width", type=int, default=320)
    parser.add_argument("--tile-height", type=int, default=240)
    parser.add_argument("--deterministic", action="store_true", help="Use the mean action (no exploration noise).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=pathlib.Path, default=None, help="Default: <run-dir>/training_progress.mp4")
    return parser.parse_args()


def load_stage(stage: str, run_dir: pathlib.Path, ppo_net, obs_example, rng):
    """Return (params, label) for one stage."""
    if stage == "0":
        obs_spec = jax.tree.map(lambda x: specs.Array(x.shape[-1:], jp.dtype("float32")), obs_example)
        k_pol, k_val = jax.random.split(rng)
        params = (
            running_statistics.init_state(obs_spec),
            ppo_net.policy_network.init(k_pol),
            ppo_net.value_network.init(k_val),
        )
        return params, "Langkah ke-0 (belum dilatih)"
    if stage == "final":
        params = model.load_params(str((run_dir / "params.pkl").resolve()))
        return params, "Akhir training (200 juta langkah)"
    params = tuple(checkpoint.load(str((run_dir / "checkpoints" / stage).resolve())))
    return params, f"Langkah ke-{int(stage) / 1e6:.1f} juta"


def rollout(env, policy, n_robots: int, n_steps: int, rng):
    """Run n_robots in parallel; reset any robot that falls. Returns per-step render data."""
    jit_reset = jax.jit(jax.vmap(env.reset))
    jit_step = jax.jit(jax.vmap(env.step))
    jit_policy = jax.jit(policy)

    @jax.jit
    def reset_done(state, fresh):
        done = state.done > 0.5

        def pick(new, old):
            # Warp keeps some shared (not per-robot) buffers in the state; leave those
            # alone, as mujoco_playground's BraxAutoResetWrapper does.
            if old.ndim == 0 or old.shape[0] != done.shape[0]:
                return old
            mask = done.reshape(done.shape + (1,) * (old.ndim - 1))
            return jp.where(mask, new, old)

        return jax.tree.map(pick, fresh, state)

    rng, key = jax.random.split(rng)
    state = jit_reset(jax.random.split(key, n_robots))
    frames = []
    for _ in range(n_steps):
        frames.append(
            {
                k: np.asarray(getattr(state.data, k))
                for k in ("qpos", "qvel", "mocap_pos", "mocap_quat", "xfrc_applied")
            }
        )
        rng, act_key, reset_key = jax.random.split(rng, 3)
        action, _ = jit_policy(state.obs, act_key)
        state = jit_step(state, action)
        if bool(jp.any(state.done > 0.5)):
            fresh = jit_reset(jax.random.split(reset_key, n_robots))
            state = reset_done(state, fresh)
    return frames


def render_grid(mj_model, frames, grid: int, width: int, height: int, label: str) -> list[np.ndarray]:
    renderer = mujoco.Renderer(mj_model, height=height, width=width)
    data = mujoco.MjData(mj_model)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", size=max(14, height // 10))
    except OSError:
        font = ImageFont.load_default()
    out = []
    for f in frames:
        tiles = []
        for i in range(grid * grid):
            data.qpos, data.qvel = f["qpos"][i], f["qvel"][i]
            data.mocap_pos, data.mocap_quat = f["mocap_pos"][i], f["mocap_quat"][i]
            data.xfrc_applied = f["xfrc_applied"][i]
            mujoco.mj_forward(mj_model, data)
            renderer.update_scene(data, camera="track")
            tiles.append(renderer.render())
        rows = [np.concatenate(tiles[r * grid:(r + 1) * grid], axis=1) for r in range(grid)]
        img = Image.fromarray(np.concatenate(rows, axis=0))
        draw = ImageDraw.Draw(img)
        draw.text((12, 10), label, font=font, fill="white", stroke_width=3, stroke_fill="black")
        out.append(np.asarray(img))
    renderer.close()
    return out


def main() -> None:
    args = parse_args()
    out = args.out or args.run_dir / "training_progress.mp4"
    env = k1.load()
    compat.silence_solver_iteration_warnings(env)
    network_cfg = dict(k1.brax_ppo_config().network_factory)
    ppo_net = ppo_networks.make_ppo_networks(
        observation_size=env.observation_size,
        action_size=env.action_size,
        preprocess_observations_fn=running_statistics.normalize,
        **network_cfg,
    )
    make_policy = ppo_networks.make_inference_fn(ppo_net)
    obs_example = env.reset(jax.random.PRNGKey(0)).obs

    n_robots = args.grid * args.grid
    n_steps = int(round(args.seconds / env.dt))
    rng = jax.random.PRNGKey(args.seed)
    video = []
    for stage in args.stages:
        rng, init_key, roll_key = jax.random.split(rng, 3)
        params, label = load_stage(stage, args.run_dir, ppo_net, obs_example, init_key)
        policy = make_policy(params, deterministic=args.deterministic)
        print(f"{label}: simulating {n_robots} robots x {n_steps} steps")
        frames = rollout(env, policy, n_robots, n_steps, roll_key)
        video += render_grid(env.mj_model, frames, args.grid, args.tile_width, args.tile_height, label)

    out.parent.mkdir(parents=True, exist_ok=True)
    media.write_video(str(out), video, fps=int(round(1.0 / env.dt)))
    print(f"Saved {len(video) * env.dt:.1f}s video to {out}")


if __name__ == "__main__":
    main()
