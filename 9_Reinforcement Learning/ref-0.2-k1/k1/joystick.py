"""Booster K1 joystick (velocity-tracking) task for mujoco_playground 0.2.0.

Reuses mujoco_playground's T1 joystick task (Apache-2.0, DeepMind) unchanged for
observations, rewards, pushes and termination. Only the robot-specific parts are
overridden here:

- the model (k1/xmls) and how it is loaded;
- joint names and pose-cost weights in `_post_init`;
- the hard-coded T1 joint count (23) in `reset`;
- the feet-distance threshold, which T1 hard-codes for its wider hips;
- command ranges and swing height scaled to K1's smaller size.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
from ml_collections import config_dict
import mujoco
from mujoco import mjx
from mujoco.mjx._src import math
from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.t1 import joystick as t1_joystick
import numpy as np

from k1 import constants as consts


def default_config() -> config_dict.ConfigDict:
    """T1 defaults, with values that depend on robot size adjusted for K1."""
    cfg = t1_joystick.default_config()
    # K1 legs are ~15% shorter than T1 (hip-to-ankle 0.44 m vs 0.52 m).
    cfg.lin_vel_x = [-0.8, 0.8]
    cfg.lin_vel_y = [-0.6, 0.6]
    cfg.reward_config.max_foot_height = 0.10  # T1: 0.12
    cfg.reward_config.base_height_target = 0.544  # home trunk height (cost unused by default)
    # Feet closer than this (lateral, in the body frame) are penalised. T1 hard-codes
    # 0.2 m for a 0.212 m stance width; K1's stance width is 0.192 m.
    cfg.reward_config.feet_distance_min = 0.18
    return cfg


class Joystick(t1_joystick.Joystick):
    """Track a joystick velocity command with Booster K1."""

    def __init__(
        self,
        task: str = "flat_terrain",
        config: Optional[config_dict.ConfigDict] = None,
        config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
    ) -> None:
        if config is None:
            config = default_config()
        # Skip T1Env.__init__ (it loads T1 assets); same steps, K1 model.
        mjx_env.MjxEnv.__init__(self, config, config_overrides)
        xml_path = consts.task_to_xml(task)
        self._mj_model = mujoco.MjModel.from_xml_path(str(xml_path))
        self._mj_model.opt.timestep = self.sim_dt
        self._mj_model.opt.ccd_iterations = 10
        self._mj_model.vis.global_.offwidth = 3840
        self._mj_model.vis.global_.offheight = 2160
        self._mjx_model = mjx.put_model(self._mj_model, impl=self._config.impl)
        self._xml_path = xml_path.as_posix()
        self._post_init()

    def _post_init(self) -> None:
        m = self._mj_model
        self._init_q = jp.array(m.keyframe("home").qpos)
        self._default_pose = jp.array(m.keyframe("home").qpos[7:])

        # First joint is the freejoint.
        self._lowers, self._uppers = m.jnt_range[1:].T
        c = (self._lowers + self._uppers) / 2
        r = self._uppers - self._lowers
        self._soft_lowers = c - 0.5 * r * self._config.soft_joint_pos_limit_factor
        self._soft_uppers = c + 0.5 * r * self._config.soft_joint_pos_limit_factor

        self._hip_indices = jp.array([m.joint(j).qposadr[0] - 7 for j in consts.HIP_JOINTS])
        self._knee_indices = jp.array([m.joint(j).qposadr[0] - 7 for j in consts.KNEE_JOINTS])

        if len(consts.POSE_WEIGHTS) != m.nu:
            raise ValueError(f"POSE_WEIGHTS has {len(consts.POSE_WEIGHTS)} entries, model has nu={m.nu}")
        self._weights = jp.array(consts.POSE_WEIGHTS)

        self._torso_body_id = m.body(consts.ROOT_BODY).id
        self._torso_mass = m.body_subtreemass[self._torso_body_id]
        self._site_id = m.site("imu").id

        self._feet_site_id = np.array([m.site(name).id for name in consts.FEET_SITES])
        self._floor_geom_id = m.geom("floor").id
        self._left_feet_geom_id = np.array([m.geom(name).id for name in consts.LEFT_FEET_GEOMS])
        self._right_feet_geom_id = np.array([m.geom(name).id for name in consts.RIGHT_FEET_GEOMS])

        foot_linvel_sensor_adr = []
        for site in consts.FEET_SITES:
            sensor_id = m.sensor(f"{site}_global_linvel").id
            adr, dim = m.sensor_adr[sensor_id], m.sensor_dim[sensor_id]
            foot_linvel_sensor_adr.append(list(range(adr, adr + dim)))
        self._foot_linvel_sensor_adr = jp.array(foot_linvel_sensor_adr)

        self._left_foot_box_geom_id = m.geom("left_foot").id
        self._right_foot_box_geom_id = m.geom("right_foot").id

        self._left_foot_floor_found_sensor = [
            m.sensor(f"left_foot_{i}_floor_found").id for i in range(1, 5)
        ]
        self._right_foot_floor_found_sensor = [
            m.sensor(f"right_foot_{i}_floor_found").id for i in range(1, 5)
        ]
        self._left_foot_right_foot_found_sensor = m.sensor("left_foot_right_foot_found").id

    def reset(self, rng: jax.Array) -> mjx_env.State:
        # Same as T1 Joystick.reset, with the joint count taken from the model.
        nu = self.mjx_model.nu
        qpos = self._init_q
        qvel = jp.zeros(self.mjx_model.nv)

        # x=+U(-0.5, 0.5), y=+U(-0.5, 0.5), yaw=U(-3.14, 3.14).
        rng, key = jax.random.split(rng)
        dxy = jax.random.uniform(key, (2,), minval=-0.5, maxval=0.5)
        qpos = qpos.at[0:2].set(qpos[0:2] + dxy)
        rng, key = jax.random.split(rng)
        yaw = jax.random.uniform(key, (1,), minval=-3.14, maxval=3.14)
        quat = math.axis_angle_to_quat(jp.array([0, 0, 1]), yaw)
        qpos = qpos.at[3:7].set(math.quat_mul(qpos[3:7], quat))

        # qpos[7:] *= U(0.5, 1.5)
        rng, key = jax.random.split(rng)
        qpos = qpos.at[7:].set(qpos[7:] * jax.random.uniform(key, (nu,), minval=0.5, maxval=1.5))

        # d(xyzrpy) = U(-0.5, 0.5)
        rng, key = jax.random.split(rng)
        qvel = qvel.at[0:6].set(jax.random.uniform(key, (6,), minval=-0.5, maxval=0.5))

        data = mjx_env.make_data(
            self.mj_model,
            qpos=qpos,
            qvel=qvel,
            ctrl=qpos[7:],
            impl=self.mjx_model.impl.value,
            naconmax=self._config.naconmax,
            njmax=self._config.njmax,
        )
        data = mjx.forward(self.mjx_model, data)

        # Gait phase, frequency U(1.25, 1.75) Hz.
        rng, key = jax.random.split(rng)
        gait_freq = jax.random.uniform(key, (1,), minval=1.25, maxval=1.75)
        phase_dt = 2 * jp.pi * self.dt * gait_freq
        phase = jp.array([0, jp.pi])

        rng, cmd_rng = jax.random.split(rng)
        cmd = self.sample_command(cmd_rng)

        rng, push_rng = jax.random.split(rng)
        push_interval = jax.random.uniform(
            push_rng,
            minval=self._config.push_config.interval_range[0],
            maxval=self._config.push_config.interval_range[1],
        )
        push_interval_steps = jp.round(push_interval / self.dt).astype(jp.int32)

        info = {
            "rng": rng,
            "step": 0,
            "command": cmd,
            "last_act": jp.zeros(nu),
            "last_last_act": jp.zeros(nu),
            "motor_targets": jp.zeros(nu),
            "feet_air_time": jp.zeros(2),
            "last_contact": jp.zeros(2, dtype=bool),
            "swing_peak": jp.zeros(2),
            "phase_dt": phase_dt,
            "phase": phase,
            "push": jp.array([0.0, 0.0]),
            "push_step": 0,
            "push_interval_steps": push_interval_steps,
            "filtered_linvel": jp.zeros(3),
            "filtered_angvel": jp.zeros(3),
        }

        metrics = {f"reward/{k}": jp.zeros(()) for k in self._config.reward_config.scales.keys()}
        metrics["swing_peak"] = jp.zeros(())

        left = jp.array([
            data.sensordata[self._mj_model.sensor_adr[s]] > 0 for s in self._left_foot_floor_found_sensor
        ])
        right = jp.array([
            data.sensordata[self._mj_model.sensor_adr[s]] > 0 for s in self._right_foot_floor_found_sensor
        ])
        contact = jp.hstack([jp.any(left), jp.any(right)])

        obs = self._get_obs(data, info, contact)
        reward, done = jp.zeros(2)
        return mjx_env.State(data, obs, reward, done, metrics, info)

    def _cost_feet_distance(self, data: mjx.Data, info: dict[str, Any]) -> jax.Array:
        # Same as T1, with the minimum distance read from the config.
        del info
        left_foot_pos = data.site_xpos[self._feet_site_id[0]]
        right_foot_pos = data.site_xpos[self._feet_site_id[1]]
        base_xmat = data.site_xmat[self._site_id]
        base_yaw = jp.arctan2(base_xmat[1, 0], base_xmat[0, 0])
        feet_distance = jp.abs(
            jp.cos(base_yaw) * (left_foot_pos[1] - right_foot_pos[1])
            - jp.sin(base_yaw) * (left_foot_pos[0] - right_foot_pos[0])
        )
        return jp.clip(self._config.reward_config.feet_distance_min - feet_distance, min=0.0, max=0.1)
