"""Physics sanity checks for the K1 MJX model (CPU MuJoCo, no GPU needed).

Run: uv run pytest
"""

import pathlib
import sys

import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from k1 import constants as consts  # noqa: E402


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(consts.FEET_ONLY_FLAT_TERRAIN_XML))


def _random_pose(m, rng) -> np.ndarray:
    # Same joint randomization as Joystick.reset: home joint angles * U(0.5, 1.5).
    q = m.key("home").qpos.copy()
    q[7:] *= rng.uniform(0.5, 1.5, size=m.nu)
    return q


def test_explicit_damping_is_stable(model):
    """Euler with eulerdamp off integrates joint damping explicitly; it diverges when
    damping * dt / inertia > 2. T1's worst joint is ~0.83, so require < 1."""
    m = model
    assert m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_EULERDAMP
    d = mujoco.MjData(m)
    rng = np.random.default_rng(0)
    worst = 0.0
    for i in range(20):
        d.qpos[:] = m.key("home").qpos if i == 0 else _random_pose(m, rng)
        mujoco.mj_forward(m, d)
        M = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, d, M)
        ratio = m.dof_damping[6:] * m.opt.timestep / np.diag(M)[6:]
        worst = max(worst, ratio.max())
    assert worst < 1.0, f"max damping*dt/inertia = {worst:.2f}"


def test_random_action_rollouts_stay_finite(model):
    """Random actions from randomized start states never produce bad accelerations."""
    m = model
    d = mujoco.MjData(m)
    rng = np.random.default_rng(1)
    default_pose = m.key("home").qpos[7:]
    n_substeps = 10  # ctrl_dt 0.02 / sim_dt 0.002
    for _ in range(16):
        mujoco.mj_resetData(m, d)
        d.qpos[:] = _random_pose(m, rng)
        d.qvel[:6] = rng.uniform(-0.5, 0.5, size=6)
        for _ in range(150):
            # PPO's tanh-squashed actions lie in [-1, 1]; targets = default + action.
            d.ctrl[:] = default_pose + rng.uniform(-1.0, 1.0, size=m.nu)
            for _ in range(n_substeps):
                mujoco.mj_step(m, d)
        assert d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number == 0
        assert np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()
