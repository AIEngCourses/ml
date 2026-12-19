"""Booster K1 locomotion task for mujoco_playground 0.2.0.

Use `k1.load()` to create the environment. Importing this package also registers
`K1JoystickFlatTerrain` with mujoco_playground, but `registry.load()` first makes
sure MuJoCo Menagerie is downloaded (a git clone K1 does not need), so the scripts
avoid it.
"""

import functools

from mujoco_playground._src import locomotion
from mujoco_playground.config import locomotion_params

from k1 import joystick
from k1 import randomize

ENV_NAME = "K1JoystickFlatTerrain"

locomotion.register_environment(
    ENV_NAME,
    functools.partial(joystick.Joystick, task="flat_terrain"),
    joystick.default_config,
)

domain_randomize = randomize.domain_randomize


def load(config_overrides=None) -> joystick.Joystick:
    """Create the K1 flat-terrain joystick environment (no Menagerie download)."""
    return joystick.Joystick(task="flat_terrain", config_overrides=config_overrides)


def brax_ppo_config():
    """PPO hyperparameters: unchanged from MuJoCo Playground's tuned T1 config."""
    cfg = locomotion_params.brax_ppo_config("T1JoystickFlatTerrain")
    cfg.episode_length = joystick.default_config().episode_length
    return cfg
