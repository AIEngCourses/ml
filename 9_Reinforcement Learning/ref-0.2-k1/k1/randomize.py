"""Domain randomization for K1.

Same distributions as mujoco_playground's T1 randomizer (Apache-2.0, DeepMind),
except: IDs are looked up by name instead of hard-coded, the joint count comes
from the model, and the added trunk mass is halved (K1 trunk 6.5 kg vs T1 11.7 kg).
"""

import jax
import mujoco
from mujoco import mjx
import numpy as np

from k1 import constants as consts

_m = mujoco.MjModel.from_xml_path(str(consts.FEET_ONLY_FLAT_TERRAIN_XML))
FLOOR_GEOM_ID = _m.geom("floor").id
TORSO_BODY_ID = _m.body(consts.ROOT_BODY).id
ANKLE_DOF_IDS = np.array([_m.joint(j).dofadr[0] for j in consts.ANKLE_JOINTS])
NU = _m.nu
TORSO_ADDED_MASS = 0.5  # kg, T1 uses 1.0
del _m


def domain_randomize(model: mjx.Model, rng: jax.Array):
    @jax.vmap
    def rand_dynamics(rng):
        # Floor friction: U(0.2, 0.6).
        rng, key = jax.random.split(rng)
        geom_friction = model.geom_friction.at[FLOOR_GEOM_ID, 0].set(
            jax.random.uniform(key, minval=0.2, maxval=0.6)
        )

        # Joint friction loss: *U(0.9, 1.1).
        rng, key = jax.random.split(rng)
        frictionloss = model.dof_frictionloss[6:] * jax.random.uniform(
            key, shape=(NU,), minval=0.9, maxval=1.1
        )
        dof_frictionloss = model.dof_frictionloss.at[6:].set(frictionloss)

        # Armature: *U(1.0, 1.05).
        rng, key = jax.random.split(rng)
        armature = model.dof_armature[6:] * jax.random.uniform(
            key, shape=(NU,), minval=1.0, maxval=1.05
        )
        dof_armature = model.dof_armature.at[6:].set(armature)

        # All link masses: *U(0.98, 1.02).
        rng, key = jax.random.split(rng)
        dmass = jax.random.uniform(key, shape=(model.nbody,), minval=0.98, maxval=1.02)
        body_mass = model.body_mass.at[:].set(model.body_mass * dmass)

        # Extra trunk mass: +U(-0.5, 0.5) kg.
        rng, key = jax.random.split(rng)
        dmass = jax.random.uniform(key, minval=-TORSO_ADDED_MASS, maxval=TORSO_ADDED_MASS)
        body_mass = body_mass.at[TORSO_BODY_ID].set(body_mass[TORSO_BODY_ID] + dmass)

        # Joint zero offsets: +U(-0.05, 0.05).
        rng, key = jax.random.split(rng)
        qpos0 = model.qpos0.at[7:].set(
            model.qpos0[7:] + jax.random.uniform(key, shape=(NU,), minval=-0.05, maxval=0.05)
        )

        # Actuator stiffness: *U(0.9, 1.1).
        rng, key = jax.random.split(rng)
        kp = model.actuator_gainprm[:, 0] * jax.random.uniform(key, (model.nu,), minval=0.9, maxval=1.1)
        actuator_gainprm = model.actuator_gainprm.at[:, 0].set(kp)
        actuator_biasprm = model.actuator_biasprm.at[:, 1].set(-kp)

        # Ankle damping: *U(0.5, 2.0).
        rng, key = jax.random.split(rng)
        kd = model.dof_damping[ANKLE_DOF_IDS] * jax.random.uniform(
            key, (len(ANKLE_DOF_IDS),), minval=0.5, maxval=2.0
        )
        dof_damping = model.dof_damping.at[ANKLE_DOF_IDS].set(kd)

        return (
            geom_friction,
            dof_frictionloss,
            dof_armature,
            body_mass,
            qpos0,
            actuator_gainprm,
            actuator_biasprm,
            dof_damping,
        )

    (
        friction,
        frictionloss,
        armature,
        body_mass,
        qpos0,
        actuator_gainprm,
        actuator_biasprm,
        dof_damping,
    ) = rand_dynamics(rng)

    fields = {
        "geom_friction": friction,
        "dof_frictionloss": frictionloss,
        "dof_armature": armature,
        "body_mass": body_mass,
        "qpos0": qpos0,
        "actuator_gainprm": actuator_gainprm,
        "actuator_biasprm": actuator_biasprm,
        "dof_damping": dof_damping,
    }
    in_axes = jax.tree_util.tree_map(lambda x: None, model)
    in_axes = in_axes.tree_replace({k: 0 for k in fields})
    model = model.tree_replace(fields)
    return model, in_axes
