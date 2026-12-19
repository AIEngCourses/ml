"""Runtime workarounds for jax 0.12 + brax 0.14.2 + mujoco_warp (same as ref-0.2-t1/train_t1.py)."""

import jax
import jax.numpy as jnp
import mujoco.mjx.third_party.mujoco_warp as mjw
import numpy as np


def silence_solver_iteration_warnings(env) -> None:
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


def install_jax_compat_shims() -> None:
    """Restore jax.device_put_replicated removed in JAX 0.12 for brax 0.14.2."""
    if hasattr(jax, "device_put_replicated"):
        return

    def _device_put_replicated(x, devices):
        mesh = jax.sharding.Mesh(np.array(devices), ("_replicated",))
        sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("_replicated"))
        replicated = jax.tree.map(
            lambda a: jnp.broadcast_to(a, (len(devices), *jnp.asarray(a).shape)), x
        )
        return jax.device_put(replicated, sharding)

    jax.device_put_replicated = _device_put_replicated
