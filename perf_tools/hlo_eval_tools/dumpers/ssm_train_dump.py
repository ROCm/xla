"""Dump the dynamax LGSSM parameter-estimation step HLO at a given device count.

Covers `state_space_models/lgssm_sgd`: one optimizer step on the LGSSM marginal
log-likelihood. In this category "training" is parameter estimation rather than
neural-network training.

Shapes come from the checked-in 1-GPU module: state_dim 16, emission_dim 8, no
inputs (`dynamics_input_weights f32[16,0]`), and
`batch_emissions f32[4,1024,8]` -- 4 sequences of 1024 timesteps.

The committed module contains native `cholesky` and `triangular-solve` HLO ops
and no custom call. The FFI handler problem the README documents for this
category (`hipsolver_potrf_ffi`) bites at replay time, not here: the
pre-optimization HLO still carries the portable ops.

Environment:

    pip install jax==0.10.2 jaxlib==0.10.2 optax==0.2.8 dynamax

Usage:  python ssm_train_dump.py <num_devices> <out_dir>
"""

import os
import sys

# Run under `python -I` (the HLO corpus is dumped from third-party model code),
# which drops the script directory from sys.path.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _fsdp_common  # noqa: E402

STATE_DIM = 16
EMISSION_DIM = 8
NUM_SEQS = 4
NUM_STEPS = 1024


def main(num_devices: int, out_dir: str) -> int:
    out = _fsdp_common.setup_dump(out_dir, num_devices)

    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    from dynamax.linear_gaussian_ssm import LinearGaussianSSM
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    model = LinearGaussianSSM(STATE_DIM, EMISSION_DIM)
    init_params, _ = model.initialize(jax.random.PRNGKey(0))

    params = jax.tree_util.tree_map(
        lambda x: jax.ShapeDtypeStruct(jnp.shape(x), jnp.float32), init_params
    )
    opt = optax.adam(1e-2)
    opt_state = jax.eval_shape(opt.init, params)
    batch_emissions = jax.ShapeDtypeStruct(
        (NUM_SEQS, NUM_STEPS, EMISSION_DIM), jnp.float32
    )

    def loss_fn(params, batch_emissions):
        lls = jax.vmap(
            lambda e: model.marginal_log_prob(params, e)
        )(batch_emissions)
        return -jnp.sum(lls) / (NUM_SEQS * NUM_STEPS)

    def train_step(params, opt_state, batch_emissions):
        loss, grads = jax.value_and_grad(loss_fn)(params, batch_emissions)
        updates, opt_state = opt.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, loss

    args = (params, opt_state, batch_emissions)
    # Lower through JAX's platform-agnostic path so the Cholesky and triangular
    # solves become native HLO ops. The CPU and ROCm paths instead emit
    # lapack_spotrf_ffi / hipsolver_potrf_ffi custom calls, which neither
    # convert to StableHLO nor replay under multihost_hlo_runner -- this is the
    # "use XLA native ops" workaround the README documents for this category,
    # and it is what the committed module has: native cholesky + triangular-solve,
    # no custom call.
    PLATFORMS = ("tpu",)
    if num_devices == 1:
        lowered = jax.jit(train_step).trace(*args).lower(
            lowering_platforms=PLATFORMS
        )
    else:
        mesh = Mesh(np.array(jax.devices()[:num_devices]), ("fsdp",))
        p_sh = _fsdp_common.fsdp_shardings(params, mesh, num_devices)
        o_sh = _fsdp_common.fsdp_shardings(opt_state, mesh, num_devices)
        repl = NamedSharding(mesh, P())
        lowered = jax.jit(
            train_step,
            in_shardings=(p_sh, o_sh, repl),
            out_shardings=(p_sh, o_sh, repl),
        ).trace(*args).lower(lowering_platforms=PLATFORMS)

    # A module lowered for another platform cannot be compiled here, so write
    # the HLO out directly instead of relying on --xla_dump_to.
    text = lowered.as_text(dialect="hlo")
    # The platform-override lowering emits the Shardy mesh but not the module
    # config's num_partitions, which run_hlo_eval.sh (and the .meta sidecar)
    # read to pick the device count. Add it so the artifact is self-consistent.
    if num_devices > 1 and "num_partitions=" not in text.split("\n", 1)[0]:
        head, rest = text.split("\n", 1)
        text = f"{head}, num_partitions={num_devices}\n{rest}"
    dest = os.path.join(out, "module_0000.jit_train_step.before_optimizations.txt")
    with open(dest, "w") as fh:
        fh.write(text)
    print(f"lgssm_sgd train_step lowered on {num_devices} device(s) -> {out}")
    return _fsdp_common.report(out, num_devices)


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]), sys.argv[2]))
