"""Dump the dynamax parallel state-estimation HLO at a given device count.

Covers the four `state_space_models/` inference algorithms. In this category
"inference" is state estimation: an associative-scan filter or smoother over a
long sequence.

Shapes come from the checked-in 1-GPU modules:

  hmm_{filter,smoother}_parallel    initial_probs f32[32],
                                    transition_matrix f32[32,32],
                                    log_likelihoods f32[4096,32]
  lgssm_{filter,smoother}_parallel  LGSSM state_dim 16, emission_dim 8,
                                    emissions f32[4096,8]

Multi-device sharding is over **time**, which is the axis the associative scan
runs along and the only one large enough to split; the small model parameters
stay replicated.

Like `ssm_train_dump.py` this lowers through JAX's platform-agnostic path so the
Cholesky and triangular solves stay native HLO ops instead of becoming
`lapack_spotrf_ffi` / `hipsolver_potrf_ffi` custom calls, which neither convert
to StableHLO nor replay. The committed modules carry no custom call either.

Environment:

    pip install jax==0.10.2 jaxlib==0.10.2 dynamax

Usage:  python ssm_infer_dump.py <algorithm> <num_devices> <out_dir>
        algorithm = hmm_filter_parallel | hmm_smoother_parallel
                  | lgssm_filter_parallel | lgssm_smoother_parallel
"""

import os
import re
import sys

# Run under `python -I`, which drops the script directory from sys.path.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _fsdp_common  # noqa: E402

NUM_STATES = 32
NUM_TIMESTEPS = 4096
STATE_DIM = 16
EMISSION_DIM = 8

ALGOS = ("hmm_filter_parallel", "hmm_smoother_parallel",
         "lgssm_filter_parallel", "lgssm_smoother_parallel")


def main(algo: str, num_devices: int, out_dir: str) -> int:
    if algo not in ALGOS:
        print(f"unknown algorithm {algo!r}; known: {list(ALGOS)}")
        return 2
    out = _fsdp_common.setup_dump(out_dir, num_devices)

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    # dynamax's LGSSM parallel code calls jnp.linalg.solve, which lowers to a
    # LuDecomposition custom call that neither converts to StableHLO nor
    # replays. Substitute a Cholesky-based solve, which stays native HLO. This
    # is the "use XLA native ops instead of JAX custom calls" workaround the
    # README documents for this category (and notes changes the workload).
    import jax.scipy.linalg as jsl

    def _native_solve(a, b):
        c = jsl.cho_factor(a + 1e-9 * jnp.eye(a.shape[-1]), lower=True)
        return jsl.cho_solve(c, b)

    def _native_slogdet(a):
        # Cholesky-based: log|A| = 2 * sum(log(diag(L))). jnp.linalg.slogdet
        # is LU-based and emits the LuDecomposition custom call.
        n = a.shape[-1]
        chol = jnp.linalg.cholesky(a + 1e-9 * jnp.eye(n))
        diag = jnp.diagonal(chol, axis1=-2, axis2=-1)
        return jnp.ones(a.shape[:-2]), 2.0 * jnp.sum(jnp.log(jnp.abs(diag)), -1)

    jnp.linalg.solve = _native_solve
    jnp.linalg.slogdet = _native_slogdet

    is_hmm = algo.startswith("hmm")
    want_filter = "filter" in algo

    if is_hmm:
        from dynamax.hidden_markov_model import parallel_inference as hmmp

        fn = hmmp.hmm_filter if want_filter else hmmp.hmm_smoother
        args = (
            jax.ShapeDtypeStruct((NUM_STATES,), jnp.float32),
            jax.ShapeDtypeStruct((NUM_STATES, NUM_STATES), jnp.float32),
            jax.ShapeDtypeStruct((NUM_TIMESTEPS, NUM_STATES), jnp.float32),
        )
        # Only the time series is large enough to split.
        shard_time = (False, False, True)
    else:
        from dynamax.linear_gaussian_ssm import LinearGaussianSSM
        from dynamax.linear_gaussian_ssm import parallel_inference as lgp

        fn = lgp.lgssm_filter if want_filter else lgp.lgssm_smoother
        model = LinearGaussianSSM(STATE_DIM, EMISSION_DIM)
        init_params, _ = model.initialize(jax.random.PRNGKey(0))
        params = jax.tree_util.tree_map(
            lambda x: jax.ShapeDtypeStruct(jnp.shape(x), jnp.float32),
            init_params,
        )
        emissions = jax.ShapeDtypeStruct(
            (NUM_TIMESTEPS, EMISSION_DIM), jnp.float32
        )
        args = (params, emissions)
        shard_time = (False, True)

    PLATFORMS = ("tpu",)
    if num_devices == 1:
        lowered = jax.jit(fn).trace(*args).lower(lowering_platforms=PLATFORMS)
    else:
        mesh = Mesh(np.array(jax.devices()[:num_devices]), ("fsdp",))
        repl = NamedSharding(mesh, P())
        time_sh = NamedSharding(mesh, P("fsdp"))
        in_sh = tuple(
            jax.tree_util.tree_map(lambda _: time_sh if t else repl, a)
            if not isinstance(a, jax.ShapeDtypeStruct)
            else (time_sh if t else repl)
            for a, t in zip(args, shard_time)
        )
        lowered = (jax.jit(fn, in_shardings=in_sh)
                   .trace(*args).lower(lowering_platforms=PLATFORMS))

    text = lowered.as_text(dialect="hlo")
    # The platform-override lowering emits the mesh but not the module config's
    # num_partitions, which run_hlo_eval.sh and the .meta sidecar read.
    if num_devices > 1 and "num_partitions=" not in text.split("\n", 1)[0]:
        head, rest = text.split("\n", 1)
        text = f"{head}, num_partitions={num_devices}\n{rest}"
    # dynamax's function is named e.g. hmm_filter, but the committed modules
    # are jit_hmm_filter_parallel; rename so the leaf's CSV column matches.
    text = re.sub(r"^HloModule \S+?,", f"HloModule jit_{algo},", text, count=1)

    dest = os.path.join(out, f"module_0000.jit_{algo}.before_optimizations.txt")
    with open(dest, "w") as fh:
        fh.write(text)
    print(f"{algo} lowered on {num_devices} device(s) -> {out}")
    return _fsdp_common.report(out, num_devices)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], int(sys.argv[2]), sys.argv[3]))
