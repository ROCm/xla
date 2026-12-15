"""Dump the colabfold (AlphaFold2) training-step HLO at 1/2/4/8 devices.

AlphaFold2 has no public training pipeline, so the step here is `jax.grad` over
the same public `apply_fn` the checked-in inference modules were dumped from,
plus an optax Adam update. The backward pass and the optimizer update are the
real thing; only the loss is a surrogate. That is enough for this corpus, which
is compilation-only (see the README's provenance note).

Feature shapes are taken from the checked-in inference module
`science/colabfold/inference/1gpu/module_0200.jit_apply_fn.before_optimizations.txt`
so the training step describes the same network: 50 residues, MSA depth 1
(single-sequence), no templates.

Usage:  python colabfold_train_dump.py <num_devices> <out_dir>

Environment (matching the corpus):

    pip install jax==0.10.2 jaxlib==0.10.2 dm-haiku optax \
        alphafold-colabfold==2.3.29 colabfold_kernels dm-tree ml-collections \
        scipy immutabledict chex biopython pandas
"""

import os
import sys

# Run under `python -I` (the HLO corpus is dumped from third-party model code),
# which drops the script directory from sys.path.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _fsdp_common  # noqa: E402

NUM_RES = 50
NUM_MSA = 1


def batch_spec(jnp):
    """Flat AF2 feature dict, shapes lifted from the committed inference module."""
    f32, s32 = jnp.float32, jnp.int32
    return {
        # Only ever read for its leading (ensemble) dimension, so jit prunes it
        # and it does not appear as an entry parameter.
        "seq_length": ((1,), s32),
        "aatype": ((1, NUM_RES), s32),
        "residue_index": ((1, NUM_RES), s32),
        "seq_mask": ((1, NUM_RES), f32),
        "asym_id": ((1, NUM_RES), s32),
        "target_feat": ((1, NUM_RES, 22), f32),
        "msa_feat": ((1, NUM_MSA, NUM_RES, 49), f32),
        "msa_mask": ((1, NUM_MSA, NUM_RES), f32),
        "extra_msa": ((1, NUM_MSA, NUM_RES), s32),
        "extra_msa_mask": ((1, NUM_MSA, NUM_RES), f32),
        "extra_has_deletion": ((1, NUM_MSA, NUM_RES), f32),
        "extra_deletion_value": ((1, NUM_MSA, NUM_RES), f32),
        "atom37_atom_exists": ((1, NUM_RES, 37), f32),
        "residx_atom37_to_atom14": ((1, NUM_RES, 37), s32),
        "atom14_atom_exists": ((1, NUM_RES, 14), f32),
        "residx_atom14_to_atom37": ((1, NUM_RES, 14), s32),
    }


def main(num_devices: int, out_dir: str) -> int:
    out = _fsdp_common.setup_dump(out_dir, num_devices)

    import haiku as hk
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    from alphafold.model import config as af2_config
    from alphafold.model import modules
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    cfg = af2_config.model_config("model_1_ptm")
    cfg.model.embeddings_and_evoformer.template.enabled = False
    cfg.data.eval.max_msa_clusters = NUM_MSA
    cfg.data.common.max_extra_msa = NUM_MSA
    cfg.model.global_config.deterministic = True

    def forward(batch):
        return modules.AlphaFold(cfg.model)(
            batch,
            is_training=True,
            compute_loss=False,
            ensemble_representations=False,
        )

    net = hk.transform(forward)
    spec = batch_spec(jnp)
    batch = {k: jax.ShapeDtypeStruct(s, d) for k, (s, d) in spec.items()}

    params = jax.eval_shape(
        lambda b: net.init(jax.random.PRNGKey(0), b), batch
    )
    opt = optax.adam(1e-3)
    opt_state = jax.eval_shape(opt.init, params)

    def loss_fn(p, key, b):
        out = net.apply(p, key, b)
        leaves = [v for v in jax.tree_util.tree_leaves(out)
                  if jnp.issubdtype(v.dtype, jnp.floating)]
        return sum(jnp.mean(v.astype(jnp.float32) ** 2) for v in leaves)

    def train_step(params, opt_state, key, batch):
        grads = jax.grad(loss_fn)(params, key, batch)
        updates, opt_state = opt.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state

    key = jax.ShapeDtypeStruct((2,), jnp.uint32)
    if num_devices == 1:
        # The checked-in 1gpu modules carry no Shardy mesh attribute, so lower
        # without a mesh rather than with a 1-element one.
        lowered = jax.jit(train_step).lower(params, opt_state, key, batch)
    else:
        mesh = Mesh(np.array(jax.devices()[:num_devices]), ("fsdp",))
        p_sh = _fsdp_common.fsdp_shardings(params, mesh, num_devices)
        o_sh = _fsdp_common.fsdp_shardings(opt_state, mesh, num_devices)
        repl = NamedSharding(mesh, P())
        b_sh = jax.tree_util.tree_map(lambda _: repl, batch)
        lowered = jax.jit(
            train_step,
            in_shardings=(p_sh, o_sh, repl, b_sh),
            out_shardings=(p_sh, o_sh),
        ).lower(params, opt_state, key, batch)

    lowered.compile()
    print(f"colabfold train_step lowered on {num_devices} device(s) -> {out}")
    return _fsdp_common.report(out, num_devices)


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]), sys.argv[2]))
