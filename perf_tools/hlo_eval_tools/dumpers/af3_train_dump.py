"""Dump the alphafold3 training-step HLO at 1/2/4/8 devices.

AlphaFold3 is released inference-only, so the step here is `jax.grad` over the
public network plus an optax Adam update. The backward pass and the optimizer
update are the real thing; only the loss is a surrogate. That is enough for this
corpus, which is compilation-only (see the README's provenance note).

What is differentiated follows AF3 training rather than `Model.__call__`:
the Evoformer trunk, then the diffusion head run **once** at a single noise
level, plus the distogram and confidence heads. `Model.__call__` instead runs
`diffusion_head.sample()`, a multi-step sampler; differentiating through that
would blow the graph up for no benefit, and it is not what training does.

Feature shapes are taken from the checked-in inference module
`science/alphafold3/inference/8gpu/module_0052.jit_apply_fn.before_optimizations.txt`
so the training step describes the same network: 150 tokens, 24 dense atoms,
MSA depth 16384, 4 templates.

Usage:  python af3_train_dump.py <num_devices> <out_dir>

Environment (matching the corpus, and what AlphaFold3 v3.0.5 itself pins):

    pip install jax==0.10.2 jaxlib==0.10.2 dm-haiku==0.0.17 optax
    git clone --branch v3.0.5 https://github.com/google-deepmind/alphafold3
    pip install ./alphafold3 && build_data   # build_data generates the CCD

Lowering runs on the CPU backend, which needs no GPU and forces AlphaFold3's
`tokamax` kernels onto their XLA fallbacks. tokamax logs a "Not supported on
cpu" traceback per kernel as it falls back; that is expected, not a failure.
"""

import os
import sys

# Run under `python -I` (the HLO corpus is dumped from third-party model code),
# which drops the script directory from sys.path.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _fsdp_common  # noqa: E402

NUM_TOKENS = 150
NUM_ATOMS = 24
NUM_MSA = 16384
NUM_TEMPLATES = 4
NUM_QUERIES = 113

GATHER_PREFIXES = (
    "queries_to_keys",
    "queries_to_token_atoms",
    "token_atoms_to_queries",
    "token_atoms_to_pseudo_beta",
    "token_atoms_to_polymer_ligand_bonds",
    "tokens_to_queries",
    "tokens_to_keys",
    "tokens_to_polymer_ligand_bonds",
    "tokens_to_ligand_ligand_bonds",
)


def batch_spec(jnp):
    """Flat AF3 BatchDict, shapes lifted from the committed inference module."""
    f32, s32, s8, b1 = jnp.float32, jnp.int32, jnp.int8, jnp.bool_
    t, a, m, tp, q = NUM_TOKENS, NUM_ATOMS, NUM_MSA, NUM_TEMPLATES, NUM_QUERIES
    spec = {
        # Read only for shape/metadata, so jit prunes these and they do not
        # appear as entry parameters (the committed inference module has none
        # of them either).
        "seq_length": ((), s32),
        "num_alignments": ((), s32),
        "residue_center_index": ((t,), s32),
        "frames_mask": ((t,), b1),
        "is_protein": ((t,), b1),
        "is_dna": ((t,), b1),
        "is_rna": ((t,), b1),
        "is_ligand": ((t,), b1),
        "is_water": ((t,), b1),
        "is_nonstandard_polymer_chain": ((t,), b1),
        "aatype": ((t,), s32),
        "asym_id": ((t,), s32),
        "entity_id": ((t,), s32),
        "sym_id": ((t,), s32),
        "residue_index": ((t,), s32),
        "token_index": ((t,), s32),
        "seq_mask": ((t,), b1),
        "deletion_mean": ((t,), f32),
        "profile": ((t, 31), f32),
        "msa": ((m, t), s8),
        "msa_mask": ((m, t), b1),
        "deletion_matrix": ((m, t), s8),
        "pred_dense_atom_mask": ((t, a), b1),
        "ref_pos": ((t, a, 3), f32),
        "ref_mask": ((t, a), b1),
        "ref_element": ((t, a), s32),
        "ref_charge": ((t, a), f32),
        "ref_atom_name_chars": ((t, a, 4), s32),
        "ref_space_uid": ((t, a), s32),
        "template_aatype": ((tp, t), s32),
        "template_atom_positions": ((tp, t, a, 3), f32),
        "template_atom_mask": ((tp, t, a), b1),
        "queries_to_keys:gather_idxs": ((q, 128), s32),
        "queries_to_keys:gather_mask": ((q, 128), b1),
        "queries_to_token_atoms:gather_idxs": ((t, a), s32),
        "queries_to_token_atoms:gather_mask": ((t, a), b1),
        "tokens_to_keys:gather_idxs": ((q, 128), s32),
        "tokens_to_keys:gather_mask": ((q, 128), b1),
        "tokens_to_queries:gather_idxs": ((q, 32), s32),
        "tokens_to_queries:gather_mask": ((q, 32), b1),
        "token_atoms_to_queries:gather_idxs": ((q, 32), s32),
        "token_atoms_to_queries:gather_mask": ((q, 32), b1),
        "token_atoms_to_pseudo_beta:gather_idxs": ((t,), s32),
        "token_atoms_to_pseudo_beta:gather_mask": ((t,), b1),
        "tokens_to_polymer_ligand_bonds:gather_idxs": ((t, 2), s32),
        "tokens_to_polymer_ligand_bonds:gather_mask": ((t, 2), b1),
        "token_atoms_to_polymer_ligand_bonds:gather_idxs": ((t, 2), s32),
        "token_atoms_to_polymer_ligand_bonds:gather_mask": ((t, 2), b1),
        "tokens_to_ligand_ligand_bonds:gather_idxs": ((1500, 2), s32),
        "tokens_to_ligand_ligand_bonds:gather_mask": ((1500, 2), b1),
    }
    # Every GatherInfo also carries the shape of the array it gathers from.
    # `atom_layout.convert` only checks this against the number of gathered
    # axes (the value comparison is skipped for traced arrays), so the rank is
    # what has to be right: `tokens_to_queries` is the one gather applied to a
    # single axis. These are read for `.size` alone, so jit prunes them.
    for prefix in GATHER_PREFIXES:
        rank = 1 if prefix == "tokens_to_queries" else 2
        spec[f"{prefix}:input_shape"] = ((rank,), s32)
    return spec


def main(num_devices: int, out_dir: str) -> int:
    out = _fsdp_common.setup_dump(out_dir, num_devices)

    import haiku as hk
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    from alphafold3.model import feat_batch, model
    from alphafold3.model.network import (
        confidence_head,
        diffusion_head,
        distogram_head,
    )
    from alphafold3.model.network import evoformer as evoformer_network
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    cfg = model.Model.Config()
    # 'triton' is the default and would emit kernel custom calls that neither
    # convert to StableHLO nor replay under multihost_hlo_runner. The committed
    # inference modules carry no such call.
    cfg.global_config.flash_attention_implementation = "xla"
    gc = cfg.global_config

    def forward(b, positions_noisy, noise_level, key):
        batch = feat_batch.Batch.from_data_dict(b)
        emb_mod = evoformer_network.Evoformer(cfg.evoformer, gc)
        target_feat = model.create_target_feat_embedding(
            batch=batch, config=emb_mod.config, global_config=gc
        )
        num_res = batch.num_res
        prev = {
            "pair": jnp.zeros(
                [num_res, num_res, cfg.evoformer.pair_channel], dtype=jnp.float32
            ),
            "single": jnp.zeros(
                [num_res, cfg.evoformer.seq_channel], dtype=jnp.float32
            ),
            "target_feat": target_feat,
        }
        # One trunk pass: AF3 training recycles without carrying gradients, so
        # the differentiated graph is a single pass.
        embeddings = emb_mod(
            batch=batch, prev=prev, target_feat=target_feat, key=key
        )
        embeddings["pair"] = embeddings["pair"].astype(jnp.float32)
        embeddings["single"] = embeddings["single"].astype(jnp.float32)

        denoised = diffusion_head.DiffusionHead(cfg.heads.diffusion, gc)(
            positions_noisy=positions_noisy,
            noise_level=noise_level,
            batch=batch,
            embeddings=embeddings,
            use_conditioning=True,
        )
        distogram = distogram_head.DistogramHead(cfg.heads.distogram, gc)(
            batch, embeddings
        )
        conf = confidence_head.ConfidenceHead(cfg.heads.confidence, gc)(
            dense_atom_positions=denoised,
            embeddings=embeddings,
            seq_mask=batch.token_features.mask,
            token_atoms_to_pseudo_beta=batch.pseudo_beta_info.token_atoms_to_pseudo_beta,
            asym_id=batch.token_features.asym_id,
        )
        return {"denoised": denoised, "distogram": distogram, "confidence": conf}

    net = hk.transform(forward)
    b = {k: jax.ShapeDtypeStruct(s, d) for k, (s, d) in batch_spec(jnp).items()}
    pos = jax.ShapeDtypeStruct((NUM_TOKENS, NUM_ATOMS, 3), jnp.float32)
    noise = jax.ShapeDtypeStruct((1,), jnp.float32)
    key = jax.ShapeDtypeStruct((2,), jnp.uint32)

    params = jax.eval_shape(
        lambda *a: net.init(jax.random.PRNGKey(0), *a), b, pos, noise, key
    )
    opt = optax.adam(1e-3)
    opt_state = jax.eval_shape(opt.init, params)

    def loss_fn(p, key, b, pos, noise):
        out = net.apply(p, key, b, pos, noise, key)
        leaves = [
            v
            for v in jax.tree_util.tree_leaves(out)
            if jnp.issubdtype(v.dtype, jnp.floating)
        ]
        return sum(jnp.mean(v.astype(jnp.float32) ** 2) for v in leaves)

    def train_step(params, opt_state, key, b, pos, noise):
        grads = jax.grad(loss_fn)(params, key, b, pos, noise)
        updates, opt_state = opt.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state

    args = (params, opt_state, key, b, pos, noise)
    if num_devices == 1:
        # The checked-in 1gpu modules carry no Shardy mesh attribute, so lower
        # without a mesh rather than with a 1-element one.
        lowered = jax.jit(train_step).lower(*args)
    else:
        mesh = Mesh(np.array(jax.devices()[:num_devices]), ("fsdp",))
        p_sh = _fsdp_common.fsdp_shardings(params, mesh, num_devices)
        o_sh = _fsdp_common.fsdp_shardings(opt_state, mesh, num_devices)
        repl = NamedSharding(mesh, P())
        b_sh = jax.tree_util.tree_map(lambda _: repl, b)
        lowered = jax.jit(
            train_step,
            in_shardings=(p_sh, o_sh, repl, b_sh, repl, repl),
            out_shardings=(p_sh, o_sh),
        ).lower(*args)

    lowered.compile()
    print(f"alphafold3 train_step lowered on {num_devices} device(s) -> {out}")
    return _fsdp_common.report(out, num_devices)


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]), sys.argv[2]))
