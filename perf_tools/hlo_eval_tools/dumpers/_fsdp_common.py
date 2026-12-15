"""Shared helpers for the `science/` training-HLO dumpers.

`setup_dump()` must run before anything imports jax: XLA reads `XLA_FLAGS` once,
at backend initialisation, so setting it later silently produces no dump.
"""

import os
import pathlib
import re
import shutil


def setup_dump(out_dir: str, num_devices: int) -> str:
    """Point XLA at `out_dir` and give JAX `num_devices` host devices."""
    out = str(pathlib.Path(out_dir).absolute())
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out, exist_ok=True)
    # A cached executable skips compilation, and with it the dump.
    os.environ["JAX_ENABLE_COMPILATION_CACHE"] = "false"
    flags = [f"--xla_dump_to={out}", "--xla_dump_hlo_as_text"]
    if num_devices > 1:
        flags.append(f"--xla_force_host_platform_device_count={num_devices}")
    os.environ["XLA_FLAGS"] = " ".join(flags)
    return out


def fsdp_shardings(tree, mesh, num_devices):
    """Shard each leaf's first `num_devices`-divisible axis over `fsdp`.

    Matches the sharding style of the checked-in multi-GPU inference modules,
    where `f32[128,128]` lands on `{devices=[8,1]}` and `f32[3,128]` — whose
    leading axis will not divide — falls through to `{devices=[1,8]}`.
    """
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P

    def spec(leaf):
        if num_devices == 1:
            return None
        for axis, dim in enumerate(leaf.shape):
            if dim % num_devices == 0:
                return NamedSharding(
                    mesh, P(*([None] * axis), "fsdp", *([None] * (len(leaf.shape) - axis - 1)))
                )
        return NamedSharding(mesh, P())

    return jax.tree_util.tree_map(spec, tree)


def report(out_dir: str, expect_partitions: int) -> int:
    """Print what landed in `out_dir` and check it against the device count."""
    files = sorted(pathlib.Path(out_dir).glob("*before_optimizations.txt"))
    if not files:
        print(f"  !! no before_optimizations dump in {out_dir}")
        return 1
    rc = 0
    for f in files:
        head = f.open().readline()
        parts = re.findall(r"num_partitions=(\d+)", head)
        got = int(parts[0]) if parts else 1
        mesh = re.findall(r'xla\.sdy\.meshes=\{[^}]*\}', head)
        custom = sorted(set(re.findall(r'custom_call_target="([^"]*)"', f.read_text())))
        bad = [c for c in custom if not c.startswith("xla.sdy.")]
        print(f"  {f.name}")
        print(f"    num_partitions={got} (want {expect_partitions})  mesh={mesh[0][:60] if mesh else '(none)'}")
        if bad:
            print(f"    !! non-Shardy custom calls: {bad}")
            rc = 1
        if got != expect_partitions:
            print("    !! partition count mismatch")
            rc = 1
    return rc
