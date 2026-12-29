# ROCm/XLA Dev Infrastructure Branch
This is the `rocm-dev-infra` branch — the default branch of the [`ROCm/xla`](https://github.com/ROCm/xla) fork of [`openxla/xla`](https://github.com/openxla/xla).
It hosts GitHub Actions workflows, CI/CD infrastructure, Debug and Performance Tools, the JAX Scaling Book for AMD GPUs, and serves as a central index for all ROCm JAX/XLA release branches.

The **`main`** branch is an exact mirror of `openxla/xla:main` and should never
contain fork-specific commits. This separation ensures the `merge-upstream` API
(fast-forward only) continues to work for automatic syncing.

## Table of Contents

- [XLA Branches for JAX](#xla-branches-for-jax)
- [Recommended Docker Image && Build Instructions](#recommended-docker-image--build-instructions)
  - [Using RBE for Local Development (AMD Internal Network)](#using-rbe-for-local-development-amd-internal-network)
- [OpenXLA Upstream PR Status](#openxla-upstream-pr-status)
- [OpenXLA Upstream CI Checks](#openxla-upstream-ci-checks)
- [Dev Tools](#dev-tools)
- [Debug Tools](#debug-tools)
- [Performance Tools](#performance-tools)
- [Scaling Book](#scaling-book)
- [Dashboards](#dashboards)
- [Workflows](#workflows)
  - [Responding to `@claude` Mentions (Any Issue or PR)](#responding-to-claude-mentions-any-issue-or-pr)

## XLA Branches for JAX

For supported ROCm versions and GFX targets per release, see the [AMD ROCm compatibility matrix](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html).

| JAX Release | XLA Branch | JAX Branch |
|-------------|------------|------------|
| jax-ml/jax:main | [`openxla/xla:main`](https://github.com/openxla/xla) | [`jax-ml/jax:main`](https://github.com/jax-ml/jax) |
| jax-v0.12.2 (rocm-pjrt-plugin) | [`rocm-jaxlib-v0.12.2`](https://github.com/ROCm/xla/tree/rocm-jaxlib-v0.12.2) | [`rocm-jaxlib-v0.12.2`](https://github.com/ROCm/jax/tree/rocm-jaxlib-v0.12.2) |
| jax-v0.12.1 (rocm-pjrt-plugin) | [`rocm-jaxlib-v0.12.1`](https://github.com/ROCm/xla/tree/rocm-jaxlib-v0.12.1) | [`rocm-jaxlib-v0.12.1`](https://github.com/ROCm/jax/tree/rocm-jaxlib-v0.12.1) |
| jax-v0.12.0 (rocm-pjrt-plugin) | [`rocm-jaxlib-v0.12.0`](https://github.com/ROCm/xla/tree/rocm-jaxlib-v0.12.0) | [`rocm-jaxlib-v0.12.0`](https://github.com/ROCm/jax/tree/rocm-jaxlib-v0.12.0) |
| jax-v0.11.2 (rocm-pjrt-plugin) | [`rocm-jaxlib-v0.11.2`](https://github.com/ROCm/xla/tree/rocm-jaxlib-v0.11.2) | [`rocm-jaxlib-v0.11.2`](https://github.com/ROCm/jax/tree/rocm-jaxlib-v0.11.2) |
<details>

<summary>Preceding released branches</summary>

| JAX Release | XLA Branch | JAX Branch |
|-------------|------------|------------|
| jax-v0.11.1 (rocm-pjrt-plugin) | [`rocm-jaxlib-v0.11.1`](https://github.com/ROCm/xla/tree/rocm-jaxlib-v0.11.1) | [`rocm-jaxlib-v0.11.1`](https://github.com/ROCm/jax/tree/rocm-jaxlib-v0.11.1) |
| jax-v0.11.0 (rocm-pjrt-plugin) | [`rocm-jaxlib-v0.11.0`](https://github.com/ROCm/xla/tree/rocm-jaxlib-v0.11.0) | [`rocm-jaxlib-v0.11.0`](https://github.com/ROCm/jax/tree/rocm-jaxlib-v0.11.0) |
| jax-v0.10.2 (rocm-pjrt-plugin) | [`rocm-jaxlib-v0.10.2`](https://github.com/ROCm/xla/tree/rocm-jaxlib-v0.10.2) | [`rocm-jaxlib-v0.10.2`](https://github.com/ROCm/jax/tree/rocm-jaxlib-v0.10.2) |
| jax-v0.10.1 (rocm-pjrt-plugin) | [`rocm-jaxlib-v0.10.1`](https://github.com/ROCm/xla/tree/rocm-jaxlib-v0.10.1) | [`rocm-jaxlib-v0.10.1`](https://github.com/ROCm/jax/tree/rocm-jaxlib-v0.10.1) |
| jax-v0.10.0 (rocm-pjrt-plugin) | [`rocm-jaxlib-v0.10.0`](https://github.com/ROCm/xla/tree/rocm-jaxlib-v0.10.0) | [`rocm-jaxlib-v0.10.0`](https://github.com/ROCm/jax/tree/rocm-jaxlib-v0.10.0) |
| jax-v0.9.2 (rocm-pjrt-plugin) | [`rocm-jaxlib-v0.9.2`](https://github.com/ROCm/xla/tree/rocm-jaxlib-v0.9.2) | [`rocm-jaxlib-v0.9.2`](https://github.com/ROCm/jax/tree/rocm-jaxlib-v0.9.2) |
| jax-v0.9.1 (rocm-pjrt-plugin) | [`rocm-jaxlib-v0.9.1`](https://github.com/ROCm/xla/tree/rocm-jaxlib-v0.9.1) | [`rocm-jaxlib-v0.9.1`](https://github.com/ROCm/jax/tree/rocm-jaxlib-v0.9.1) |
| jax-v0.9.0 (rocm-pjrt-plugin) | [`rocm-jaxlib-v0.9.0`](https://github.com/ROCm/xla/tree/rocm-jaxlib-v0.9.0) | [`rocm-jaxlib-v0.9.0`](https://github.com/ROCm/jax/tree/rocm-jaxlib-v0.9.0) |
| jax-v0.8.2 (rocm-pjrt-plugin) | [`rocm-jaxlib-v0.8.2`](https://github.com/ROCm/xla/tree/rocm-jaxlib-v0.8.2) | [`rocm-jaxlib-v0.8.2`](https://github.com/ROCm/jax/tree/rocm-jaxlib-v0.8.2) |
| jax-v0.8.0 (rocm-pjrt-plugin) | [`rocm-jaxlib-v0.8.0`](https://github.com/ROCm/xla/tree/rocm-jaxlib-v0.8.0) | [`rocm-jaxlib-v0.8.0`](https://github.com/ROCm/jax/tree/rocm-jaxlib-v0.8.0) |
| jax-v0.7.x (rocm-pjrt-plugin) | [`rocm-jaxlib-v0.7.1`](https://github.com/ROCm/xla/tree/rocm-jaxlib-v0.7.1) | [`rocm-jaxlib-v0.7.1`](https://github.com/ROCm/jax/tree/rocm-jaxlib-v0.7.1) |
| jax-v0.6.x (rocm-pjrt-plugin) | [`rocm-jaxlib-v0.6.0`](https://github.com/ROCm/xla/tree/rocm-jaxlib-v0.6.0) | [`rocm-jaxlib-v0.6.0`](https://github.com/ROCm/jax/tree/rocm-jaxlib-v0.6.0) and [`rocm-jaxlib-v0.6.2`](https://github.com/ROCm/jax/tree/rocm-jaxlib-v0.6.2) |
| jax-v0.5.0 | [`rocm-jaxlib-v0.5.0`](https://github.com/ROCm/xla/tree/rocm-jaxlib-v0.5.0) | [`rocm-jaxlib-v0.5.0`](https://github.com/ROCm/jax/tree/rocm-jaxlib-v0.5.0) |
| jax-v0.4.35 | [`rocm-jaxlib-v0.4.35-qa`](https://github.com/ROCm/xla/tree/rocm-jaxlib-v0.4.35-qa) | [`rocm-jaxlib-v0.4.35-qa`](https://github.com/ROCm/jax/tree/rocm-jaxlib-v0.4.35-qa) |
| jax-v0.4.31 | [`rocm-jaxlib-v0.4.31-qa`](https://github.com/ROCm/xla/tree/rocm-jaxlib-v0.4.31-qa) | [`rocm-jaxlib-v0.4.31-qa`](https://github.com/ROCm/jax/tree/rocm-jaxlib-v0.4.31-qa) |
| jax-v0.4.30 | [`rocm-jaxlib-v0.4.30-qa`](https://github.com/ROCm/xla/tree/rocm-jaxlib-v0.4.30-qa) | [`rocm-jaxlib-v0.4.30-qa`](https://github.com/ROCm/jax/tree/rocm-jaxlib-v0.4.30-qa) |
| jax-v0.4.28 | [`rocm-jaxlib-v0.4.28-qa`](https://github.com/ROCm/xla/tree/rocm-jaxlib-v0.4.28-qa) | [`rocm-jaxlib-v0.4.28-qa`](https://github.com/ROCm/jax/tree/rocm-jaxlib-v0.4.28-qa) |

</details>


## Recommended Docker Image && Build Instructions

Use the same ROCm-less build container as CI for reproducible local builds and CI parity:

```bash
docker pull ghcr.io/rocm/jax-build-ubu24.rocmless@sha256:68854ed30b800d3e8c390f6e651721e2bead58830da1c59e1b828354eb8f077f
```

- This is the digest pinned in the `rocm-config` job of the `main` CI workflows; the image's `latest` tag is a newer build that CI does not use.
- The image is **Ubuntu 24.04 with Python 3.12, Bazel (via Bazelisk), and the build [dependencies](https://github.com/ROCm/rocm-jax/blob/c6bf97612668a95bb264e16e0e8423ec9ecc31f6/docker/Dockerfile.rocmless)** needed by JAX and XLA, but it has **no ROCm install** (no `/opt/rocm`).
   - Instead, Bazel downloads a [TheRock](https://github.com/ROCm/TheRock) ROCm tarball and builds against it with the hermetic Clang toolchain, so neither a system ROCm nor a system Clang is required.
- Mount your local `jax` and `xla` source checkouts into the container (e.g. as `/tf/jax` and `/tf/xla`), and pass `--device=/dev/kfd --device=/dev/dri --group-add video` to `docker run` so tests can see the GPU, before running the build commands below.

Bazel picks the TheRock tarball from these flags, which the `main` CI jobs all pass:

```bash
--repo_env=ROCM_PATH=
--repo_env=ROCM_DISTRO_URL=https://stable.repo.amd.com/rocm/core/tarball/therock-dist-linux-multiarch-10.0.0.tar.gz
--repo_env=ROCM_DISTRO_HASH=1c5e807875d26a2470ecc7323daa5b5b9009208a55c3290ac255a909cde15fc6
```

- **Keep `ROCM_PATH` empty, and don't pass `--rocm_path` to `build/build.py`.** A non-empty `ROCM_PATH` takes priority over `ROCM_DISTRO_URL`, so Bazel would use a local ROCm install instead of the tarball.
- TheRock 10.0.0 is also XLA's default hermetic ROCm (`rocm_latest_multiarch` in [`third_party/gpus/rocm/rocm_redist.bzl`](https://github.com/openxla/xla/blob/main/third_party/gpus/rocm/rocm_redist.bzl)); the two `ROCM_DISTRO_*` flags pin it explicitly.

### Building `jax-ml/jax:main` against `openxla/xla:main`

Inside the [recommended rocmless container](#recommended-docker-image--build-instructions), with the JAX repo mounted at `/tf/jax` and the XLA repo mounted at `/tf/xla`:

```bash
cd /tf/jax

# Remove any pre-existing JAX/jaxlib installs first, in case a mixed-up
# jaxlib is present that would otherwise shadow the freshly built wheels.
python3 -m pip uninstall jax jaxlib jax-rocm10-pjrt jax-rocm10-plugin jax-rocm7-pjrt jax-rocm7-plugin -y
rm -rf dist/*

python build/build.py build \
  --wheels=jax,jaxlib,jax-rocm-plugin,jax-rocm-pjrt \
  --rocm_amdgpu_targets=gfx950 \
  --rocm_version=10 \
  --bazel_options=--override_module=xla=/tf/xla \
  --bazel_options=--config=rocm_clang_hermetic \
  --bazel_options=--repo_env=ROCM_PATH= \
  --bazel_options=--repo_env=ROCM_DISTRO_URL=https://stable.repo.amd.com/rocm/core/tarball/therock-dist-linux-multiarch-10.0.0.tar.gz \
  --bazel_options=--repo_env=ROCM_DISTRO_HASH=1c5e807875d26a2470ecc7323daa5b5b9009208a55c3290ac255a909cde15fc6 \
  --bazel_options=--repo_env=TF_ROCM_AMDGPU_TARGETS=gfx950 \
  --bazel_startup_options="--bazelrc=build/rocm/rocm.bazelrc"

pip install dist/*.whl

# The rocmless image has no ROCm runtime, so point the loader at the TheRock
# libraries Bazel extracted during the build.
ROCM_DIST="$(bazel --bazelrc=build/rocm/rocm.bazelrc info output_base)/external/xla++rocm_configure_ext+local_config_rocm/rocm/rocm_dist"
export LD_LIBRARY_PATH="${ROCM_DIST}/lib:${ROCM_DIST}/lib/rocm_sysdeps/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

# Run outside /tf/jax so Python imports the installed wheels, not the source tree.
cd /tmp && python3 -c "import jax; print(jax.devices())"
```

Notes:

- **Use `--override_module=xla=/tf/xla`, NOT `--override_repository=xla=...`.** [Current JAX builds run under **bzlmod**](https://github.com/jax-ml/jax/pull/40053) (`.bazelrc` sets `--enable_bzlmod --noenable_workspace`), where XLA is a Bazel *module* whose canonical repo name is **`xla+`** (note the trailing `+`). The legacy `--override_repository=xla=...` targets a repo literally named `xla`, which does not exist under bzlmod, so it is **silently ignored** — Bazel then builds XLA from the bzlmod-pinned commit and your local checkout is never compiled.
- The example builds for `gfx950`, the architecture CI builds and tests on. Adjust `--rocm_amdgpu_targets` and `--repo_env=TF_ROCM_AMDGPU_TARGETS` to match your hardware (e.g. `gfx90a`, `gfx942`, `gfx950`, `gfx1100`), keeping both the same.
    - Multiple targets can be passed comma-separated. `--rocm_amdgpu_targets` alone does not reach Bazel's ROCm setup, because `build/rocm/rocm.bazelrc` sets `TF_ROCM_AMDGPU_TARGETS` to 27 architectures with `--repo_env`, which makes the build much slower and the wheels much larger.
- The `--wheels=jax,jaxlib,jax-rocm-plugin,jax-rocm-pjrt` list produces all four required wheels in `dist/`; `pip install dist/*.whl` installs the matching set. Built against TheRock 10.0.0, the ROCm wheels are named `jax_rocm10_plugin` and `jax_rocm10_pjrt`.
- The last command should print `[RocmDevice(id=0), ...]`. Without the `LD_LIBRARY_PATH` step, JAX prints a plugin error (`librocprofiler-sdk.so.1: cannot open shared object file`) and falls back to `[CpuDevice(id=0)]`. Set `LD_LIBRARY_PATH` again in every new shell, and rebuild after a `bazel clean --expunge`, which deletes the extracted libraries.

### Building JAX/XLA (jaxlib+plugin+pjrt) with debug symbols

To build the jaxlib, ROCm plugin, and PJRT wheels with debug symbols, add JAX's `debug_symbols` config to the `build/build.py` command above:

```bash
--bazel_options=--config=debug_symbols
```

To debug only the PJRT plugin (`xla_rocm_plugin.so`) on top of an installed regular build, pass `--wheels=jax-rocm-pjrt` instead of the full list, then reinstall that wheel with `--force-reinstall`, since its version doesn't change:

```bash
pip install --force-reinstall dist/jax_rocm10_pjrt-*.whl
```

Notes:

- `debug_symbols` is defined in JAX's [`.bazelrc`](https://github.com/jax-ml/jax/blob/main/.bazelrc). It keeps the optimized `-c opt` build, compiles the files under `xla/pjrt` and `xla/python` with `-g3`, and passes `--strip=never`. Most of those files end up in jaxlib and the PJRT plugin. The ROCm plugin wheel is mostly JAX's own GPU kernels under `jaxlib/gpu`, which the pattern doesn't cover, so it gets little debug info by default. [jax-ml/jax#42612](https://github.com/jax-ml/jax/pull/42612) adds the same option to the nightly and continuous workflows, to build debug-symbol variants of the ROCm plugin and PJRT wheels.
- Everything else, such as XLA's GPU compiler and runtime under `xla/service/gpu` and `xla/backends/gpu`, and JAX's own C++ under `jaxlib/`, still shows only function names. To get file and line numbers there too, add another `--per_file_copt` with the directories you need, quoted because of the `|`:

  ```bash
  '--bazel_options=--per_file_copt=xla/backends/gpu|xla/service/gpu|xla/stream_executor|jaxlib/@-g'
  ```

  Each directory makes the build slower and the wheels larger, so this example uses `-g`, which leaves out the macro information that `-g3` adds.
- To check the PJRT plugin, run `file` on it. A debug build reports `with debug_info, not stripped`, while a regular build reports only `not stripped`:

  ```bash
  cd /tmp && file "$(python3 -c "import pathlib, jax_plugins.xla_rocm10 as p; print(pathlib.Path(p.__file__).with_name('xla_rocm_plugin.so'))")"
  ```

- The rocmless image has no `gdb`, but the TheRock tarball ships `rocgdb`, ROCm's GDB-based debugger, and Bazel extracts it with the rest of ROCm. Run your program under `"${ROCM_DIST}/bin/rocgdb" --args python3 ...`, with `ROCM_DIST` set as in the build commands above. Where ROCm is installed under `/opt/rocm`, use `/opt/rocm/bin/rocgdb`.

To use these wheels in production, follow the [debug-symbols tutorial](debug_tools/README.md#1-tutorial-debug-symbols-for-production-jaxxlatfxse-builds). It starts from this build, adds a build ID, splits the debug info out so you can ship stripped wheels, and shows how to collect core dumps and analyze them with `rocgdb`. It also covers TF and XSE builds.


<details>
<summary><strong>Building the <code>rocm-jaxlib-v0.8.x</code> / <code>rocm-jaxlib-v0.9.x</code> release branches</strong></summary>

For the **0.8.x** and **0.9.x** JAX releases (rows in the [XLA Branches for JAX](#xla-branches-for-jax) table above), the wheel build is driven by the [`ROCm/rocm-jax`](https://github.com/ROCm/rocm-jax/tree/rocm-jax-infra) repository on its `rocm-jax-infra` branch — **not** by `build/build.py` in `ROCm/jax` directly. This is the legacy `stack.py` / `build/ci_build` path that pairs the matching `rocm-jaxlib-v0.8.x` / `rocm-jaxlib-v0.9.x` branches of `ROCm/xla` and `ROCm/jax`.

| JAX Version | Repo used for building | Builds `jaxlib` wheel? |
|-------------|------------------------|------------------------|
| 0.8.x       | [`ROCm/rocm-jax`](https://github.com/ROCm/rocm-jax/tree/rocm-jax-infra) | Yes |
| 0.9.x       | [`ROCm/rocm-jax`](https://github.com/ROCm/rocm-jax/tree/rocm-jax-infra) | Yes |
| 0.10.x and newer | [`ROCm/jax`](https://github.com/ROCm/jax) (artifact workflow / `build/build.py`) | No (only when `jaxlib` changes) |

Starting with **JAX 0.10.0**, wheel builds move to the `ROCm/jax` fork's artifact workflow (`ci/build_rocm_artifacts.sh` → `build/build.py`); the `stack.py` entrypoint in `rocm-jax` is deprecated and the `rocm-jax-infra` branch is retained only for Dockerfiles and image-build infrastructure.

To build a 0.8.x / 0.9.x wheel set, follow the build and CI scripts in the `rocm-jax-infra` branch of `ROCm/rocm-jax`, pointing them at the corresponding `rocm-jaxlib-v0.8.x` / `rocm-jaxlib-v0.9.x` branches of this repository ([`ROCm/xla`](https://github.com/ROCm/xla)) and [`ROCm/jax`](https://github.com/ROCm/jax). For `main` and the 0.11.x+ branches, use the `build/build.py` invocation shown in the previous section instead. The 0.10.x branches' XLA predates TheRock tarball support (`ROCM_DISTRO_URL`), so build those in the ROCm 7.2.4 image (`ghcr.io/rocm/jax-ubu22.rocm7.2.4`) with the same command, replacing the three `--repo_env=ROCM_*` options with `--rocm_path=/opt/rocm` and using `--rocm_version=7`.

</details>

### Using RBE for Local Development (AMD Internal Network)

AMD-internal developers (on the AMD corporate network) can build and test against the Buildbarn (`bb-rbe.amd.com`) RBE cluster instead of building locally, by adding one of the `rocm_rbe_*` configs from [`build_tools/rocm/rocm_xla.bazelrc`](https://github.com/openxla/xla/blob/main/build_tools/rocm/rocm_xla.bazelrc) to a Bazel invocation (e.g. `--bazelrc=build_tools/rocm/rocm_xla.bazelrc --config=rocm_rbe_internal`). All of these reach the Buildbarn cluster, which is only reachable from the AMD internal network — they do not work from elsewhere:

| Config | Auth | Requires |
|--------|------|----------|
| `rocm_rbe_dev` | mTLS client certs | Local cert/key files at `/data/bb-rbe-client.crt` / `/data/bb-rbe-client.key` |
| `rocm_rbe_internal` | Short-lived JWS bearer tokens, minted on demand by an internal token service and forwarded by a Bazel credential helper ([`build_tools/rocm/bb_rbe_credential_helper.py`](https://github.com/openxla/xla/blob/main/build_tools/rocm/bb_rbe_credential_helper.py)) | Nothing — no local cert files or other setup. The token service itself needs no authorization of its own, since network reachability is the only gate |

Both configs share the backend-agnostic endpoints and platform settings in `rocm_rbe_bb`. Prefer `rocm_rbe_internal` for local development: it needs no cert provisioning, and the credential helper transparently refreshes the token before it expires (tokens are valid for 3h; Bazel caches the credential helper's response for 30 min by default, well inside that window). The token endpoint defaults to `https://token.bb-rbe.amd.com/token` and can be overridden with the `BB_RBE_TOKEN_URL` environment variable.

## OpenXLA Upstream PR Status

Track pending and in-progress ROCm upstream contributions to OpenXLA on the [OpenXLA:GPU - AMD/ROCm project board](https://github.com/orgs/openxla/projects/27).

## OpenXLA Upstream CI Checks

Every `openxla/xla` PR runs the upstream [`rocm_ci.yml`](https://github.com/openxla/xla/blob/main/.github/workflows/rocm_ci.yml) workflow on a gfx950 runner, using the ROCm-less image and TheRock 10.0.0 tarball described in [Recommended Docker Image && Build Instructions](#recommended-docker-image--build-instructions). It has two jobs:

| Job | Entry point | Purpose |
|-----|-------------|---------|
| `xla` | [`build_tools/rocm/run_xla_ci_build.sh`](https://github.com/openxla/xla/blob/main/build_tools/rocm/run_xla_ci_build.sh) (in `openxla/xla`) | **XLA test sweep.** Runs the `//xla/...` single-GPU and CPU test suites. |
| `jax` | [`ci/run_bazel_test_rocm_rbe.sh`](https://github.com/jax-ml/jax/blob/main/ci/run_bazel_test_rocm_rbe.sh) (in `jax-ml/jax`) | **JAX test sweep against XLA-from-source.** Builds jaxlib and JAX with Bazel against the PR's XLA and runs the JAX GPU tests. Runs only for PRs targeting `main`. |

Both jobs use the EngFlow `internal.actinolite.cluster.engflow.com` RBE cluster through the `rocm_rbe` / `rocm_rbe_dynamic` configs in XLA's `build_tools/rocm/rocm_xla.bazelrc` and JAX's `build/rocm/rocm.bazelrc`.

## Dev Tools

Day-to-day developer scripts for working on XLA with ROCm. See [`dev_tools/`](dev_tools/) for full details.

| Tool | Purpose |
|------|---------|
| [`dev_tools/run_test.sh`](dev_tools/run_test.sh) | Runs XLA tests the way ROCm CI does, locally or on the ROCm RBE pools, for any XLA checkout, worktree or git ref. |
| [`dev_tools/xla_checkout.sh`](dev_tools/xla_checkout.sh) | Creates or reuses a worktree of this repo for an XLA ref and prints its path. |

## Debug Tools

Debugging utilities for triaging issues while running MaxText-TE / JAX / TF workloads on AMD GPUs (ROCm). See [`debug_tools/`](debug_tools/) for full details. Individual tools live in their own subdirectories with self-contained usage notes. For crashes in production, the [debug-symbols tutorial](debug_tools/README.md#1-tutorial-debug-symbols-for-production-jaxxlatfxse-builds) shows how to ship JAX/XLA/TF/XSE builds with their debug info stored separately, and how to get file-and-line backtraces from their core dumps.

| Tool | Purpose |
|------|---------|
| [`debug_tools/queue_dump`](debug_tools/queue_dump) | Hang investigation. Drives `gdb` / `rocgdb` / `umr` / the ROCR Debug Agent / RDL to inspect a hung process and its GPU state (queues, kernels, wavefronts, fences). |
| [`debug_tools/nan_check_tool`](debug_tools/nan_check_tool) | NaN / numerical-correctness investigation. Scans intermediate buffers for NaN / Inf and localises the first offending HLO instruction, buffer index, and rank. |

## Performance Tools

Performance and regression micro-benchmarks for AMD GPUs (ROCm). See [`perf_tools/`](perf_tools/) for full details.

| Tool | Purpose |
|------|---------|
| [`perf_tools/rocm_latency_check_tool`](perf_tools/rocm_latency_check_tool) | HIP-runtime-only micro-benchmark measuring end-to-end per-request dispatch latency (H2D → compute → D2D → compute → D2H) and comparing it across ROCm versions. Reports a latency percentile histogram plus QPS and can append version-stamped rows to a CSV for regression tracking. |
| [`perf_tools/hlo_eval_tools`](perf_tools/hlo_eval_tools) | Per-module HLO micro-benchmarks built on `multihost_hlo_runner`. Replays the pre-optimization HLO dumps (training and inference) from real JAX models one module at a time to measure each submodule's cost on XLA, and appends the timings to a CSV for regression tracking across ROCm/XLA versions. Covers models across four categories: LLM, vision, multimodal, and science. Includes `bisect_run.sh`, a `git bisect run` script that takes a module the suite flagged and finds the XLA commit behind the regression (or behind a crash, with `--mode status`). |

## Scaling Book

The scaling book is a companion to [Google's JAX Scaling Book](https://jax-ml.github.io/scaling-book/) for AMD GPU users, covering performance features for JAX training at the implementation layer (ROCm libraries, MaxText, XLA internals, and JAX APIs).

The `scaling_book/` directory contains the Jekyll site served on GitHub Pages. Page content can be found at `scaling_book/pages/` with images at `scaling_book/pages/img/`.

Reference reproductions for the case studies can be found at the following locations:

| Folder | Description |
|--------|-------------|
| [`scaling_book/llama7b-jax-fundamentals`](scaling_book/llama7b-jax-fundamentals) | Rematerialisation, attention backends, and profiling examples |
| [`scaling_book/llama70b-mixed-precision-training`](scaling_book/llama70b-mixed-precision-training) | Mixed quantization experiments in BF16, FP16, FP8, MXFP8, and MXFP4 |
| [`scaling_book/mixtral8-22b-distributed-strategies`](scaling_book/mixtral8-22b-distributed-strategies) | Sharding and grouped GEMM experiments |

## Dashboards

Three sections are published to GitHub Pages from this branch. Two of them are
trend dashboards, and they are easy to mix up by name — they measure different
things and share nothing but a layout:

| | [ci-metrics](https://rocm.github.io/xla/ci-metrics/) | [perf-metrics](https://rocm.github.io/xla/perf-metrics/) |
|---|---|---|
| **Question** | How long does CI take to answer a pull request? | How fast does the top of tree openxla/main runs 1gpu training and inference on collected hlo dumps? Secondly how fast `rocm_latency_check_tool` runs on each theRock stack, at 1, 2 and 4 GPUs |
| **Measures** | time to signal, queue wait, pass rate, suite size, per lane | HLO module execution time and HIP latency, per ROCm stack |
| **Source** | the GitHub Actions API and job logs, per PR head commit | [`perf_tools/`](perf_tools/) replayed on a gfx950 |
| **A point is** | one **day**, pooled from overlapping nightly snapshots | one **run**, against one pinned `openxla/xla` commit |
| **Collected by** | `rocm_xla_jax_metrics_nightly.yml` → `ci-metrics-data` | `rocm_xla_perf_nightly.yml` → `perf-metrics-data` |
| **Built from** | [`ci-metrics/`](ci-metrics/) | [`perf-metrics/`](perf-metrics/) |
| **Published by** | `ci_metrics_pages.yml` | `perf_metrics_pages.yml` |

The third section is the [scaling book](https://rocm.github.io/xla/scaling-book/),
built from [`scaling_book/`](scaling_book/).

A Pages deployment replaces the *whole* site, so each of the three workflows
rebuilds all three sections through the shared `build-pages-site` action; a
workflow that published only its own section would delete the other two.

## Workflows

GitHub Actions workflows and PR labels that drive automation in this fork.

### Scheduled / event-driven workflows

| Workflow                           | Schedule                                                                                   | Description                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| ----------                         | ----------                                                                                 | -------------                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `sync_upstream.yml`                | Every 3h (weekdays), daily (weekends)                                                      | Syncs `main` with `openxla/xla:main` via the GitHub merge-upstream API                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `claude_auto_review.yml`           | Every PR opened against a branch that has `pr_event_dispatch.yml`                          | Automatically runs Claude-Opus-5.5 powered code review on every pull request                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `rocm_xla_ci_nightly.yml`          | Daily at 3:47 AM UTC with sanitizers and every 6 hours full unit test suite of XLA and JAX | Runs the latest XLA (openxla/xla) unit test suite, the TSAN and ASAN sanitizer builds (`rocm_xla_ci_sanitizers.yml`) and the latest JAX (jax-ml/jax) unit tests (`rocm_xla_ci_jax.yml`), each against the TheRock 10.0.0 release tarball and the latest TheRock nightly tarball (the XLA tests track the [10.2 nightlies](https://nightly.repo.amd.com/rocm/whl-next/rocm-sdk-devel/), the sanitizer and JAX jobs the [10.1 nightlies](https://rocm.nightlies.amd.com/whl-multi-arch/rocm-sdk-devel/)) |
| `rocm_infra_monitor.yml`           | Every 1h (also `workflow_dispatch`, with an optional `run_id` input to replay one specific monitored run on demand) | Monitors `rocm_xla_ci_nightly.yml` and the sanitizer/JAX jobs it triggers for build, test, config and infra failures. Each failure signature not already analyzed gets its own dedicated GitHub issue (found-or-created per signature, so a recurrence reuses the existing open issue) and automatically triggers a Claude Code debug run on real GPU hardware; a recurrence of an already-analyzed signature is skipped entirely (no new issue, no new debug run) - see [Nightly Failure Debugging (Claude)](#nightly-failure-debugging-claude) below. |
| `rocm_xla_jax_metrics_nightly.yml` | Daily at 3:47 AM UTC                                                                       | Analyzes 1 day window of PRs submitted to upstream openxla/xla and jax-ml/jax. Collects CI latency, time to signal, mean and p90 values for ROCm and vendor CI actions. Dumps data at [ci-metrics-data](https://github.com/ROCm/xla/tree/ci-metrics-data/data)                                                                                                                                 |
| `rocm_xla_perf_nightly.yml`        | Daily at 2:00 AM UTC                                                                       | Runs on upstream openxla/xla hlo_eval_tools on 1 gpu for the collected inference and training hlo workloads and rocm_latency_check_tools on 1, 2 and 4 gpus on theRock 10.0 10.1 and 10.2 (rc). Perf data is pushed to [perf-metrics-data](https://github.com/ROCm/xla/tree/perf-metrics-data/data)                                                                                                                                                                                                    |
| `scaling_book_pages.yml`           | Push to `rocm-dev-infra` when `scaling_book/` changes                                      | Builds the scaling book from `scaling_book/` and deploys to GitHub Pages at [rocm.github.io/xla/scaling-book](https://rocm.github.io/xla/scaling-book/)                                                                                                                                                                                                                                                                                                                                                |
| `ci_metrics_pages.yml`             | After each `rocm_xla_jax_metrics_nightly.yml` run completes, and on push to `rocm-dev-infra` when `ci-metrics/` changes | Builds the **CI** trend dashboard - how long CI takes to answer a PR - from `ci-metrics/` and the `ci-metrics-data` branch, and deploys to GitHub Pages at [rocm.github.io/xla/ci-metrics](https://rocm.github.io/xla/ci-metrics/). A Pages deployment replaces the whole site, so it rebuilds every section (the scaling book and the perf dashboard too) via the shared `build-pages-site` action                                                                                                       |
| `perf_metrics_pages.yml`           | After each `rocm_xla_perf_nightly.yml` run completes, and on push to `rocm-dev-infra` when `perf-metrics/` changes | Builds the **perf** trend dashboard - how fast the benchmarked modules run, per ROCm stack - from `perf-metrics/` and the `perf-metrics-data` branch, and deploys to GitHub Pages at [rocm.github.io/xla/perf-metrics](https://rocm.github.io/xla/perf-metrics/). Rebuilds every section for the same reason as above. Deploys on a *failed* perf nightly too, since a nightly that loses one matrix mode still publishes the others; only a cancelled run is skipped                                      |

### Opt-in PR labels

PRs opened against branches in the `ROCm/xla` fork can opt-in to additional automated checks by attaching labels:

| Label          | Effect                                                                                |
|----------------|---------------------------------------------------------------------------------------|
| `claude-review` | Triggers an automated Claude code review on the PR.                                  |
| `sanitizers`    | Runs sanitizer-instrumented builds and tests: ThreadSanitizer (TSAN) and AddressSanitizer (ASAN). |

### Nightly Failure Debugging (Claude)

`rocm_infra_monitor.yml` watches `rocm_xla_ci_nightly.yml` and the sanitizer/JAX jobs it calls. Every hour it checks for monitored runs that finished since its own last successful run, and for every build/test/step failure it finds:

1. **Skips it if it's already been analyzed.** Every failure is identified by a `job/step` signature. If that exact signature already has an open, debugged issue, the whole thing is a no-op: no new issue, no new debug run - a long-standing, already-understood failure doesn't keep adding noise every time it recurs.
2. **Otherwise, reports it.** A dedicated GitHub issue (title `Nightly CI Failure: <job> / <step>`, label `rocm-infra-error`) is found-or-created per failure signature - a recurrence of a signature with an existing open issue reuses it instead of opening a duplicate, so each issue is the single running history of one distinct failure.
3. **Classifies it, cheaply, before any heavy setup.** A `classify` job (checks out only this pipeline's own tooling, no checkout of the failing commit, no container - just the failing step's own log) runs the [`classify-nightly-failure`](.claude/skills/classify-nightly-failure/SKILL.md) skill, which sorts the failure into `nightly-build-failure`, `nightly-test-failure`, `nightly-config-failure`, or `nightly-infra-failure`, applies the corresponding label, and posts a preliminary triage comment with that category and an explicitly-caveated "possible root cause" guess. A `nightly-infra-failure` stops here - nothing in XLA/JAX code to analyze - with its own terminal report posted immediately and no further job ever queued for it.
4. **Analyzes and proposes a solution, once per failure signature.** An `analyze` job is queued (as a matrix entry of the same workflow run - see `build_tools/rocm/collect_claude_debug_targets.sh`) on the `build-only-xla` runner (the GPU runner pool can't reach the LLM gateway) inside the `rocmless` container, checking out the *exact* commit the failing job actually tested (parsed from that job's own log, not the triggering run's metadata - see `build_tools/rocm/get_checkout_source.sh`, since the monitored jobs test `openxla/xla@main` while the run that triggers them lives in `ROCm/xla`), and runs the [`analyze-and-propose-fix`](.claude/skills/analyze-and-propose-fix/SKILL.md) Claude Code skill against it. This whole analysis phase (checking whether a later upstream commit already fixed it, and a quick code read) is hard-capped at 5 minutes; a full RBE reproduction (narrowed to the single failing target - never the whole `//xla/...` sweep the original CI step used, and only attempted at all for a code-related category) with `gdb`/VLOG/kernel-disassembly debugging is optional and only attempted when the skill is confident it'll finish in time, otherwise it reports a quick estimate instead. The skill never posts to GitHub itself - it writes its outcome, report, proposed fix (if any), and the exact reproduction command to files.
5. **Posts the result and retitles the issue**, deterministically - a plain-bash `post_analysis_report` job (no agent) posts the final report as a separate comment - an already-fixed-upstream commit, a verified fix (confirmed by re-running the target), an unverified "possible fix" estimate, or a detailed analysis if it couldn't resolve anything, with a RESOLVED banner at the top for the first two - and, now that there's something more specific to say, rewrites the issue's generic `Nightly CI Failure: <job> / <step>` placeholder title into a one-line summary of what actually broke (e.g. "HSA frame-buffer vs. HIP VRAM size mismatch on gfx950 (...)"). Safe to do freely, since every lookup that re-identifies the issue (dedup, catch-up, `@claude` follow-ups) keys off the `<!-- rocm-nightly-failure:... -->` marker in its body, never the title.
6. **Validates any proposed fix automatically**, also deterministically - a `validate_solution` job reproduces the original failure under heavy repetition, applies the proposed fix, confirms it goes green, then reverts it and confirms it goes red again, entirely in plain bash (`build_tools/rocm/validate_proposed_fix.sh` reading bazel's own exit code - no model judgment needed once a candidate fix exists as a diff). A verified fix is handed off as a patch file for a separate, deterministic job to apply, open as a draft PR, and post the PR link back as its own follow-up comment.

A human can still ask Claude to act further on a failure by posting a new comment starting with `@claude <instructions>` on its issue - verify the proposed fix, dig deeper, try a different approach, or devise a new solution. This triggers the [`respond-to-mention`](.claude/skills/respond-to-mention/SKILL.md) skill (the same one the fully-automatic `validate_solution` job above replaces for the plain "verify this" case, but which also handles arbitrary custom instructions a deterministic script can't), which reproduces the original failure under heavy repetition, applies/reverts any fix to confirm causality, and posts its findings as a new comment; a verified fix is handed off as a patch file the same way (Claude never pushes or opens the PR itself).

To test the whole pipeline against one specific monitored run instead of waiting for the hourly scan, dispatch it manually with that run's ID: `gh workflow run rocm_infra_monitor.yml --repo ROCm/xla -f run_id=<run-id>`.

### Responding to `@claude` Mentions (Any Issue or PR)

Posting a new comment that starts with `@claude <instructions>` triggers an automated Claude Code run on **any** issue or pull request in `ROCm/xla` - not just the nightly monitor's own per-failure issues above. GitHub delivers PR conversation-tab comments as the same `issue_comment` event as issue comments, so this works identically on both. Only comments from users with write/triage access to the repo (`OWNER`/`MEMBER`/`COLLABORATOR`) are honored; `rocm_infra_agent.yml` picks these up both on the triggering `issue_comment` event and, as a fallback, on an hourly scheduled scan.

`build_tools/rocm/collect_claude_mention_targets.sh` classifies each `@claude`-triggered comment by the issue/PR it's on and dispatches to the matching skill:
- A per-failure issue (label + title shape + a recoverable failing-job URL) dispatches to [`respond-to-mention`](.claude/skills/respond-to-mention/SKILL.md), as described above.
- Anything else - an ordinary issue or a PR - dispatches to [`respond-to-issue`](.claude/skills/respond-to-issue/SKILL.md), which reads the title, body, and every existing comment for context, then does whatever's literally asked: answer a question, investigate the code or its history, build/run/debug something with the same `rocmless`/`bazel`/`gdb` toolchain used for nightly debugging, or make a code change. It never edits the issue/PR body or pushes/opens a PR itself; a code change is only ever handed off as a patch file plus a PR title/body for a separate, deterministic workflow step to turn into a draft PR, and its report states plainly whether the change was actually built/tested. Its working tree is `main` (the full XLA source mirror) with this pipeline's own files - `.github/workflows/rocm_infra_*.yml`, `build_tools/rocm`'s `collect_claude_*.sh` family, `.claude/skills/*`, and more - additionally overlaid in from `rocm-dev-infra`, ROCm/xla's own disjoint, XLA-source-free default branch, so it can edit either kind of file regardless of which the request is about; it decides for itself which of the two branches the resulting patch actually belongs to and the draft PR targets that one.

**Example:** on issue [#1551](https://github.com/ROCm/xla/issues/1551) ("TSan races in RecoverExp2Pattern static init..."), a maintainer asked:

> @claude try again to create the PR with the above fix

Claude re-verified the proposed fix (reproducing the TSAN race, applying the change, confirming it went away, then reverting to confirm it came back), and handed off a patch; the workflow's follow-up job opened draft PR [#1557](https://github.com/ROCm/xla/pull/1557) with the fix shortly after.
