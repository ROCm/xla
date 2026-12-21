# Copyright 2026 The OpenXLA Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =============================================================================

"""Module extension for rocm."""

load("@rules_ml_toolchain//gpu/rocm:hipcc_configure.bzl", "hipcc_configure")
load("@rules_ml_toolchain//gpu/rocm:rocm_hermetic_download.bzl", "rocm_hermetic_download")
load("//third_party/gpus:rocm_configure.bzl", "rocm_configure")
load(
    "//third_party/gpus/rocm:rocm_redist.bzl",
    "DEFAULT_ROCM_DISTRO_VERSION",
    "create_rocm_distro",
    "rocm_redist",
)

def _rocm_distribution_attrs(mctx):
    """Returns the rocm_hermetic_download attributes for this build, or None.

    Must follow rocm_configure's precedence of ROCm sources (ROCM_PATH,
    TF_ROCM_MULTIPLE_PATHS, ROCM_DISTRO_URL, ROCM_DISTRO_VERSION), so that ROCm
    is only downloaded when it is used. rocm_hermetic_download takes a local
    path or one hashed archive without nested archives, links or a root, so
    anything else returns None and rocm_configure sets ROCm up itself.
    """
    if mctx.getenv("TF_NEED_ROCM") != "1" or mctx.os.name != "linux":
        return None
    if mctx.getenv("TF_ROCM_CONFIG_REPO"):
        return None
    rocm_path = mctx.getenv("ROCM_PATH")
    if rocm_path:
        return {"rocm_path": rocm_path}
    if mctx.getenv("TF_ROCM_MULTIPLE_PATHS"):
        return None
    url = mctx.getenv("ROCM_DISTRO_URL")
    if url:
        sha256 = mctx.getenv("ROCM_DISTRO_HASH")
        if not sha256 or sha256 == "no_hash":
            return None
        distro = create_rocm_distro(url, sha256, mctx.getenv("ROCM_DISTRO_LINKS", ""))
    else:
        distro = rocm_redist.get(mctx.getenv("ROCM_DISTRO_VERSION", DEFAULT_ROCM_DISTRO_VERSION))
    if (not distro or len(distro.packages) != 1 or distro.required_softlinks or
        distro.rocm_root):
        return None
    pkg = distro.packages[0]
    if pkg.get("sub_package") or not pkg["sha256"]:
        return None
    return {"url": pkg["url"], "sha256": pkg["sha256"]}

def _rocm_configure_ext_impl(mctx):
    distribution = _rocm_distribution_attrs(mctx)
    distribution_attrs = {}
    if distribution:
        rocm_hermetic_download(name = "rocm_distribution", **distribution)
        distribution_attrs = {"rocm_distribution": "@rocm_distribution//:BUILD"}
    rocm_configure(
        name = "local_config_rocm",
        **distribution_attrs
    )
    hipcc_configure(
        name = "config_rocm_hipcc",
        rocm_dist = "@local_config_rocm//rocm:toolchain_data",
    )
    return mctx.extension_metadata(reproducible = True)

rocm_configure_ext = module_extension(
    implementation = _rocm_configure_ext_impl,
)
