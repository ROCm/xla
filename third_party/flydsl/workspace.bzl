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

"""Provides the repository macro to import FlyDSL.

FlyDSL (https://github.com/ROCm/FlyDSL) is AMD's MLIR-based compiler for
hand-tuned GPU kernels. Only its C++ part is imported: the Fly dialects, their
passes and the `Core` layout-algebra library. The Python front end, the Python
bindings and the kernels are not built.

FlyDSL builds with CMake against its own pinned LLVM. Here it is built with
the Bazel rules in flydsl.BUILD against the LLVM that XLA pins; `patches/`
holds what that needs.
"""

load("//third_party:repo.bzl", "tf_http_archive", "tf_mirror_urls")

def repo():
    """Imports FlyDSL."""

    FLYDSL_COMMIT = "fb3664a827d080e073b252e5779abeaec278c30a"
    FLYDSL_SHA256 = "204a2cbb874169f3a9980eb78470603d9ab3d8bae1f46f719515ad61c8267a19"
    tf_http_archive(
        name = "flydsl",
        sha256 = FLYDSL_SHA256,
        strip_prefix = "FlyDSL-" + FLYDSL_COMMIT,
        urls = tf_mirror_urls("https://github.com/ROCm/FlyDSL/archive/{}.tar.gz".format(FLYDSL_COMMIT)),
        build_file = "//third_party/flydsl:flydsl.BUILD",
        patch_file = [
            # Needed because XLA's LLVM does not carry FlyDSL's LLVM patches.
            "//third_party/flydsl:patches/no_rocdl_sched_gpr_ops.patch",
        ],
    )
