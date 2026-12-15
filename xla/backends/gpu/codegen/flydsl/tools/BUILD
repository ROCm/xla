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
# ==============================================================================

load("@rules_cc//cc:cc_binary.bzl", "cc_binary")

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    default_visibility = [":friends"],
    licenses = ["notice"],
)

package_group(
    name = "friends",
    includes = [
        "//xla:friends",
    ],
)

# The `mlir-opt` of XLA's lowerings to Fly IR, for lit tests.
cc_binary(
    name = "xla-fly-opt",
    srcs = ["xla_fly_opt.cc"],
    tags = ["rocm-only"],
    deps = [
        "//xla/backends/gpu/codegen/flydsl:compilation_pipeline",
        "//xla/backends/gpu/codegen/flydsl:xtile_to_fly",
        "//xla/backends/gpu/codegen/flydsl/transforms:passes",
        "//xla/codegen/emitters/transforms:passes",
        "//xla/codegen/xtile/ir/transforms:passes",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:MlirOptLib",
    ],
)
