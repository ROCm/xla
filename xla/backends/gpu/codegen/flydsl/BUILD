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

load("@local_config_rocm//rocm:build_defs.bzl", "if_rocm_is_configured")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("//xla/tests:build_defs.bzl", "AMD_GPU_DEFAULT_BACKENDS", "xla_test")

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

# FlyDSL generates kernels for AMD GPUs only, so everything here is built for
# ROCm only, except the fusion emitter and the stub it links without ROCm.

# The emitter of kFlyDslFusionKind fusions. The GPU compiler links it on every
# platform, so it holds no FlyDSL or ROCm code itself.
cc_library(
    name = "fusion",
    srcs = ["fusion.cc"],
    hdrs = ["fusion.h"],
    visibility = [
        "//xla/backends/gpu/codegen:__subpackages__",
        "//xla/service/gpu:__subpackages__",
    ],
    deps = [
        "//xla:future",
        "//xla/backends/gpu/codegen:fusion_emitter",
        "//xla/backends/gpu/codegen:kernel_compiler",
        "//xla/backends/gpu/codegen/kernels:custom_kernel",
        "//xla/backends/gpu/codegen/kernels:ptx_custom_kernel",
        "//xla/backends/gpu/runtime:custom_kernel_thunk",
        "//xla/backends/gpu/runtime:gpu_constants",
        "//xla/backends/gpu/runtime:thunk",
        "//xla/backends/gpu/thunk_emitter:kernel_reuse_cache",
        "//xla/backends/gpu/thunk_emitter:thunk_emitter_context",
        "//xla/codegen/emitters:kernel_arguments",
        "//xla/codegen/xtile:block_level_parameters",
        "//xla/hlo/ir:hlo",
        "//xla/service/gpu:backend_configs_cc",
        "//xla/service/gpu:ir_emission_utils",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@tsl//tsl/platform:protobuf",
    ] + if_rocm_is_configured(
        [":fusion_compiler"],
        [":fusion_compiler_stub"],
    ),
)

# From an HLO fusion to a compiled kernel.
cc_library(
    name = "fusion_compiler",
    srcs = ["fusion_compiler.cc"],
    hdrs = ["fusion_compiler.h"],
    tags = ["rocm-only"],
    deps = [
        ":compilation_pipeline",
        ":fly_ir_compiler",
        ":xtile_to_fly",
        "//xla:xla_proto_cc",
        "//xla/backends/gpu/core:launch_dimensions",
        "//xla/codegen/emitters/ir:xla",
        "//xla/codegen/tiling:tiled_hlo",
        "//xla/codegen/tiling:tiling_space",
        "//xla/codegen/xtile:block_level_parameters",
        "//xla/codegen/xtile:tiling_from_block_parameters",
        "//xla/codegen/xtile/codegen:emitter_helpers",
        "//xla/codegen/xtile/codegen:fusion_emitter",
        "//xla/codegen/xtile/ir:xtile",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/utils:hlo_traversal",
        "//xla/service:dump",
        "//xla/service/gpu:backend_configs_cc",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:launch_dim",
        "//xla/stream_executor/rocm:rocm_compute_capability",
        "//xla/tools:hlo_decomposer_lib",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:MathDialect",
    ],
)

# What `fusion` links instead of `fusion_compiler` in builds without ROCm.
cc_library(
    name = "fusion_compiler_stub",
    srcs = ["fusion_compiler_stub.cc"],
    hdrs = ["fusion_compiler.h"],
    deps = [
        "//xla/backends/gpu/core:launch_dimensions",
        "//xla/codegen/xtile:block_level_parameters",
        "//xla/hlo/ir:hlo",
        "//xla/service/gpu:backend_configs_cc",
        "//xla/stream_executor:device_description",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@llvm-project//mlir:IR",
    ],
)

cc_library(
    name = "compilation_pipeline",
    srcs = ["compilation_pipeline.cc"],
    hdrs = ["compilation_pipeline.h"],
    tags = ["rocm-only"],
    deps = [
        "//xla/stream_executor/rocm:rocm_compute_capability",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@flydsl//:FlyDialect",
        "@flydsl//:FlyROCDLDialect",
        "@flydsl//:FlyToROCDL",
        "@flydsl//:headers",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:ArithToLLVM",
        "@llvm-project//mlir:BuiltinToLLVMIRTranslation",
        "@llvm-project//mlir:ControlFlowDialect",
        "@llvm-project//mlir:ControlFlowToLLVM",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:FuncToLLVM",
        "@llvm-project//mlir:GPUCommonTransforms",
        "@llvm-project//mlir:GPUDialect",
        "@llvm-project//mlir:GPUToLLVMIRTranslation",
        "@llvm-project//mlir:GPUToROCDLTransforms",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:IndexDialect",
        "@llvm-project//mlir:IndexToLLVM",
        "@llvm-project//mlir:LLVMDialect",
        "@llvm-project//mlir:LLVMToLLVMIRTranslation",
        "@llvm-project//mlir:MathDialect",
        "@llvm-project//mlir:MathToLLVM",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:ROCDLDialect",
        "@llvm-project//mlir:ROCDLTarget",
        "@llvm-project//mlir:ROCDLToLLVMIRTranslation",
        "@llvm-project//mlir:ReconcileUnrealizedCasts",
        "@llvm-project//mlir:SCFDialect",
        "@llvm-project//mlir:SCFToControlFlow",
        "@llvm-project//mlir:Transforms",
        "@llvm-project//mlir:UBDialect",
        "@llvm-project//mlir:UBToLLVM",
        "@llvm-project//mlir:VectorDialect",
        "@llvm-project//mlir:VectorToLLVM",
    ],
)

cc_library(
    name = "fly_ir_compiler",
    srcs = ["fly_ir_compiler.cc"],
    hdrs = ["fly_ir_compiler.h"],
    tags = ["rocm-only"],
    deps = [
        ":compilation_pipeline",
        "//xla/backends/gpu/target_lowering:amdgpu_backend",
        "//xla/stream_executor/rocm:rocm_compute_capability",
        "//xla/tsl/framework/mlir:status_scoped_diagnostic_handler",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:GPUDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:ROCDLDialect",
    ],
)

# From an XTile module to the Fly IR module that `fly_ir_compiler` compiles.
cc_library(
    name = "xtile_to_fly",
    srcs = ["xtile_to_fly.cc"],
    hdrs = ["xtile_to_fly.h"],
    tags = ["rocm-only"],
    deps = [
        "//xla/backends/gpu/codegen/flydsl/transforms:passes",
        "//xla/codegen/emitters/ir:xla",
        "//xla/codegen/emitters/transforms:passes",
        "//xla/codegen/xtile/ir:xtile",
        "//xla/codegen/xtile/ir/transforms:passes",
        "//xla/stream_executor/rocm:rocm_compute_capability",
        "//xla/tsl/framework/mlir:status_scoped_diagnostic_handler",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:GPUDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:MathDialect",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:SCFDialect",
        "@llvm-project//mlir:TensorDialect",
        "@stablehlo//:stablehlo_ops",
    ],
)

# What the device tests below share: the device, the Fly IR context, and
# loading a compiled kernel.
cc_library(
    name = "fly_ir_test_base",
    testonly = True,
    hdrs = ["fly_ir_test_base.h"],
    tags = ["rocm-only"],
    deps = [
        ":compilation_pipeline",
        ":fly_ir_compiler",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:kernel",
        "//xla/stream_executor:kernel_spec",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/rocm:rocm_compute_capability",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Parser",
        "@llvm-project//mlir:ROCDLDialect",
    ],
)

# Compiles Fly IR kernels and runs them on the GPU, so it needs a device.
xla_test(
    name = "fly_ir_compiler_test",
    size = "small",
    srcs = ["fly_ir_compiler_test.cc"],
    backends = AMD_GPU_DEFAULT_BACKENDS,
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":compilation_pipeline",
        ":fly_ir_compiler",
        ":fly_ir_test_base",
        "//xla:types",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:kernel",
        "//xla/stream_executor:kernel_args",
        "//xla/stream_executor:launch_dim",
        "//xla/stream_executor:stream",
        "//xla/stream_executor/rocm:rocm_compute_capability",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:ROCDLDialect",
    ],
)

# A tiled matrix product built with FlyDSL's layout ops, run on the GPU.
xla_test(
    name = "tiled_matmul_test",
    size = "small",
    srcs = ["tiled_matmul_test.cc"],
    backends = AMD_GPU_DEFAULT_BACKENDS,
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":fly_ir_compiler",
        ":fly_ir_test_base",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:kernel",
        "//xla/stream_executor:kernel_args",
        "//xla/stream_executor:launch_dim",
        "//xla/stream_executor:stream",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
        "@flydsl//:FlyDialect",
        "@flydsl//:headers",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:AsmParser",
        "@llvm-project//mlir:GPUDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:SCFDialect",
    ],
)

# HLO fusions of the FlyDSL kind, compiled by the GPU compiler and run on the
# GPU.
xla_test(
    name = "fusion_test",
    size = "small",
    srcs = ["fusion_test.cc"],
    backends = AMD_GPU_DEFAULT_BACKENDS,
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        "//xla:array2d",
        "//xla:error_spec",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:shape_util",
        "//xla:xla_proto_cc",
        "//xla/backends/gpu/core:launch_dimensions",
        "//xla/backends/gpu/runtime:custom_kernel_thunk",
        "//xla/backends/gpu/runtime:gpu_executable",
        "//xla/backends/gpu/runtime:thunk",
        "//xla/backends/gpu/runtime:thunk_proto_cc",
        "//xla/backends/gpu/tests:gpu_pjrt_codegen_test",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:verified_hlo_module",
        "//xla/service:dump",
        "//xla/service:executable",
        "//xla/tests:hlo_interpreter_reference_mixin",
        "//xla/tests:xla_internal_test_main",  # fixdeps: keep
        "//xla/tsl/platform:env",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest",
        "@tsl//tsl/platform:path",
    ],
)

# XTile modules for a matrix product, lowered to Fly IR and run on the GPU.
xla_test(
    name = "xtile_to_fly_test",
    size = "small",
    srcs = ["xtile_to_fly_test.cc"],
    backends = AMD_GPU_DEFAULT_BACKENDS,
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":fly_ir_compiler",
        ":fly_ir_test_base",
        ":xtile_to_fly",
        "//xla/codegen/xtile/ir:xtile",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:kernel",
        "//xla/stream_executor:kernel_args",
        "//xla/stream_executor:launch_dim",
        "//xla/stream_executor:stream",
        "//xla/stream_executor/rocm:rocm_compute_capability",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:GPUDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Parser",
    ],
)
