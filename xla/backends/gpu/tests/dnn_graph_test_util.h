/* Copyright 2026 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef XLA_BACKENDS_GPU_TESTS_DNN_GRAPH_TEST_UTIL_H_
#define XLA_BACKENDS_GPU_TESTS_DNN_GRAPH_TEST_UTIL_H_

#include <memory>
#include <optional>
#include <string>

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/gpu_compiler.h"
#include "xla/stream_executor/device_description.h"

// What the tests of the graphs of a DNN library need from the platform of the
// library: cuDNN on CUDA devices, hipDNN on ROCm devices. The tests are built
// from one set of sources for each of the two, see cudnn_frontend_xla_test(),
// and each variant links its own definitions of these functions.

namespace xla::gpu {

// Returns the reason for which the graphs of the DNN library are not tested
// on the device, if there is one.
std::optional<std::string> DnnGraphTestSkipReason(
    const se::DeviceDescription& device_description);

// Creates the compiler for the devices of the DNN library.
std::unique_ptr<GpuCompiler> CreateDnnGraphTestCompiler();

// Returns whether a graph of the DNN library, in the serialized form that
// CuDnnFusionCompiler produces, has a pointwise operation of the mode `mode`.
// The mode is named as the cuDNN frontend names it, for example "RELU_FWD".
absl::StatusOr<bool> SerializedDnnGraphHasPointwise(
    absl::string_view serialized_graph, absl::string_view mode);

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_TESTS_DNN_GRAPH_TEST_UTIL_H_
