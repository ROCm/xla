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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_DNN_CONV_FUSION_TEST_UTIL_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_DNN_CONV_FUSION_TEST_UTIL_H_

#include <optional>
#include <ostream>
#include <string>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/hlo/transforms/compiled_cudnn_graph_cache.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/service/gpu/ir_emission_utils.h"
#include "xla/service/hlo.pb.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

// What the tests of convolution fusions (fusions of the kind `__cudnn$fusion`
// that have a convolution) need from the library that runs these fusions on
// the GPU under test: cuDNN's graph API on a CUDA device, hipDNN on a ROCm
// device. The tests are the same for the two; what differs is behind this
// header.
//
// It includes no header of either library. There is one implementation per
// library, and a build links the one of the platform it is configured for:
//   dnn_conv_fusion_test_util_cuda.cc  (cuDNN, CuDnnFusionCompiler)
//   dnn_conv_fusion_test_util_rocm.cc  (hipDNN, HipDnnFusionCompiler)

namespace xla {
namespace gpu {

// The name of the library, for messages: "cuDNN" or "hipDNN".
absl::string_view DnnConvFusionLibraryName();

// Returns the reason why convolution fusions cannot be tested on the device,
// or nullopt if they can.
std::optional<std::string> DnnConvFusionSkipReason(
    const se::DeviceDescription& device_description);

// What a convolution fusion of a test needs the library to run. cuDNN runs all
// of them. hipDNN does not: its engines take a forward convolution with an
// optional bias and a ReLU or a clamp, or a convolution alone, and nothing
// else.
enum class DnnConvFusionFeature {
  // An operation of the fusion, other than a ReLU or a clamp, reads a scalar
  // constant.
  kConstantOperand,
  // An operation follows the convolution that is neither the addition of a
  // bias nor a ReLU or a clamp.
  kOtherEpilogue,
};

// Returns the reason why the library does not run a fusion that needs
// `feature`, or nullopt if it runs it.
std::optional<std::string> DnnConvFusionUnsupportedReason(
    DnnConvFusionFeature feature);

// Returns the reason why the library does not run convolutions of the element
// type `type`, or nullopt if it runs them.
std::optional<std::string> DnnConvFusionUnsupportedReason(PrimitiveType type);

// Sets what a module needs in its options for its convolution fusions to be
// handed to the fusion compiler of the library directly (CompileDnnConvFusions
// and GetDnnConvFusionPlanCount below).
void SetDnnConvFusionCompilerDebugOptions(DebugOptions& debug_options);

// Sets the options that the tests compile and run a module with whose
// convolutions are fusions already, written by hand: the fusions are compiled
// for the library with the first execution plan that it can build, without
// autotuning, and nothing but the library can run a convolution.
void SetDnnConvFusionExecutionDebugOptions(DebugOptions& debug_options);

// Sets the option that makes the GPU compiler turn the convolutions of a
// module into convolution fusions of the library, where the library runs them.
// Everything else is left as it is: autotuning, the layout of convolutions and
// the backends that the other instructions of the module are compiled for.
void EnableDnnConvFusion(DebugOptions& debug_options);

// A way of compiling the convolution fusions of a module for the library. The
// tests run every convolution in each of the modes of the library.
struct DnnConvFusionCompilationMode {
  // For the name of a test.
  std::string name;
  // Sets the options of the mode in the options of a module, in addition to
  // those of EnableDnnConvFusion().
  void (*set_debug_options)(DebugOptions& debug_options);
};

// For the values of the parameters of a test.
inline void PrintTo(const DnnConvFusionCompilationMode& mode,
                    std::ostream* os) {
  *os << mode.name;
}

// Returns the modes of the library.
std::vector<DnnConvFusionCompilationMode> DnnConvFusionCompilationModes();

// Whether another library than this one can run a convolution on the device,
// so that a test has to check which one ran the convolutions of a module that
// it compiled, with CheckConvolutionsAreDnnConvFusions(). True on ROCm, where
// MIOpen runs the convolutions that are not convolution fusions. False on
// CUDA, where cuDNN runs the convolutions in either form.
bool ShouldCheckConvolutionsAreDnnConvFusions();

// Returns OK if the library runs every convolution of `optimized_module` as a
// convolution fusion, and the module has at least one. `optimized_module` is
// what the GPU compiler has made of a module with the options of
// SetDnnConvFusionExecutionDebugOptions() or EnableDnnConvFusion(). If
// `expected_kinds` is given, the convolutions of the fusions have to have
// these kinds, in any order. The error says what runs the convolutions instead.
//
// On ROCm this is what tells hipDNN from MIOpen: a test that passes with
// MIOpen says nothing about hipDNN. On CUDA nothing is checked and the result
// is OK: which convolutions become cuDNN fusions there depends on the GPU and
// on the version of cuDNN, and cuDNN runs a convolution that is none all the
// same.
absl::Status CheckConvolutionsAreDnnConvFusions(
    const HloModule& optimized_module,
    const std::optional<std::vector<ConvolutionKind>>& expected_kinds =
        std::nullopt);

// Runs the fusion compiler of the library on `module`, which compiles its
// convolution fusions to graphs of the library and adds them to
// `compilation_results`: CuDnnFusionCompiler(stream_exec, gpu_device_info,
// compilation_results, cache).Run(module), or the same with
// HipDnnFusionCompiler.
absl::StatusOr<bool> CompileDnnConvFusions(
    se::StreamExecutor* absl_nullable stream_exec,
    const se::DeviceDescription& gpu_device_info,
    BinaryMap& compilation_results,
    CompiledCudnnGraphCache* absl_nullable cache, HloModule* module);

// Returns the number of execution plans that the library has for `fusion`:
// CuDnnFusionCompiler::GetAvailablePlanCount(), or the one of
// HipDnnFusionCompiler.
absl::StatusOr<int> GetDnnConvFusionPlanCount(
    se::dnn::DnnSupport* dnn_support,
    const se::DeviceDescription& gpu_device_info,
    const HloFusionInstruction& fusion);

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_DNN_CONV_FUSION_TEST_UTIL_H_
