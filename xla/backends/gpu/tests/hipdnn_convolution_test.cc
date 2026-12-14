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

// Convolutions through hipDNN on a ROCm device (--xla_gpu_enable_hipdnn).
//
// Every test checks two things independently: that the results are right, by
// comparing against the HLO interpreter, and which library produced them. A
// passing comparison says nothing about the latter, so the tests look at the
// optimized module (a hipDNN convolution is a DNN-library graph fusion with a
// convolution of a known kind, an MIOpen convolution is a convolution custom
// call) and at the counters of the device's hipDNN backend, which only move
// when a hipDNN graph is loaded or executed.

#include <cstdint>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "tsl/platform/path.h"
#include "xla/backends/gpu/hlo/transforms/cudnn_fusion_utils.h"
#include "xla/backends/gpu/hlo/transforms/hipdnn_fusion_utils.h"
#include "xla/backends/gpu/tests/conv_fusion_test_cases.h"
#include "xla/backends/gpu/tests/hipdnn_test_util.h"
#include "xla/backends/gpu/tests/hlo_pjrt_gpu_test_base.h"
#include "xla/error_spec.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/literal.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/cublas_cudnn.h"
#include "xla/service/gpu/cudnn_support_utils.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/hlo_runner_interface.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/rocm/hipdnn_graph_spec.pb.h"
#include "xla/stream_executor/rocm/rocm_hipdnn.h"
#include "xla/tests/hlo_interpreter_reference_mixin.h"
#include "xla/tests/test_utils.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/testing/temporary_directory.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
namespace {

using ::testing::HasSubstr;

// What the optimized module runs its convolutions with.
struct ConvolutionBackends {
  // DNN-library graph fusions by the kind of their convolution.
  int hipdnn_fprop = 0;
  int hipdnn_dgrad = 0;
  int hipdnn_wgrad = 0;
  // hipDNN fusions that contain more than the convolution.
  int hipdnn_with_epilogue = 0;
  // hipDNN fusions that reserve a workspace.
  int hipdnn_with_workspace = 0;
  // Convolution custom calls, which MIOpen runs.
  int miopen = 0;
  // Convolutions nothing lowered.
  int unlowered = 0;

  int hipdnn() const { return hipdnn_fprop + hipdnn_dgrad + hipdnn_wgrad; }
};

ConvolutionBackends CountConvolutionBackends(const HloModule& module) {
  ConvolutionBackends backends;
  for (const HloComputation* computation : module.computations()) {
    if (computation->IsFusionComputation()) {
      continue;
    }
    for (const HloInstruction* hlo : computation->instructions()) {
      if (IsCustomCallToDnnConvolution(*hlo)) {
        ++backends.miopen;
      } else if (hlo->opcode() == HloOpcode::kConvolution) {
        ++backends.unlowered;
      } else if (IsCudnnFusion(*hlo)) {
        const HloComputation* fused = hlo->fused_instructions_computation();
        const HloInstruction* conv = hlo_query::GetFirstInstructionWithOpcode(
            *fused, HloOpcode::kConvolution);
        if (conv == nullptr) {
          continue;
        }
        switch (Cast<HloConvolutionInstruction>(conv)->convolution_kind()) {
          case CONVOLUTION_KIND_FPROP:
            ++backends.hipdnn_fprop;
            break;
          case CONVOLUTION_KIND_DGRAD:
            ++backends.hipdnn_dgrad;
            break;
          case CONVOLUTION_KIND_WGRAD:
            ++backends.hipdnn_wgrad;
            break;
          default:
            ++backends.unlowered;
            break;
        }
        const HloInstruction* root = fused->root_instruction();
        const bool has_workspace = IsWorkspaceAllocationRoot(*root);
        const HloInstruction* result = has_workspace ? root->operand(0) : root;
        if (result != conv) {
          ++backends.hipdnn_with_epilogue;
        }
        if (has_workspace) {
          ++backends.hipdnn_with_workspace;
        }
      }
    }
  }
  return backends;
}

enum class Expect {
  kFprop,
  kDgrad,
  kWgrad,
  // A forward convolution with its epilogue in the same hipDNN graph.
  kFpropWithEpilogue,
  // hipDNN is not asked: the convolution is an MIOpen custom call.
  kMIOpen,
  // Like kMIOpen, for a convolution the MIOpen path itself does not compute
  // the way the interpreter does (it ignores window reversal, with and without
  // hipDNN). The result is compared with the one the module produces without
  // hipDNN instead: the flag must not change it.
  kMIOpenUnverified,
};

struct ConvCase {
  std::string name;
  Expect expect;
  // HLO with TYPE for the element type.
  std::string hlo;
};

std::ostream& operator<<(std::ostream& os, const ConvCase& c) {
  return os << c.name;
}

constexpr absl::string_view kForward = R"(
  ENTRY e {
    x = TYPE[2,8,8,3] parameter(0)
    w = TYPE[3,3,3,4] parameter(1)
    ROOT conv = TYPE[2,8,8,4] convolution(x, w),
      window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f
  })";

std::vector<ConvCase> ConvCases() {
  return {
      {"Forward", Expect::kFprop, std::string(kForward)},
      {"ForwardChannelsFirst", Expect::kFprop, R"(
  ENTRY e {
    x = TYPE[2,3,8,8] parameter(0)
    w = TYPE[4,3,3,3] parameter(1)
    ROOT conv = TYPE[2,4,8,8] convolution(x, w),
      window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_oi01->bf01
  })"},
      // "SAME" padding of a strided convolution is asymmetric; the pad is
      // made explicit and the convolution still goes to hipDNN.
      {"ForwardStridedAsymmetricPadding", Expect::kFprop, R"(
  ENTRY e {
    x = TYPE[2,8,8,3] parameter(0)
    w = TYPE[3,3,3,4] parameter(1)
    ROOT conv = TYPE[2,4,4,4] convolution(x, w),
      window={size=3x3 stride=2x2 pad=0_1x0_1}, dim_labels=b01f_01io->b01f
  })"},
      {"ForwardStridedNoPadding", Expect::kFprop, R"(
  ENTRY e {
    x = TYPE[2,9,9,3] parameter(0)
    w = TYPE[3,3,3,4] parameter(1)
    ROOT conv = TYPE[2,4,4,4] convolution(x, w),
      window={size=3x3 stride=2x2}, dim_labels=b01f_01io->b01f
  })"},
      {"ForwardDilated", Expect::kFprop, R"(
  ENTRY e {
    x = TYPE[2,8,8,3] parameter(0)
    w = TYPE[3,3,3,4] parameter(1)
    ROOT conv = TYPE[2,8,8,4] convolution(x, w),
      window={size=3x3 pad=2_2x2_2 rhs_dilate=2x2}, dim_labels=b01f_01io->b01f
  })"},
      {"ForwardGrouped", Expect::kFprop, R"(
  ENTRY e {
    x = TYPE[2,8,8,4] parameter(0)
    w = TYPE[3,3,2,6] parameter(1)
    ROOT conv = TYPE[2,8,8,6] convolution(x, w),
      window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f,
      feature_group_count=2
  })"},
      {"ForwardDepthwise", Expect::kFprop, R"(
  ENTRY e {
    x = TYPE[2,8,8,4] parameter(0)
    w = TYPE[3,3,1,4] parameter(1)
    ROOT conv = TYPE[2,8,8,4] convolution(x, w),
      window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f,
      feature_group_count=4
  })"},
      {"Forward1D", Expect::kFprop, R"(
  ENTRY e {
    x = TYPE[2,16,3] parameter(0)
    w = TYPE[3,3,4] parameter(1)
    ROOT conv = TYPE[2,16,4] convolution(x, w),
      window={size=3 pad=1_1}, dim_labels=b0f_0io->b0f
  })"},
      {"Forward3D", Expect::kFprop, R"(
  ENTRY e {
    x = TYPE[2,6,6,6,3] parameter(0)
    w = TYPE[3,3,3,3,4] parameter(1)
    ROOT conv = TYPE[2,6,6,6,4] convolution(x, w),
      window={size=3x3x3 pad=1_1x1_1x1_1}, dim_labels=b012f_012io->b012f
  })"},
      {"ForwardPointwiseKernel", Expect::kFprop, R"(
  ENTRY e {
    x = TYPE[2,8,8,3] parameter(0)
    w = TYPE[1,1,3,4] parameter(1)
    ROOT conv = TYPE[2,8,8,4] convolution(x, w),
      window={size=1x1}, dim_labels=b01f_01io->b01f
  })"},
      {"ForwardSingleElementDimensions", Expect::kFprop, R"(
  ENTRY e {
    x = TYPE[1,5,5,1] parameter(0)
    w = TYPE[3,3,1,1] parameter(1)
    ROOT conv = TYPE[1,3,3,1] convolution(x, w),
      window={size=3x3}, dim_labels=b01f_01io->b01f
  })"},
      // A forward convolution whose kernel covers the whole input is
      // indistinguishable from a filter gradient, and is run as one.
      {"ForwardKernelAsLargeAsInput", Expect::kWgrad, R"(
  ENTRY e {
    x = TYPE[2,4,4,3] parameter(0)
    w = TYPE[4,4,3,5] parameter(1)
    ROOT conv = TYPE[2,1,1,5] convolution(x, w),
      window={size=4x4}, dim_labels=b01f_01io->b01f
  })"},
      // The gradients, in the form JAX emits them.
      {"InputGradient", Expect::kDgrad, R"(
  ENTRY e {
    dy = TYPE[2,8,8,4] parameter(0)
    w = TYPE[3,3,3,4] parameter(1)
    rev = TYPE[3,3,3,4] reverse(w), dimensions={0,1}
    ROOT dx = TYPE[2,8,8,3] convolution(dy, rev),
      window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01oi->b01f
  })"},
      {"InputGradientStrided", Expect::kDgrad, R"(
  ENTRY e {
    dy = TYPE[2,4,4,4] parameter(0)
    w = TYPE[3,3,3,4] parameter(1)
    rev = TYPE[3,3,3,4] reverse(w), dimensions={0,1}
    ROOT dx = TYPE[2,8,8,3] convolution(dy, rev),
      window={size=3x3 pad=2_1x2_1 lhs_dilate=2x2}, dim_labels=b01f_01oi->b01f
  })"},
      {"FilterGradient", Expect::kWgrad, R"(
  ENTRY e {
    x = TYPE[2,8,8,3] parameter(0)
    dy = TYPE[2,8,8,4] parameter(1)
    ROOT dw = TYPE[3,3,3,4] convolution(x, dy),
      window={size=8x8 pad=1_1x1_1}, dim_labels=f01b_i01o->01bf
  })"},
      {"FilterGradientStrided", Expect::kWgrad, R"(
  ENTRY e {
    x = TYPE[2,8,8,3] parameter(0)
    dy = TYPE[2,4,4,4] parameter(1)
    ROOT dw = TYPE[3,3,3,4] convolution(x, dy),
      window={size=4x4 pad=0_1x0_1 rhs_dilate=2x2}, dim_labels=f01b_i01o->01bf
  })"},
      // The epilogues hipDNN's convolution engine fuses.
      {"ForwardBiasRelu", Expect::kFpropWithEpilogue, R"(
  ENTRY e {
    x = TYPE[2,8,8,3] parameter(0)
    w = TYPE[3,3,3,4] parameter(1)
    b = TYPE[4] parameter(2)
    conv = TYPE[2,8,8,4] convolution(x, w),
      window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f
    bb = TYPE[2,8,8,4] broadcast(b), dimensions={3}
    sum = TYPE[2,8,8,4] add(conv, bb)
    zero = TYPE[] constant(0)
    zeros = TYPE[2,8,8,4] broadcast(zero), dimensions={}
    ROOT relu = TYPE[2,8,8,4] maximum(sum, zeros)
  })"},
      {"ForwardRelu", Expect::kFpropWithEpilogue, R"(
  ENTRY e {
    x = TYPE[2,8,8,3] parameter(0)
    w = TYPE[3,3,3,4] parameter(1)
    conv = TYPE[2,8,8,4] convolution(x, w),
      window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f
    zero = TYPE[] constant(0)
    zeros = TYPE[2,8,8,4] broadcast(zero), dimensions={}
    ROOT relu = TYPE[2,8,8,4] maximum(conv, zeros)
  })"},
      {"ForwardBiasRelu6", Expect::kFpropWithEpilogue, R"(
  ENTRY e {
    x = TYPE[2,8,8,3] parameter(0)
    w = TYPE[3,3,3,4] parameter(1)
    b = TYPE[4] parameter(2)
    conv = TYPE[2,8,8,4] convolution(x, w),
      window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f
    bb = TYPE[2,8,8,4] broadcast(b), dimensions={3}
    sum = TYPE[2,8,8,4] add(conv, bb)
    zero = TYPE[] constant(0)
    zeros = TYPE[2,8,8,4] broadcast(zero), dimensions={}
    relu = TYPE[2,8,8,4] maximum(sum, zeros)
    six = TYPE[] constant(6)
    sixes = TYPE[2,8,8,4] broadcast(six), dimensions={}
    ROOT relu6 = TYPE[2,8,8,4] minimum(relu, sixes)
  })"},
      {"ForwardBiasClamp", Expect::kFpropWithEpilogue, R"(
  ENTRY e {
    x = TYPE[2,8,8,3] parameter(0)
    w = TYPE[3,3,3,4] parameter(1)
    b = TYPE[4] parameter(2)
    conv = TYPE[2,8,8,4] convolution(x, w),
      window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f
    bb = TYPE[2,8,8,4] broadcast(b), dimensions={3}
    sum = TYPE[2,8,8,4] add(conv, bb)
    lo = TYPE[] constant(-0.5)
    hi = TYPE[] constant(2)
    ROOT clamp = TYPE[2,8,8,4] clamp(lo, sum, hi)
  })"},
      // What hipDNN's engines do not fuse stays outside of the graph: the
      // convolution alone goes to hipDNN.
      {"ForwardBiasWithoutActivation", Expect::kFprop, R"(
  ENTRY e {
    x = TYPE[2,8,8,3] parameter(0)
    w = TYPE[3,3,3,4] parameter(1)
    b = TYPE[4] parameter(2)
    conv = TYPE[2,8,8,4] convolution(x, w),
      window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f
    bb = TYPE[2,8,8,4] broadcast(b), dimensions={3}
    ROOT sum = TYPE[2,8,8,4] add(conv, bb)
  })"},
      {"ForwardTanh", Expect::kFprop, R"(
  ENTRY e {
    x = TYPE[2,8,8,3] parameter(0)
    w = TYPE[3,3,3,4] parameter(1)
    conv = TYPE[2,8,8,4] convolution(x, w),
      window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f
    ROOT tanh = TYPE[2,8,8,4] tanh(conv)
  })"},
      // hipDNN has engines for cross-correlation only: a convolution with a
      // reversed window keeps its MIOpen path.
      {"ForwardReversedWindow", Expect::kMIOpenUnverified, R"(
  ENTRY e {
    x = TYPE[2,8,8,3] parameter(0)
    w = TYPE[3,3,3,4] parameter(1)
    ROOT conv = TYPE[2,8,8,4] convolution(x, w),
      window={size=3x3 pad=1_1x1_1 rhs_reversal=1x1},
      dim_labels=b01f_01io->b01f
  })"},
  };
}

struct TypeCase {
  std::string hlo_type;
  ErrorSpec error;
};

class HipDnnConvolutionTest
    : public HloInterpreterReferenceMixin<HloPjRtGpuTestBase> {
 protected:
  void SetUp() override {
    // Null if XLA was built without hipDNN. The tests of what happens without
    // a usable hipDNN run then as well.
    hipdnn_ = HipDnnForTest(stream_executor_platform_id());
  }

  // Whether hipDNN can run convolutions on this device: XLA was built with
  // it, the backend library loads and it has its MIOpen provider. The tests
  // that need it skip otherwise, and FallsBackToMIOpen covers exactly that
  // situation.
  bool HipDnnRunsConvolutions(std::string* reason) {
    const std::optional<std::string> unavailable =
        HipDnnUnavailableReason(hipdnn_, "miopen");
    if (unavailable.has_value()) {
      *reason = *unavailable;
      return false;
    }
    return true;
  }

  // The counters of the device's hipDNN. Without one nothing is counted.
  se::gpu::HipDnnStats Stats() const {
    return hipdnn_ != nullptr ? hipdnn_->stats() : se::gpu::HipDnnStats();
  }

  // With `measure` the compiler times hipDNN's engines, as it does where it
  // autotunes: which engine runs a graph, and whether an epilogue is fused,
  // then depends on the device. Without it hipDNN's heuristic decides, and
  // what a module is compiled to is the same everywhere.
  HloModuleConfig Config(bool enable_hipdnn, bool measure = true) const {
    HloModuleConfig config = GetModuleConfigForTest();
    config.mutable_debug_options().set_xla_gpu_enable_hipdnn(enable_hipdnn);
    if (!measure) {
      config.mutable_debug_options().set_xla_gpu_autotune_level(0);
    }
    return config;
  }

  static std::string WithType(absl::string_view hlo, absl::string_view type) {
    return absl::StrReplaceAll(hlo, {{"TYPE", type}});
  }

  // Compiles `hlo` and reports what runs its convolutions.
  absl::StatusOr<ConvolutionBackends> CompiledBackends(
      absl::string_view hlo, const HloModuleConfig& config,
      std::string* optimized_hlo = nullptr) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                          GetOptimizedModule(hlo, config));
    if (optimized_hlo != nullptr) {
      *optimized_hlo = module->ToString();
    }
    return CountConvolutionBackends(*module);
  }

  // Compiles `hlo` with hipDNN enabled, checks that its convolution runs
  // where `expect` says, runs it and compares the result with the interpreter,
  // and checks that hipDNN executed a graph exactly when it should have.
  void RunAndCheck(absl::string_view hlo, Expect expect, const ErrorSpec& error,
                   HloModuleConfig config) {
    std::string optimized_hlo;
    ASSERT_OK_AND_ASSIGN(const ConvolutionBackends backends,
                         CompiledBackends(hlo, config, &optimized_hlo));
    SCOPED_TRACE(optimized_hlo);
    EXPECT_EQ(backends.unlowered, 0);
    const bool through_hipdnn =
        expect != Expect::kMIOpen && expect != Expect::kMIOpenUnverified;
    EXPECT_EQ(backends.hipdnn(), through_hipdnn ? 1 : 0);
    EXPECT_EQ(backends.miopen, through_hipdnn ? 0 : 1);
    EXPECT_EQ(backends.hipdnn_fprop,
              expect == Expect::kFprop || expect == Expect::kFpropWithEpilogue
                  ? 1
                  : 0);
    EXPECT_EQ(backends.hipdnn_dgrad, expect == Expect::kDgrad ? 1 : 0);
    EXPECT_EQ(backends.hipdnn_wgrad, expect == Expect::kWgrad ? 1 : 0);
    if (expect == Expect::kFpropWithEpilogue &&
        IsHipDnnMeasurementEnabled(config.debug_options())) {
      // The epilogue is fused if that is not slower than leaving it to XLA.
      EXPECT_LE(backends.hipdnn_with_epilogue, 1);
    } else {
      EXPECT_EQ(backends.hipdnn_with_epilogue,
                expect == Expect::kFpropWithEpilogue ? 1 : 0);
    }

    const se::gpu::HipDnnStats before = Stats();
    if (expect == Expect::kMIOpenUnverified) {
      HloModuleConfig config_without_hipdnn = config;
      config_without_hipdnn.mutable_debug_options().set_xla_gpu_enable_hipdnn(
          false);
      EXPECT_TRUE(RunAndCompareTwoModules(hlo, hlo, config,
                                          config_without_hipdnn, error));
    } else {
      ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                           ParseAndReturnVerifiedModule(hlo, config));
      EXPECT_TRUE(RunAndCompare(std::move(module), error));
    }
    const se::gpu::HipDnnStats after = Stats();
    if (through_hipdnn) {
      EXPECT_GT(after.graphs_loaded, before.graphs_loaded);
      EXPECT_GT(after.executions, before.executions);
    } else {
      EXPECT_EQ(after.graphs_loaded, before.graphs_loaded);
      EXPECT_EQ(after.executions, before.executions);
    }
  }

  // Runs `module` on the device without looking at the result.
  absl::Status ExecuteWithFakeArguments(std::unique_ptr<HloModule> module) {
    ABSL_ASSIGN_OR_RETURN(const std::vector<Literal> arguments,
                          MakeFakeArguments(module.get()));
    std::vector<const Literal*> argument_pointers;
    for (const Literal& argument : arguments) {
      argument_pointers.push_back(&argument);
    }
    return Execute(std::move(module), argument_pointers).status();
  }

  se::gpu::HipDnn* hipdnn_ = nullptr;
};

class HipDnnConvolutionCaseTest
    : public HipDnnConvolutionTest,
      public ::testing::WithParamInterface<ConvCase> {};

// What a convolution of `conv_case` with elements of `type` is expected to
// run with.
Expect ExpectFor(const ConvCase& conv_case, const TypeCase& type) {
  if (type.hlo_type == "bf16" &&
      conv_case.expect == Expect::kFpropWithEpilogue) {
    // XLA computes a bf16 bias and rectifier in f32, between converts, which
    // is not the epilogue hipDNN fuses: the convolution goes to hipDNN alone.
    return Expect::kFprop;
  }
  return conv_case.expect;
}

std::vector<TypeCase> TypeCases() {
  return {TypeCase{"f32", ErrorSpec{1e-3, 1e-3}},
          TypeCase{"f16", ErrorSpec{5e-2, 5e-2}},
          TypeCase{"bf16", ErrorSpec{2e-1, 2e-1}}};
}

// What hipDNN's heuristic sends where: without measurements every graph
// hipDNN takes runs through it, epilogue included.
TEST_P(HipDnnConvolutionCaseTest, RunsWhereExpectedAndMatchesReference) {
  std::string reason;
  if (!HipDnnRunsConvolutions(&reason)) {
    GTEST_SKIP() << reason;
  }
  const ConvCase& conv_case = GetParam();
  for (const TypeCase& type : TypeCases()) {
    SCOPED_TRACE(type.hlo_type);
    RunAndCheck(WithType(conv_case.hlo, type.hlo_type),
                ExpectFor(conv_case, type), type.error,
                Config(/*enable_hipdnn=*/true, /*measure=*/false));
  }
}

// The same cases the way a compilation runs by default: the engines are
// timed, a channels-last convolution keeps its layout, and an epilogue is
// fused where that is not slower. Whatever is chosen computes the same.
TEST_P(HipDnnConvolutionCaseTest, MeasuredChoicesMatchReference) {
  std::string reason;
  if (!HipDnnRunsConvolutions(&reason)) {
    GTEST_SKIP() << reason;
  }
  const ConvCase& conv_case = GetParam();
  for (const TypeCase& type : TypeCases()) {
    SCOPED_TRACE(type.hlo_type);
    RunAndCheck(WithType(conv_case.hlo, type.hlo_type),
                ExpectFor(conv_case, type), type.error,
                Config(/*enable_hipdnn=*/true, /*measure=*/true));
  }
}

// The same cases with the memory layout XLA uses for convolutions on ROCm when
// asked for channels-last.
TEST_P(HipDnnConvolutionCaseTest, ChannelsLastLayout) {
  std::string reason;
  if (!HipDnnRunsConvolutions(&reason)) {
    GTEST_SKIP() << reason;
  }
  const ConvCase& conv_case = GetParam();
  for (const bool measure : {false, true}) {
    SCOPED_TRACE(measure ? "measured" : "not measured");
    HloModuleConfig config = Config(/*enable_hipdnn=*/true, measure);
    config.mutable_debug_options().set_xla_gpu_force_conv_nhwc(true);
    RunAndCheck(WithType(conv_case.hlo, "f32"), conv_case.expect,
                ErrorSpec{1e-3, 1e-3}, config);
  }
}

// And channels-first, which a program can ask for as well.
TEST_P(HipDnnConvolutionCaseTest, ChannelsFirstLayout) {
  std::string reason;
  if (!HipDnnRunsConvolutions(&reason)) {
    GTEST_SKIP() << reason;
  }
  const ConvCase& conv_case = GetParam();
  HloModuleConfig config = Config(/*enable_hipdnn=*/true, /*measure=*/true);
  config.mutable_debug_options().set_xla_gpu_force_conv_nchw(true);
  RunAndCheck(WithType(conv_case.hlo, "f32"), conv_case.expect,
              ErrorSpec{1e-3, 1e-3}, config);
}

// Without the flag nothing reaches hipDNN: every convolution is an MIOpen
// custom call, exactly as before, and hipDNN's counters do not move.
TEST_P(HipDnnConvolutionCaseTest, FlagOffKeepsMIOpen) {
  const ConvCase& conv_case = GetParam();
  const std::string hlo = WithType(conv_case.hlo, "f32");
  const HloModuleConfig config = Config(/*enable_hipdnn=*/false);
  std::string optimized_hlo;
  ASSERT_OK_AND_ASSIGN(const ConvolutionBackends backends,
                       CompiledBackends(hlo, config, &optimized_hlo));
  SCOPED_TRACE(optimized_hlo);
  EXPECT_EQ(backends.hipdnn(), 0);
  EXPECT_EQ(backends.miopen, 1);
  EXPECT_EQ(backends.unlowered, 0);

  const se::gpu::HipDnnStats before = Stats();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hlo, config));
  if (conv_case.expect == Expect::kMIOpenUnverified) {
    EXPECT_OK(ExecuteWithFakeArguments(std::move(module)));
  } else {
    EXPECT_TRUE(RunAndCompare(std::move(module), ErrorSpec{1e-3, 1e-3}));
  }
  const se::gpu::HipDnnStats after = Stats();
  EXPECT_EQ(after.plans_built, before.plans_built);
  EXPECT_EQ(after.graphs_loaded, before.graphs_loaded);
  EXPECT_EQ(after.executions, before.executions);
}

// When hipDNN cannot run convolutions on the machine (the backend library or
// its MIOpen provider is missing, or it has no engine for anything), enabling
// it changes nothing: every convolution stays with MIOpen and still computes
// the right thing. Run with HIPDNN_PLUGIN_DIR or HIPDNN_BACKEND_LIBRARY_PATH
// pointing somewhere useless to exercise it.
TEST_P(HipDnnConvolutionCaseTest, FallsBackToMIOpenWithoutUsableHipDnn) {
  std::string reason;
  if (HipDnnRunsConvolutions(&reason)) {
    GTEST_SKIP() << "hipDNN runs convolutions on this machine, so there is "
                    "nothing to fall back from.";
  }
  const ConvCase& conv_case = GetParam();
  const std::string hlo = WithType(conv_case.hlo, "f32");
  const HloModuleConfig config = Config(/*enable_hipdnn=*/true);
  std::string optimized_hlo;
  ASSERT_OK_AND_ASSIGN(const ConvolutionBackends backends,
                       CompiledBackends(hlo, config, &optimized_hlo));
  SCOPED_TRACE(optimized_hlo);
  SCOPED_TRACE(reason);
  EXPECT_EQ(backends.hipdnn(), 0);
  EXPECT_EQ(backends.miopen, 1);
  EXPECT_EQ(backends.unlowered, 0);

  const se::gpu::HipDnnStats before = Stats();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hlo, config));
  if (conv_case.expect == Expect::kMIOpenUnverified) {
    EXPECT_OK(ExecuteWithFakeArguments(std::move(module)));
  } else {
    EXPECT_TRUE(RunAndCompare(std::move(module), ErrorSpec{1e-3, 1e-3}));
  }
  const se::gpu::HipDnnStats after = Stats();
  EXPECT_EQ(after.graphs_loaded, before.graphs_loaded);
  EXPECT_EQ(after.executions, before.executions);
}

INSTANTIATE_TEST_SUITE_P(All, HipDnnConvolutionCaseTest,
                         ::testing::ValuesIn(ConvCases()),
                         [](const ::testing::TestParamInfo<ConvCase>& info) {
                           return info.param.name;
                         });

// Returns the hipDNN fusions of `module`.
std::vector<const HloFusionInstruction*> HipDnnFusions(
    const HloModule& module) {
  std::vector<const HloFusionInstruction*> fusions;
  for (const HloComputation* computation : module.computations()) {
    if (computation->IsFusionComputation()) {
      continue;
    }
    for (const HloInstruction* hlo : computation->instructions()) {
      if (IsCudnnFusion(*hlo)) {
        fusions.push_back(Cast<HloFusionInstruction>(hlo));
      }
    }
  }
  return fusions;
}

int64_t PlanId(const HloFusionInstruction& fusion) {
  return fusion.backend_config<GpuBackendConfig>()
      ->fusion_backend_config()
      .cudnn_fusion_config()
      .plan_id();
}

// A forward convolution with bias and rectifier, its input gradient and its
// filter gradient in one module: what one training step of a layer needs.
constexpr absl::string_view kLayerAndGradients = R"(
  ENTRY e {
    x = f32[2,8,8,3] parameter(0)
    w = f32[3,3,3,4] parameter(1)
    b = f32[4] parameter(2)
    dy = f32[2,8,8,4] parameter(3)
    conv = f32[2,8,8,4] convolution(x, w),
      window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f
    bb = f32[2,8,8,4] broadcast(b), dimensions={3}
    sum = f32[2,8,8,4] add(conv, bb)
    zero = f32[] constant(0)
    zeros = f32[2,8,8,4] broadcast(zero), dimensions={}
    y = f32[2,8,8,4] maximum(sum, zeros)
    rev = f32[3,3,3,4] reverse(w), dimensions={0,1}
    dx = f32[2,8,8,3] convolution(dy, rev),
      window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01oi->b01f
    dw = f32[3,3,3,4] convolution(x, dy),
      window={size=8x8 pad=1_1x1_1}, dim_labels=f01b_i01o->01bf
    ROOT result = (f32[2,8,8,4], f32[2,8,8,3], f32[3,3,3,4]) tuple(y, dx, dw)
  })";

TEST_F(HipDnnConvolutionTest, SeveralConvolutionsInOneModule) {
  std::string reason;
  if (!HipDnnRunsConvolutions(&reason)) {
    GTEST_SKIP() << reason;
  }
  const HloModuleConfig config =
      Config(/*enable_hipdnn=*/true, /*measure=*/false);
  std::string optimized_hlo;
  ASSERT_OK_AND_ASSIGN(
      const ConvolutionBackends backends,
      CompiledBackends(kLayerAndGradients, config, &optimized_hlo));
  SCOPED_TRACE(optimized_hlo);
  EXPECT_EQ(backends.hipdnn_fprop, 1);
  EXPECT_EQ(backends.hipdnn_with_epilogue, 1);
  EXPECT_EQ(backends.hipdnn_dgrad, 1);
  EXPECT_EQ(backends.hipdnn_wgrad, 1);
  EXPECT_EQ(backends.miopen, 0);

  const se::gpu::HipDnnStats before = Stats();
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> module,
      ParseAndReturnVerifiedModule(kLayerAndGradients, config));
  EXPECT_TRUE(RunAndCompare(std::move(module), ErrorSpec{1e-3, 1e-3}));
  const se::gpu::HipDnnStats after = Stats();
  EXPECT_EQ(after.graphs_loaded, before.graphs_loaded + 3);
  EXPECT_EQ(after.executions, before.executions + 3);
}

// Two convolutions with the same shapes share one compiled graph, and one
// convolution may read the same buffer twice.
TEST_F(HipDnnConvolutionTest, IdenticalConvolutionsAndAliasedOperands) {
  std::string reason;
  if (!HipDnnRunsConvolutions(&reason)) {
    GTEST_SKIP() << reason;
  }
  constexpr absl::string_view kHlo = R"(
  ENTRY e {
    x = f32[2,8,8,4] parameter(0)
    w = f32[3,3,4,4] parameter(1)
    first = f32[2,8,8,4] convolution(x, w),
      window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f
    second = f32[2,8,8,4] convolution(first, w),
      window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f
    square = f32[4,4,4,4] parameter(2)
    aliased = f32[4,2,2,4] convolution(square, square),
      window={size=4x4 pad=1_0x1_0}, dim_labels=b01f_01io->b01f
    ROOT result = (f32[2,8,8,4], f32[4,2,2,4]) tuple(second, aliased)
  })";
  const HloModuleConfig config = Config(/*enable_hipdnn=*/true);
  std::string optimized_hlo;
  ASSERT_OK_AND_ASSIGN(const ConvolutionBackends backends,
                       CompiledBackends(kHlo, config, &optimized_hlo));
  SCOPED_TRACE(optimized_hlo);
  EXPECT_EQ(backends.hipdnn(), 3);
  EXPECT_EQ(backends.miopen, 0);

  const se::gpu::HipDnnStats before = Stats();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo, config));
  EXPECT_TRUE(RunAndCompare(std::move(module), ErrorSpec{1e-3, 1e-3}));
  const se::gpu::HipDnnStats after = Stats();
  EXPECT_EQ(after.executions, before.executions + 3);
}

// One executable can be run again and again; every run goes through hipDNN.
TEST_F(HipDnnConvolutionTest, RepeatedExecution) {
  std::string reason;
  if (!HipDnnRunsConvolutions(&reason)) {
    GTEST_SKIP() << reason;
  }
  const HloModuleConfig config = Config(/*enable_hipdnn=*/true);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> module,
      ParseAndReturnVerifiedModule(kLayerAndGradients, config));
  ASSERT_OK_AND_ASSIGN(const std::vector<Literal> arguments,
                       MakeFakeArguments(module.get()));
  std::vector<const Literal*> argument_pointers;
  for (const Literal& argument : arguments) {
    argument_pointers.push_back(&argument);
  }
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<OpaqueExecutable> executable,
      CreateExecutable(std::move(module), /*run_hlo_passes=*/true));

  const se::gpu::HipDnnStats before = Stats();
  ASSERT_OK_AND_ASSIGN(
      const Literal first,
      test_runner().ExecuteWithExecutable(executable.get(), argument_pointers));
  constexpr int kRepeats = 5;
  for (int i = 0; i < kRepeats; ++i) {
    ASSERT_OK_AND_ASSIGN(const Literal again,
                         test_runner().ExecuteWithExecutable(
                             executable.get(), argument_pointers));
    // The plans do not change between runs, so neither do the results.
    EXPECT_EQ(first, again);
  }
  const se::gpu::HipDnnStats after = Stats();
  // The graphs are loaded once, when the executable first runs.
  EXPECT_EQ(after.graphs_loaded, before.graphs_loaded + 3);
  EXPECT_EQ(after.executions, before.executions + 3 * (kRepeats + 1));
}

// With autotuning the engine of a graph is the one that ran it fastest while
// the module was compiled. hipDNN remembers it: a graph is measured once.
TEST_F(HipDnnConvolutionTest, EnginesAreChosenByMeasurement) {
  std::string reason;
  if (!HipDnnRunsConvolutions(&reason)) {
    GTEST_SKIP() << reason;
  }
  const HloModuleConfig config = Config(/*enable_hipdnn=*/true);
  const se::gpu::HipDnnStats before = Stats();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> optimized,
                       GetOptimizedModule(kLayerAndGradients, config));
  const se::gpu::HipDnnStats compiled = Stats();
  // The three convolutions of the module, here or in a test that ran before.
  EXPECT_GE(compiled.graphs_measured, 3);
  // What ran for the measurements is not what ran for a program.
  EXPECT_EQ(compiled.executions, before.executions);

  const std::vector<const HloFusionInstruction*> fusions =
      HipDnnFusions(*optimized);
  ASSERT_EQ(fusions.size(), 3);
  for (const HloFusionInstruction* fusion : fusions) {
    SCOPED_TRACE(fusion->ToString());
    ASSERT_OK_AND_ASSIGN(const se::gpu::HipDnnGraphSpec spec,
                         HipDnnConvFusionSpec(*fusion));
    se::gpu::HipDnnPlanRequest request;
    request.measure = true;
    ASSERT_OK_AND_ASSIGN(const se::gpu::HipDnnPlanInfo plan,
                         hipdnn_->Probe(spec, request));
    EXPECT_THAT(
        plan.engine_name,
        ::testing::AnyOf("MIOPEN_ENGINE", "MIOPEN_ENGINE_DETERMINISTIC"));
    EXPECT_EQ(PlanId(*fusion), plan.engine_id);
    ASSERT_TRUE(plan.execution_ms.has_value());
    EXPECT_GT(*plan.execution_ms, 0);
  }
  EXPECT_EQ(Stats().graphs_measured, compiled.graphs_measured);

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> module,
      ParseAndReturnVerifiedModule(kLayerAndGradients, config));
  EXPECT_TRUE(RunAndCompare(std::move(module), ErrorSpec{1e-3, 1e-3}));
}

// What hipDNN measures for a module is kept in the autotune cache directory of
// the module, if it has one, the way the mode of the cache says. A graph the
// process has measured is not measured again, with or without a directory, so
// every compilation here has a convolution of its own. That a later process
// takes its engines from the directory is tested where a second hipDNN can be
// created (rocm_hipdnn_test).
TEST_F(HipDnnConvolutionTest, MeasurementsAreKeptInTheAutotuneCache) {
  std::string reason;
  if (!HipDnnRunsConvolutions(&reason)) {
    GTEST_SKIP() << reason;
  }
  ASSERT_OK_AND_ASSIGN(
      const tsl::testing::TemporaryDirectory directory,
      tsl::testing::TemporaryDirectory::CreateForCurrentTestcase());
  auto hlo = [](int batch) {
    return absl::StrReplaceAll(R"(
  ENTRY e {
    x = f32[BATCH,5,9,7] parameter(0)
    w = f32[6,5,3,3] parameter(1)
    ROOT conv = f32[BATCH,6,9,7] convolution(x, w),
      window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_oi01->bf01
  })",
                               {{"BATCH", absl::StrCat(batch)}});
  };
  // The entries hipDNN keeps: in a directory of their own, next to what the
  // autotuner keeps.
  auto kept = [&]() {
    std::vector<std::string> files;
    tsl::Env::Default()
        ->GetChildren(tsl::io::JoinPath(directory.path(), "hipdnn"), &files)
        .IgnoreError();
    return files;
  };
  // Compiles the convolution with `batch` and returns how many graphs that
  // measured.
  auto measured_for = [&](int batch, const HloModuleConfig& config) {
    const se::gpu::HipDnnStats before = Stats();
    EXPECT_OK(GetOptimizedModule(hlo(batch), config));
    return Stats().graphs_measured - before.graphs_measured;
  };

  // No directory: measured, and kept nowhere.
  HloModuleConfig config = Config(/*enable_hipdnn=*/true);
  EXPECT_EQ(measured_for(3, config), 1);
  EXPECT_THAT(kept(), ::testing::IsEmpty());

  // With one: measured and kept.
  config.mutable_debug_options().set_xla_autotune_cache_dir(directory.path());
  EXPECT_EQ(measured_for(4, config), 1);
  EXPECT_THAT(kept(), ::testing::ElementsAre(
                          ::testing::AllOf(::testing::StartsWith("conv_fprop_"),
                                           ::testing::EndsWith(".textproto"))));
  // What the process has measured is not written again for another module.
  EXPECT_EQ(measured_for(4, config), 0);

  // A cache that is only read is not added to.
  config.mutable_debug_options().set_xla_autotune_cache_mode(
      DebugOptions::AUTOTUNE_CACHE_MODE_READ);
  EXPECT_EQ(measured_for(5, config), 1);
  EXPECT_THAT(kept(), ::testing::SizeIs(1));

  // The flags the autotune cache had before still say where it is.
  HloModuleConfig deprecated = Config(/*enable_hipdnn=*/true);
  deprecated.mutable_debug_options().set_xla_gpu_per_fusion_autotune_cache_dir(
      directory.path());
  deprecated.mutable_debug_options()
      .set_xla_gpu_experimental_autotune_cache_mode(
          DebugOptions::AUTOTUNE_CACHE_MODE_WRITE_ONLY);
  EXPECT_EQ(measured_for(6, deprecated), 1);
  EXPECT_THAT(kept(), ::testing::SizeIs(2));

  // A compilation that does not measure has nothing to keep.
  HloModuleConfig unmeasured =
      Config(/*enable_hipdnn=*/true, /*measure=*/false);
  unmeasured.mutable_debug_options().set_xla_autotune_cache_dir(
      directory.path());
  EXPECT_EQ(measured_for(7, unmeasured), 0);
  EXPECT_THAT(kept(), ::testing::SizeIs(2));

  // The module compiles to hipDNN and computes the convolution as before.
  config.mutable_debug_options().set_xla_autotune_cache_mode(
      DebugOptions::AUTOTUNE_CACHE_MODE_UPDATE);
  RunAndCheck(hlo(4), Expect::kFprop, ErrorSpec{1e-3, 1e-3}, config);
}

// With --xla_gpu_deterministic_ops the plans come from hipDNN's deterministic
// convolution engine, and two compilations of the module compute the same
// bits. Without autotuning they come from the engine hipDNN's heuristic ranks
// first.
TEST_F(HipDnnConvolutionTest, DeterministicOpsSelectTheDeterministicEngine) {
  std::string reason;
  if (!HipDnnRunsConvolutions(&reason)) {
    GTEST_SKIP() << reason;
  }
  HloModuleConfig config = Config(/*enable_hipdnn=*/true, /*measure=*/false);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> default_module,
                       GetOptimizedModule(kLayerAndGradients, config));
  config.mutable_debug_options().set_xla_gpu_deterministic_ops(true);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> deterministic_module,
                       GetOptimizedModule(kLayerAndGradients, config));

  const std::vector<const HloFusionInstruction*> default_fusions =
      HipDnnFusions(*default_module);
  const std::vector<const HloFusionInstruction*> deterministic_fusions =
      HipDnnFusions(*deterministic_module);
  ASSERT_EQ(default_fusions.size(), 3);
  ASSERT_EQ(deterministic_fusions.size(), 3);
  for (const HloFusionInstruction* fusion : deterministic_fusions) {
    SCOPED_TRACE(fusion->ToString());
    ASSERT_OK_AND_ASSIGN(const se::gpu::HipDnnGraphSpec spec,
                         HipDnnConvFusionSpec(*fusion));
    se::gpu::HipDnnPlanRequest request;
    request.require_determinism = true;
    ASSERT_OK_AND_ASSIGN(const se::gpu::HipDnnPlanInfo plan,
                         hipdnn_->Probe(spec, request));
    EXPECT_EQ(plan.engine_name, "MIOPEN_ENGINE_DETERMINISTIC");
    EXPECT_EQ(PlanId(*fusion), plan.engine_id);
  }
  for (const HloFusionInstruction* fusion : default_fusions) {
    SCOPED_TRACE(fusion->ToString());
    ASSERT_OK_AND_ASSIGN(const se::gpu::HipDnnGraphSpec spec,
                         HipDnnConvFusionSpec(*fusion));
    ASSERT_OK_AND_ASSIGN(const se::gpu::HipDnnPlanInfo plan,
                         hipdnn_->Probe(spec, {}));
    EXPECT_EQ(plan.engine_name, "MIOPEN_ENGINE");
    EXPECT_EQ(PlanId(*fusion), plan.engine_id);
  }

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> module,
      ParseAndReturnVerifiedModule(kLayerAndGradients, config));
  ASSERT_OK_AND_ASSIGN(const std::vector<Literal> arguments,
                       MakeFakeArguments(module.get()));
  std::vector<const Literal*> argument_pointers;
  for (const Literal& argument : arguments) {
    argument_pointers.push_back(&argument);
  }
  ASSERT_OK_AND_ASSIGN(const Literal first,
                       Execute(module->Clone(), argument_pointers));
  ASSERT_OK_AND_ASSIGN(const Literal second,
                       Execute(module->Clone(), argument_pointers));
  EXPECT_EQ(first, second);
  EXPECT_TRUE(RunAndCompare(std::move(module), ErrorSpec{1e-3, 1e-3}));
}

// The workspace a fusion reserves is the one the plan of its engine needs: the
// graph that is loaded at run time checks the buffer it is handed against it.
// The modules of the cuDNN fusion tests (cudnn_test.cc), whose convolution
// arrives in a DNN-library graph fusion. Only the graph library of the backend
// can run such a fusion: there is no MIOpen form to go back to, so what hipDNN
// cannot run is an error that says so.
TEST_F(HipDnnConvolutionTest, FusionGivenToTheCompilerRunsThroughHipDnn) {
  std::string reason;
  if (!HipDnnRunsConvolutions(&reason)) {
    GTEST_SKIP() << reason;
  }
  const HloModuleConfig config = Config(/*enable_hipdnn=*/true);
  ASSERT_OK_AND_ASSIGN(const ConvolutionBackends backends,
                       CompiledBackends(kConvFpropReluNhwcFusionHlo, config));
  EXPECT_EQ(backends.hipdnn_fprop, 1);
  EXPECT_EQ(backends.hipdnn_with_epilogue, 1);
  EXPECT_EQ(backends.miopen, 0);

  const se::gpu::HipDnnStats before = Stats();
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> module,
      ParseAndReturnVerifiedModule(kConvFpropReluNhwcFusionHlo, config));
  EXPECT_TRUE(RunAndCompare(std::move(module),
                            ErrorSpec{/*aabs=*/1e-3, /*arel=*/1e-5}));
  const se::gpu::HipDnnStats after = Stats();
  EXPECT_GT(after.graphs_loaded, before.graphs_loaded);
  EXPECT_GT(after.executions, before.executions);
}

TEST_F(HipDnnConvolutionTest, FusionGivenToTheCompilerNeedsTheFlag) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> module,
      ParseAndReturnVerifiedModule(kConvFpropReluNhwcFusionHlo,
                                   Config(/*enable_hipdnn=*/false)));
  const se::gpu::HipDnnStats before = Stats();
  EXPECT_THAT(
      ExecuteWithFakeArguments(std::move(module)),
      absl_testing::StatusIs(absl::StatusCode::kFailedPrecondition,
                             HasSubstr("--xla_gpu_enable_hipdnn=true")));
  EXPECT_EQ(Stats().plans_built, before.plans_built);
}

TEST_F(HipDnnConvolutionTest, FusionGivenToTheCompilerReportsUnusableHipDnn) {
  std::string reason;
  if (HipDnnRunsConvolutions(&reason)) {
    GTEST_SKIP() << "hipDNN runs convolutions on this machine.";
  }
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> module,
      ParseAndReturnVerifiedModule(kConvFpropReluNhwcFusionHlo,
                                   Config(/*enable_hipdnn=*/true)));
  const absl::Status status = ExecuteWithFakeArguments(std::move(module));
  EXPECT_FALSE(status.ok());
  // The error names the fusion and says what is wrong with hipDNN.
  EXPECT_THAT(status.message(),
              ::testing::AllOf(
                  HasSubstr("is a DNN-library graph fusion"),
                  ::testing::AnyOf(HasSubstr("hipDNN cannot be used"),
                                   HasSubstr("hipDNN has no execution plan"))));
  EXPECT_EQ(Stats().executions, 0);
}

TEST_F(HipDnnConvolutionTest, FusionsHipDnnHasNoGraphForAreErrors) {
  std::string reason;
  if (!HipDnnRunsConvolutions(&reason)) {
    GTEST_SKIP() << reason;
  }
  // hipDNN fuses a rectifier with a forward convolution only.
  for (absl::string_view hlo :
       {kConvWgradReluNhwcFusionHlo, kConvDgradReluNhwcFusionHlo}) {
    SCOPED_TRACE(hlo);
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<VerifiedHloModule> module,
        ParseAndReturnVerifiedModule(hlo, Config(/*enable_hipdnn=*/true)));
    const se::gpu::HipDnnStats before = Stats();
    EXPECT_THAT(
        ExecuteWithFakeArguments(std::move(module)),
        absl_testing::StatusIs(
            absl::StatusCode::kUnimplemented,
            ::testing::AllOf(HasSubstr("is a DNN-library graph fusion"),
                             HasSubstr("hipDNN has no graph for what"))));
    EXPECT_EQ(Stats().executions, before.executions);
  }
}

TEST_F(HipDnnConvolutionTest, FusionsReserveTheWorkspaceOfTheirPlan) {
  std::string reason;
  if (!HipDnnRunsConvolutions(&reason)) {
    GTEST_SKIP() << reason;
  }
  const HloModuleConfig config = Config(/*enable_hipdnn=*/true);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       GetOptimizedModule(kLayerAndGradients, config));
  const std::vector<const HloFusionInstruction*> fusions =
      HipDnnFusions(*module);
  ASSERT_EQ(fusions.size(), 3);
  for (const HloFusionInstruction* fusion : fusions) {
    SCOPED_TRACE(fusion->ToString());
    ASSERT_OK_AND_ASSIGN(const se::gpu::HipDnnGraphSpec spec,
                         HipDnnConvFusionSpec(*fusion));
    se::gpu::HipDnnPlanRequest request;
    request.engine_id = PlanId(*fusion);
    ASSERT_OK_AND_ASSIGN(const se::gpu::HipDnnPlanInfo plan,
                         hipdnn_->Probe(spec, request));
    const HloInstruction* root = fusion->fused_expression_root();
    const int64_t reserved =
        IsWorkspaceAllocationRoot(*root)
            ? ShapeUtil::ByteSizeOf(root->operands().back()->shape())
            : 0;
    EXPECT_EQ(reserved, plan.workspace_size);
  }
}

}  // namespace
}  // namespace gpu
}  // namespace xla
