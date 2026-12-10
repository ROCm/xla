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

// Tests of what the compiler for AMD GPUs makes of convolutions: custom calls
// that MIOpen runs, or, with --xla_gpu_enable_hipdnn, cuDNN fusions, which
// hipDNN compiles and runs on ROCm devices.

#include "xla/backends/gpu/amdgpu_compiler.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "xla/backends/gpu/tests/hlo_pjrt_gpu_test_base.h"
#include "xla/error_spec.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/primitive_util.h"
#include "xla/service/compiler.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/cublas_cudnn.h"
#include "xla/service/gpu/ir_emission_utils.h"
#include "xla/service/gpu_topology.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_module_config.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/dnn.h"
#include "xla/tests/hlo_interpreter_reference_mixin.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
namespace {

using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::SizeIs;

// Convolutions of the element type $0, as a model has them before XLA
// optimizes it.

// A forward convolution: [2,8,12,14] * [16,8,3,3] -> [2,16,12,14].
constexpr absl::string_view kForwardConvolution = R"(
  ENTRY main {
    input = $0[2,8,12,14] parameter(0)
    filter = $0[16,8,3,3] parameter(1)
    ROOT conv = $0[2,16,12,14] convolution(input, filter),
      window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_oi01->bf01
  })";

// The gradient of it with respect to its input.
constexpr absl::string_view kBackwardInputConvolution = R"(
  ENTRY main {
    gradients = $0[2,16,12,14] parameter(0)
    filter = $0[16,8,3,3] parameter(1)
    reverse = $0[16,8,3,3] reverse(filter), dimensions={2,3}
    ROOT conv = $0[2,8,12,14] convolution(gradients, reverse),
      window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_io01->bf01
  })";

// The gradient of it with respect to its filter.
constexpr absl::string_view kBackwardFilterConvolution = R"(
  ENTRY main {
    activations = $0[2,8,12,14] parameter(0)
    gradients = $0[2,16,12,14] parameter(1)
    ROOT conv = $0[16,8,3,3] convolution(activations, gradients),
      window={size=12x14 pad=1_1x1_1}, dim_labels=fb01_io01->fb01
  })";

// A forward convolution in the layout NHWC, with a bias and a ReLU.
constexpr absl::string_view kConvolutionBiasRelu = R"(
  ENTRY main {
    input = $0[2,12,14,8] parameter(0)
    filter = $0[3,3,8,16] parameter(1)
    conv = $0[2,12,14,16] convolution(input, filter),
      window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f
    bias = $0[16] parameter(2)
    bias_broadcast = $0[2,12,14,16] broadcast(bias), dimensions={3}
    sum = $0[2,12,14,16] add(conv, bias_broadcast)
    zero = $0[] constant(0)
    zeros = $0[2,12,14,16] broadcast(zero), dimensions={}
    ROOT relu = $0[2,12,14,16] maximum(sum, zeros)
  })";

// The same with a clamp for the ReLU.
constexpr absl::string_view kConvolutionBiasClamp = R"(
  ENTRY main {
    input = $0[2,12,14,8] parameter(0)
    filter = $0[3,3,8,16] parameter(1)
    conv = $0[2,12,14,16] convolution(input, filter),
      window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f
    bias = $0[16] parameter(2)
    bias_broadcast = $0[2,12,14,16] broadcast(bias), dimensions={3}
    sum = $0[2,12,14,16] add(conv, bias_broadcast)
    lower = $0[] constant(-0.5)
    upper = $0[] constant(1.25)
    ROOT clamp = $0[2,12,14,16] clamp(lower, sum, upper)
  })";

// A forward convolution whose filter is reversed, which hipDNN does not run.
constexpr absl::string_view kReversedConvolution = R"(
  ENTRY main {
    input = f32[2,8,12,14] parameter(0)
    filter = f32[16,8,3,3] parameter(1)
    ROOT conv = f32[2,16,12,14] convolution(input, filter),
      window={size=3x3 pad=1_1x1_1 rhs_reversal=1x1},
      dim_labels=bf01_oi01->bf01
  })";

// A convolution without spatial dimensions, which hipDNN does not run either.
constexpr absl::string_view kConvolutionWithoutSpatialDimensions = R"(
  ENTRY main {
    input = f32[10,5] parameter(0)
    filter = f32[7,5] parameter(1)
    ROOT conv = f32[10,7] convolution(input, filter), window={},
      dim_labels=bf_oi->bf
  })";

// A convolution that hipDNN runs, and one that it does not run.
constexpr absl::string_view kHipDnnAndMIOpenConvolutions = R"(
  ENTRY main {
    input = f32[2,8,12,14] parameter(0)
    filter = f32[16,8,3,3] parameter(1)
    conv = f32[2,16,12,14] convolution(input, filter),
      window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_oi01->bf01
    flat = f32[2,2688] reshape(conv)
    flat_filter = f32[7,2688] parameter(2)
    ROOT flat_conv = f32[2,7] convolution(flat, flat_filter), window={},
      dim_labels=bf_oi->bf
  })";

// A hipDNN fusion of a convolution that no pass makes one of: hipDNN has no
// engine for a convolution with a reversed filter. It stands for a convolution
// that passes for one that hipDNN runs, and that hipDNN declines.
constexpr absl::string_view kFusionThatHipDnnDeclines = R"(
  fused_conv {
    p0 = f32[2,8,12,14] parameter(0)
    p1 = f32[16,8,3,3] parameter(1)
    ROOT declined_conv = f32[2,16,12,14] convolution(p0, p1),
      window={size=3x3 pad=1_1x1_1 rhs_reversal=1x1},
      dim_labels=bf01_oi01->bf01, convolution_kind=fprop
  }

  ENTRY main {
    input = f32[2,8,12,14] parameter(0)
    filter = f32[16,8,3,3] parameter(1)
    ROOT declined_fusion = f32[2,16,12,14] fusion(input, filter), kind=kCustom,
      calls=fused_conv,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$fusion"}}
  })";

// The convolutions of an optimized module.
struct Convolutions {
  // The fusions that hipDNN runs.
  std::vector<const HloInstruction*> hipdnn_fusions;
  // The custom calls that MIOpen runs.
  std::vector<const HloInstruction*> miopen_custom_calls;
  // The convolutions that are neither: nothing runs them.
  std::vector<const HloInstruction*> others;
};

Convolutions FindConvolutions(const HloModule& module) {
  Convolutions convolutions;
  for (const HloComputation* computation : module.computations()) {
    for (const HloInstruction* instruction : computation->instructions()) {
      if (IsCudnnFusion(*instruction)) {
        convolutions.hipdnn_fusions.push_back(instruction);
      } else if (IsCustomCallToDnnConvolution(*instruction)) {
        convolutions.miopen_custom_calls.push_back(instruction);
      } else if (instruction->opcode() == HloOpcode::kConvolution &&
                 !(computation->IsFusionComputation() &&
                   IsCudnnFusion(*computation->FusionInstruction()))) {
        convolutions.others.push_back(instruction);
      }
    }
  }
  return convolutions;
}

// Returns the convolution of a hipDNN fusion.
const HloConvolutionInstruction* ConvolutionOf(const HloInstruction* fusion) {
  return Cast<HloConvolutionInstruction>(
      hlo_query::GetFirstInstructionWithOpcode(
          *fusion->fused_instructions_computation(), HloOpcode::kConvolution));
}

// Returns the opcodes of the instructions of a fusion that compute something
// from the convolution: not its parameters, its constants, the broadcasts of
// them and the workspace.
std::vector<HloOpcode> OperationsOf(const HloInstruction* fusion) {
  std::vector<HloOpcode> opcodes;
  for (const HloInstruction* instruction :
       fusion->fused_instructions_computation()->MakeInstructionPostOrder()) {
    switch (instruction->opcode()) {
      case HloOpcode::kParameter:
      case HloOpcode::kConstant:
      case HloOpcode::kBroadcast:
      case HloOpcode::kCustomCall:
      case HloOpcode::kTuple:
        break;
      default:
        opcodes.push_back(instruction->opcode());
    }
  }
  return opcodes;
}

// Returns the plan of hipDNN that a fusion has, if it has one.
std::optional<int64_t> PlanOf(const HloInstruction* fusion) {
  absl::StatusOr<GpuBackendConfig> config =
      fusion->backend_config<GpuBackendConfig>();
  if (!config.ok() ||
      !config->fusion_backend_config().cudnn_fusion_config().has_plan_id()) {
    return std::nullopt;
  }
  return config->fusion_backend_config().cudnn_fusion_config().plan_id();
}

// The error that a result may have against the reference, by element type: a
// convolution sums up to 144 products here, and the two ways of computing it
// round differently.
ErrorSpec ErrorSpecFor(PrimitiveType type) {
  switch (type) {
    case BF16:
      return ErrorSpec{/*aabs=*/1.6e-2, /*arel=*/1.6e-2};
    case F16:
      return ErrorSpec{/*aabs=*/2e-3, /*arel=*/2e-3};
    default:
      return ErrorSpec{/*aabs=*/1e-4, /*arel=*/1e-4};
  }
}

class AMDGPUCompilerTest
    : public HloInterpreterReferenceMixin<HloPjRtGpuTestBase> {
 protected:
  // The config of a module that is compiled with or without hipDNN.
  HloModuleConfig ConfigWithHipDnn(bool enable_hipdnn) const {
    HloModuleConfig config = GetModuleConfigForTest();
    config.mutable_debug_options().set_xla_gpu_enable_hipdnn(enable_hipdnn);
    return config;
  }

  // Compiles `hlo` and runs it, with hipDNN and without, and expects the
  // results to be those of the interpreter.
  void ExpectCorrectWithAndWithoutHipDnn(absl::string_view hlo,
                                         const HloModuleConfig& hipdnn_config,
                                         const ErrorSpec& error) {
    for (const HloModuleConfig& config :
         {hipdnn_config, ConfigWithHipDnn(false)}) {
      SCOPED_TRACE(absl::StrCat(
          "hipDNN: ", config.debug_options().xla_gpu_enable_hipdnn()));
      ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                           ParseAndReturnVerifiedModule(hlo, config));
      EXPECT_TRUE(RunAndCompare(std::move(module), error));
    }
  }
};

class AMDGPUCompilerKindAndTypeTest
    : public AMDGPUCompilerTest,
      public ::testing::WithParamInterface<
          std::tuple<ConvolutionKind, PrimitiveType>> {
 protected:
  std::string Hlo() const {
    const auto [kind, type] = GetParam();
    return absl::Substitute(kind == CONVOLUTION_KIND_FPROP ? kForwardConvolution
                            : kind == CONVOLUTION_KIND_DGRAD
                                ? kBackwardInputConvolution
                                : kBackwardFilterConvolution,
                            primitive_util::LowercasePrimitiveTypeName(type));
  }
};

// Without the flag nothing is hipDNN's: there is no fusion of the kind and no
// convolution with a kind, and MIOpen runs the convolution.
TEST_P(AMDGPUCompilerKindAndTypeTest, ConvolutionIsMIOpenCustomCallByDefault) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> optimized_module,
                       GetOptimizedModule(Hlo(), ConfigWithHipDnn(false)));
  const Convolutions convolutions = FindConvolutions(*optimized_module);
  EXPECT_THAT(convolutions.hipdnn_fusions, IsEmpty());
  EXPECT_THAT(convolutions.miopen_custom_calls, SizeIs(1));
  EXPECT_THAT(convolutions.others, IsEmpty());
  EXPECT_THAT(optimized_module->ToString(),
              AllOf(Not(HasSubstr(kCuDnnFusionKind)),
                    Not(HasSubstr("convolution_kind"))));
}

// With the flag the convolution is a fusion of the kind of cuDNN fusions,
// which hipDNN runs.
TEST_P(AMDGPUCompilerKindAndTypeTest, ConvolutionIsHipDnnFusionWithFlag) {
  const auto [kind, type] = GetParam();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> optimized_module,
                       GetOptimizedModule(Hlo(), ConfigWithHipDnn(true)));
  const Convolutions convolutions = FindConvolutions(*optimized_module);
  ASSERT_THAT(convolutions.hipdnn_fusions, SizeIs(1))
      << optimized_module->ToString();
  EXPECT_THAT(convolutions.miopen_custom_calls, IsEmpty());
  EXPECT_THAT(convolutions.others, IsEmpty());
  const HloInstruction* fusion = convolutions.hipdnn_fusions[0];
  EXPECT_EQ(ConvolutionOf(fusion)->convolution_kind(), kind);
  EXPECT_THAT(OperationsOf(fusion), ElementsAre(HloOpcode::kConvolution));
  // The autotuner has chosen one of the two engines of hipDNN.
  EXPECT_THAT(PlanOf(fusion), ::testing::Optional(::testing::AnyOf(0, 1)));

  ExpectCorrectWithAndWithoutHipDnn(Hlo(), ConfigWithHipDnn(true),
                                    ErrorSpecFor(type));
}

INSTANTIATE_TEST_SUITE_P(
    All, AMDGPUCompilerKindAndTypeTest,
    ::testing::Combine(::testing::Values(CONVOLUTION_KIND_FPROP,
                                         CONVOLUTION_KIND_DGRAD,
                                         CONVOLUTION_KIND_WGRAD),
                       ::testing::Values(F32, F16, BF16)),
    [](const ::testing::TestParamInfo<
        std::tuple<ConvolutionKind, PrimitiveType>>& info) {
      return absl::StrCat(
          ConvolutionKind_Name(std::get<0>(info.param)), "_",
          primitive_util::LowercasePrimitiveTypeName(std::get<1>(info.param)));
    });

// A module with a convolution, a bias and an activation.
struct Epilogue {
  absl::string_view hlo;
  HloOpcode activation;
};

class AMDGPUCompilerEpilogueTest : public AMDGPUCompilerTest,
                                   public ::testing::WithParamInterface<
                                       std::tuple<Epilogue, PrimitiveType>> {
 protected:
  std::string Hlo() const {
    return absl::Substitute(
        std::get<0>(GetParam()).hlo,
        primitive_util::LowercasePrimitiveTypeName(std::get<1>(GetParam())));
  }
};

// hipDNN runs a convolution with a bias and a ReLU or a clamp as one graph.
// Where the autotuner chooses, the convolution alone, with the rest in a
// fusion of XLA's, is the other candidate, and the faster one wins. Without
// autotuning the fusion as it is comes first.
TEST_P(AMDGPUCompilerEpilogueTest, BiasAndActivationAreFusedIntoHipDnnFusion) {
  const HloOpcode activation = std::get<0>(GetParam()).activation;
  const PrimitiveType type = std::get<1>(GetParam());
  HloModuleConfig config = ConfigWithHipDnn(true);
  config.mutable_debug_options().set_xla_gpu_autotune_level(0);
  // The layout of the model, in which the engine of hipDNN that runs the
  // fusion is the one that is not deterministic.
  config.mutable_debug_options().set_xla_gpu_force_conv_nhwc(true);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> optimized_module,
                       GetOptimizedModule(Hlo(), config));
  const Convolutions convolutions = FindConvolutions(*optimized_module);
  ASSERT_THAT(convolutions.hipdnn_fusions, SizeIs(1))
      << optimized_module->ToString();
  EXPECT_THAT(convolutions.miopen_custom_calls, IsEmpty());
  EXPECT_THAT(convolutions.others, IsEmpty());
  const HloInstruction* fusion = convolutions.hipdnn_fusions[0];
  EXPECT_EQ(ConvolutionOf(fusion)->convolution_kind(), CONVOLUTION_KIND_FPROP);
  EXPECT_EQ(ConvolutionOf(fusion)
                ->convolution_dimension_numbers()
                .input_feature_dimension(),
            3);
  EXPECT_THAT(OperationsOf(fusion), ElementsAre(HloOpcode::kConvolution,
                                                HloOpcode::kAdd, activation));
  EXPECT_EQ(PlanOf(fusion), 0);

  ExpectCorrectWithAndWithoutHipDnn(Hlo(), config, ErrorSpecFor(type));
}

// With determinism required, hipDNN has no plan for that fusion. It runs the
// convolution alone with its deterministic engine then, and the bias and the
// activation are a fusion of XLA's.
TEST_P(AMDGPUCompilerEpilogueTest, DeterminismLeavesTheConvolutionToHipDnn) {
  const HloOpcode activation = std::get<0>(GetParam()).activation;
  const PrimitiveType type = std::get<1>(GetParam());
  HloModuleConfig config = ConfigWithHipDnn(true);
  config.mutable_debug_options().set_xla_gpu_deterministic_ops(true);
  config.mutable_debug_options().set_xla_gpu_force_conv_nhwc(true);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> optimized_module,
                       GetOptimizedModule(Hlo(), config));
  const Convolutions convolutions = FindConvolutions(*optimized_module);
  ASSERT_THAT(convolutions.hipdnn_fusions, SizeIs(1))
      << optimized_module->ToString();
  EXPECT_THAT(convolutions.miopen_custom_calls, IsEmpty());
  EXPECT_THAT(convolutions.others, IsEmpty());
  const HloInstruction* fusion = convolutions.hipdnn_fusions[0];
  EXPECT_THAT(OperationsOf(fusion), ElementsAre(HloOpcode::kConvolution));
  EXPECT_EQ(PlanOf(fusion), 1);
  // The fusion that has the activation is not hipDNN's.
  bool found_activation = false;
  for (const HloInstruction* instruction :
       optimized_module->entry_computation()->instructions()) {
    if (instruction->opcode() == HloOpcode::kFusion &&
        hlo_query::ContainsInstrWithOpcode(
            instruction->fused_instructions_computation(), {activation})) {
      found_activation = true;
      EXPECT_FALSE(IsCudnnFusion(*instruction));
      // It reads the result of the convolution, which is the first element of
      // the result of the hipDNN fusion if that has a workspace.
      EXPECT_THAT(instruction->operands(),
                  Contains(::testing::Truly([&](const HloInstruction* operand) {
                    return operand == fusion ||
                           (operand->opcode() == HloOpcode::kGetTupleElement &&
                            operand->operand(0) == fusion);
                  })));
    }
  }
  EXPECT_TRUE(found_activation) << optimized_module->ToString();

  ExpectCorrectWithAndWithoutHipDnn(Hlo(), config, ErrorSpecFor(type));
}

INSTANTIATE_TEST_SUITE_P(
    All, AMDGPUCompilerEpilogueTest,
    ::testing::Combine(
        ::testing::Values(Epilogue{kConvolutionBiasRelu, HloOpcode::kMaximum},
                          Epilogue{kConvolutionBiasClamp, HloOpcode::kClamp}),
        ::testing::Values(F32, F16)),
    [](const ::testing::TestParamInfo<std::tuple<Epilogue, PrimitiveType>>&
           info) {
      return absl::StrCat(
          HloOpcodeString(std::get<0>(info.param).activation), "_",
          primitive_util::LowercasePrimitiveTypeName(std::get<1>(info.param)));
    });

// The GPU compilers compute a bf16 addition and a bf16 maximum in f32. What
// follows a bf16 convolution is therefore not the bias and the activation
// that hipDNN takes, and hipDNN runs the convolution alone.
TEST_F(AMDGPUCompilerTest, Bf16ConvolutionIsFusedWithoutBiasAndActivation) {
  for (const Epilogue& epilogue :
       {Epilogue{kConvolutionBiasRelu, HloOpcode::kMaximum},
        Epilogue{kConvolutionBiasClamp, HloOpcode::kClamp}}) {
    SCOPED_TRACE(HloOpcodeString(epilogue.activation));
    const std::string hlo = absl::Substitute(epilogue.hlo, "bf16");
    HloModuleConfig config = ConfigWithHipDnn(true);
    config.mutable_debug_options().set_xla_gpu_autotune_level(0);
    config.mutable_debug_options().set_xla_gpu_force_conv_nhwc(true);

    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> optimized_module,
                         GetOptimizedModule(hlo, config));
    const Convolutions convolutions = FindConvolutions(*optimized_module);
    ASSERT_THAT(convolutions.hipdnn_fusions, SizeIs(1))
        << optimized_module->ToString();
    EXPECT_THAT(convolutions.miopen_custom_calls, IsEmpty());
    EXPECT_THAT(convolutions.others, IsEmpty());
    EXPECT_THAT(OperationsOf(convolutions.hipdnn_fusions[0]),
                ElementsAre(HloOpcode::kConvolution));
    bool found_activation = false;
    for (const HloComputation* computation : optimized_module->computations()) {
      for (const HloInstruction* instruction : computation->instructions()) {
        if (instruction->opcode() == epilogue.activation) {
          found_activation = true;
          EXPECT_EQ(instruction->shape().element_type(), F32);
        }
      }
    }
    EXPECT_TRUE(found_activation) << optimized_module->ToString();

    ExpectCorrectWithAndWithoutHipDnn(hlo, config, ErrorSpecFor(BF16));
  }
}

// A forward convolution with what follows it: a bias, an activation, both or
// something that hipDNN does not run with a convolution.
struct EpilogueCase {
  std::string name;
  std::string hlo;
  // The same module with another batch size, for the test that compiles it
  // without autotuning: the autotuner keeps what it finds out about a fusion
  // for the compilations that follow in the process, the ones without
  // autotuning included.
  std::string hlo_without_autotuning;
  // The operations of the fusion that hipDNN runs, without autotuning.
  std::vector<HloOpcode> fused_operations;
  PrimitiveType type = F32;
};

void PrintTo(const EpilogueCase& epilogue_case, std::ostream* os) {
  *os << epilogue_case.name;
}

// Returns a module with a forward convolution of the element type `type`
// with `spatial_dimensions` spatial dimensions in the layout `layout`, "nchw"
// or "nhwc", of a batch of `batch` with `feature_group_count` groups, and
// `epilogue` after it:
// instructions that compute `result` from `conv`, the bias `bias` and its
// broadcast `bias_broadcast`. $0 in `epilogue` is the type with the shape of
// the result of the convolution.
std::string ConvolutionWithEpilogue(absl::string_view type,
                                    absl::string_view layout,
                                    int spatial_dimensions,
                                    int feature_group_count, int64_t batch,
                                    absl::string_view epilogue) {
  const bool nchw = layout == "nchw";
  constexpr int64_t kInputFeatures = 8;
  constexpr int64_t kOutputFeatures = 16;
  const std::vector<int64_t> sizes = {12, 14, 6};
  std::vector<std::string> spatial_sizes;
  std::vector<std::string> window_sizes;
  std::vector<std::string> paddings;
  std::string spatial_labels;
  for (int i = 0; i < spatial_dimensions; ++i) {
    spatial_sizes.push_back(absl::StrCat(sizes[i]));
    window_sizes.push_back("3");
    paddings.push_back("1_1");
    absl::StrAppend(&spatial_labels, i);
  }
  const std::string spatial = absl::StrJoin(spatial_sizes, ",");
  const std::string window_spatial =
      absl::StrJoin(std::vector<std::string>(spatial_dimensions, "3"), ",");
  const auto shape = [&](int64_t batch, int64_t features) {
    return nchw ? absl::StrCat(type, "[", batch, ",", features, ",", spatial,
                               "]")
                : absl::StrCat(type, "[", batch, ",", spatial, ",", features,
                               "]");
  };
  const std::string filter_shape =
      nchw ? absl::StrCat(type, "[", kOutputFeatures, ",",
                          kInputFeatures / feature_group_count, ",",
                          window_spatial, "]")
           : absl::StrCat(type, "[", window_spatial, ",",
                          kInputFeatures / feature_group_count, ",",
                          kOutputFeatures, "]");
  const std::string dim_labels =
      nchw ? absl::StrCat("bf", spatial_labels, "_oi", spatial_labels, "->bf",
                          spatial_labels)
           : absl::StrCat("b", spatial_labels, "f_", spatial_labels, "io->b",
                          spatial_labels, "f");
  const std::string result_shape = shape(batch, kOutputFeatures);
  return absl::StrCat(
      "ENTRY main {\n  input = ", shape(batch, kInputFeatures),
      " parameter(0)\n  filter = ", filter_shape,
      " parameter(1)\n  bias = ", type, "[", kOutputFeatures,
      "] parameter(2)\n  conv = ", result_shape,
      " convolution(input, filter), window={size=",
      absl::StrJoin(window_sizes, "x"), " pad=", absl::StrJoin(paddings, "x"),
      "}, dim_labels=", dim_labels,
      ", feature_group_count=", feature_group_count,
      "\n  bias_broadcast = ", result_shape, " broadcast(bias), dimensions={",
      nchw ? 1 : spatial_dimensions + 1, "}\n",
      absl::Substitute(epilogue, result_shape, type), "\n}");
}

// The epilogues of the test cases. $0 is the type with the shape of the
// result of the convolution, $1 the type.
constexpr absl::string_view kBiasAndRelu = R"(
  sum = $0 add(conv, bias_broadcast)
  zero = $1[] constant(0)
  zeros = $0 broadcast(zero), dimensions={}
  ROOT result = $0 maximum(sum, zeros))";
constexpr absl::string_view kRelu = R"(
  zero = $1[] constant(0)
  zeros = $0 broadcast(zero), dimensions={}
  ROOT result = $0 maximum(zeros, conv))";
constexpr absl::string_view kBiasAndClamp = R"(
  sum = $0 add(bias_broadcast, conv)
  lower = $1[] constant(0)
  upper = $1[] constant(6)
  ROOT result = $0 clamp(lower, sum, upper))";
constexpr absl::string_view kClamp = R"(
  lower = $1[] constant(-0.5)
  upper = $1[] constant(1.25)
  lower_broadcast = $0 broadcast(lower), dimensions={}
  upper_broadcast = $0 broadcast(upper), dimensions={}
  ROOT result = $0 clamp(lower_broadcast, conv, upper_broadcast))";
// What hipDNN does not run with a convolution.
constexpr absl::string_view kBias = R"(
  ROOT result = $0 add(conv, bias_broadcast))";
constexpr absl::string_view kBiasAndTanh = R"(
  sum = $0 add(conv, bias_broadcast)
  ROOT result = $0 tanh(sum))";
constexpr absl::string_view kBiasAndRelu6InTwoInstructions = R"(
  sum = $0 add(conv, bias_broadcast)
  zero = $1[] constant(0)
  zeros = $0 broadcast(zero), dimensions={}
  relu = $0 maximum(sum, zeros)
  six = $1[] constant(6)
  sixes = $0 broadcast(six), dimensions={}
  ROOT result = $0 minimum(relu, sixes))";
constexpr absl::string_view kClampWithBoundsThatAreNotOrdered = R"(
  lower = $1[] constant(1.25)
  upper = $1[] constant(-0.5)
  ROOT result = $0 clamp(lower, conv, upper))";
constexpr absl::string_view kBiasThatIsUsedTwice = R"(
  sum = $0 add(conv, bias_broadcast)
  zero = $1[] constant(0)
  zeros = $0 broadcast(zero), dimensions={}
  relu = $0 maximum(sum, zeros)
  ROOT result = $0 multiply(relu, sum))";

std::vector<EpilogueCase> EpilogueCases() {
  constexpr HloOpcode kConv = HloOpcode::kConvolution;
  constexpr HloOpcode kAdd = HloOpcode::kAdd;
  constexpr HloOpcode kMax = HloOpcode::kMaximum;
  constexpr HloOpcode kClampOp = HloOpcode::kClamp;
  std::vector<EpilogueCase> cases;
  for (absl::string_view layout : {"nhwc", "nchw"}) {
    for (PrimitiveType type : {F32, F16}) {
      const std::string type_name =
          primitive_util::LowercasePrimitiveTypeName(type);
      const auto add = [&](absl::string_view name, absl::string_view epilogue,
                           std::vector<HloOpcode> operations,
                           int spatial_dimensions = 2,
                           int feature_group_count = 1) {
        cases.push_back({absl::StrCat(name, "_", layout, "_", type_name),
                         ConvolutionWithEpilogue(
                             type_name, layout, spatial_dimensions,
                             feature_group_count, /*batch=*/2, epilogue),
                         ConvolutionWithEpilogue(
                             type_name, layout, spatial_dimensions,
                             feature_group_count, /*batch=*/3, epilogue),
                         std::move(operations), type});
      };
      add("bias_and_relu", kBiasAndRelu, {kConv, kAdd, kMax});
      add("relu", kRelu, {kConv, kMax});
      add("bias_and_clamp", kBiasAndClamp, {kConv, kAdd, kClampOp});
      add("clamp", kClamp, {kConv, kClampOp});
      add("bias_and_relu_1d", kBiasAndRelu, {kConv, kAdd, kMax},
          /*spatial_dimensions=*/1);
      add("bias_and_relu_3d", kBiasAndRelu, {kConv, kAdd, kMax},
          /*spatial_dimensions=*/3);
      add("bias_and_relu_of_groups", kBiasAndRelu, {kConv, kAdd, kMax},
          /*spatial_dimensions=*/2, /*feature_group_count=*/4);
      // What hipDNN does not run with a convolution stays outside of the
      // fusion.
      add("bias", kBias, {kConv});
      add("bias_and_tanh", kBiasAndTanh, {kConv});
      // The compiler makes a clamp of the maximum and the minimum.
      add("bias_and_relu6_in_two_instructions", kBiasAndRelu6InTwoInstructions,
          {kConv, kAdd, kClampOp});
      add("clamp_with_bounds_that_are_not_ordered",
          kClampWithBoundsThatAreNotOrdered, {kConv});
      add("bias_that_is_used_twice", kBiasThatIsUsedTwice, {kConv});
    }
  }
  return cases;
}

class AMDGPUCompilerEpilogueCaseTest
    : public AMDGPUCompilerTest,
      public ::testing::WithParamInterface<EpilogueCase> {};

// Without autotuning a convolution gets the first config that compiles: the
// fusion with what hipDNN runs with the convolution, where hipDNN has a plan
// for it, and the convolution alone otherwise.
TEST_P(AMDGPUCompilerEpilogueCaseTest, FusesWhatHipDnnRunsWithAConvolution) {
  const EpilogueCase& epilogue_case = GetParam();
  HloModuleConfig config = ConfigWithHipDnn(true);
  config.mutable_debug_options().set_xla_gpu_autotune_level(0);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> optimized_module,
      GetOptimizedModule(epilogue_case.hlo_without_autotuning, config));
  const Convolutions convolutions = FindConvolutions(*optimized_module);
  ASSERT_THAT(convolutions.hipdnn_fusions, SizeIs(1))
      << optimized_module->ToString();
  EXPECT_THAT(convolutions.miopen_custom_calls, IsEmpty());
  EXPECT_THAT(convolutions.others, IsEmpty());
  EXPECT_THAT(OperationsOf(convolutions.hipdnn_fusions[0]),
              ::testing::ElementsAreArray(epilogue_case.fused_operations))
      << optimized_module->ToString();
  ExpectCorrectWithAndWithoutHipDnn(epilogue_case.hlo_without_autotuning,
                                    config, ErrorSpecFor(epilogue_case.type));
}

// Where the autotuner chooses, the fusion and the convolution alone are both
// candidates, and the result is the same whichever wins.
TEST_P(AMDGPUCompilerEpilogueCaseTest, IsCorrectWithAutotuning) {
  const EpilogueCase& epilogue_case = GetParam();
  ExpectCorrectWithAndWithoutHipDnn(epilogue_case.hlo, ConfigWithHipDnn(true),
                                    ErrorSpecFor(epilogue_case.type));
}

// With determinism required the plans are those of the deterministic engine
// of hipDNN: of the fusion, or of the convolution alone where hipDNN has none
// for the fusion.
TEST_P(AMDGPUCompilerEpilogueCaseTest, IsCorrectWithDeterminism) {
  const EpilogueCase& epilogue_case = GetParam();
  HloModuleConfig config = ConfigWithHipDnn(true);
  config.mutable_debug_options().set_xla_gpu_deterministic_ops(true);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> optimized_module,
                       GetOptimizedModule(epilogue_case.hlo, config));
  const Convolutions convolutions = FindConvolutions(*optimized_module);
  ASSERT_THAT(convolutions.hipdnn_fusions, SizeIs(1))
      << optimized_module->ToString();
  EXPECT_EQ(PlanOf(convolutions.hipdnn_fusions[0]), 1)
      << optimized_module->ToString();
  ExpectCorrectWithAndWithoutHipDnn(epilogue_case.hlo, config,
                                    ErrorSpecFor(epilogue_case.type));
}

INSTANTIATE_TEST_SUITE_P(
    All, AMDGPUCompilerEpilogueCaseTest, ::testing::ValuesIn(EpilogueCases()),
    [](const ::testing::TestParamInfo<EpilogueCase>& info) {
      return info.param.name;
    });

// A convolution that hipDNN does not run stays MIOpen's with the flag.
TEST_F(AMDGPUCompilerTest, ConvolutionThatHipDnnDoesNotRunStaysOnMIOpen) {
  for (absl::string_view hlo :
       {kConvolutionWithoutSpatialDimensions, kReversedConvolution}) {
    SCOPED_TRACE(hlo);
    for (bool enable_hipdnn : {true, false}) {
      ASSERT_OK_AND_ASSIGN(
          std::unique_ptr<HloModule> optimized_module,
          GetOptimizedModule(hlo, ConfigWithHipDnn(enable_hipdnn)));
      const Convolutions convolutions = FindConvolutions(*optimized_module);
      EXPECT_THAT(convolutions.hipdnn_fusions, IsEmpty());
      EXPECT_THAT(convolutions.miopen_custom_calls, SizeIs(1));
      EXPECT_THAT(convolutions.others, IsEmpty());
    }
  }
  // The result of the convolution with the reversed filter is not compared:
  // MIOpen does not reverse the filter, with the flag and without.
  ExpectCorrectWithAndWithoutHipDnn(kConvolutionWithoutSpatialDimensions,
                                    ConfigWithHipDnn(true), ErrorSpecFor(F32));
}

// What the compiler makes of a convolution that hipDNN does not run. It is the
// same with --xla_gpu_enable_hipdnn and without it: the flag changes nothing
// for these convolutions, also where that is a failure.
enum class Fallback {
  // A custom call that MIOpen runs, with the result of the interpreter.
  kMIOpen,
  // A custom call that MIOpen runs, with another result than the interpreter
  // has: MIOpen does not reverse a filter, and does not convolve integers the
  // way HLO defines it.
  kMIOpenWithAnotherResult,
  // A convolution that XLA compiles itself, with the result of the
  // interpreter: no library runs it.
  kXla,
  // Nothing: the compiler has removed the convolution.
  kNone,
  // The compilation fails with an error.
  kError,
  // The process aborts while the module is compiled, in the code that asks
  // MIOpen for its algorithms (rocm_dnn.cc). No test compiles such a module.
  kAbort,
};

struct FallbackCase {
  std::string name;
  std::string hlo;
  Fallback fallback;
  // For Fallback::kError: the error of the compilation.
  absl::StatusCode error_code = absl::StatusCode::kOk;
  std::string error_message = "";
  // The element type of the result, for the error that it may have.
  PrimitiveType type = F32;
};

void PrintTo(const FallbackCase& fallback_case, std::ostream* os) {
  *os << fallback_case.name;
}

// A forward convolution [2,8,12,14] * [16,8,3,3] of the element type `type`,
// with `window` added to its window.
std::string ForwardConvolutionOfType(absl::string_view type,
                                     absl::string_view window = "") {
  return absl::Substitute(R"(
  ENTRY main {
    input = $0[2,8,12,14] parameter(0)
    filter = $0[16,8,3,3] parameter(1)
    ROOT conv = $0[2,16,12,14] convolution(input, filter),
      window={size=3x3 pad=1_1x1_1$1}, dim_labels=bf01_oi01->bf01
  })",
                          type, window);
}

// The convolutions that IsConvSupportedByHipDnn refuses, with what was seen
// to become of each on ROCm 10.4.
std::vector<FallbackCase> FallbackCases() {
  constexpr absl::string_view kIntegerError =
      "Can't lower one or more integer convolutions to idioms supported by "
      "CuDNN";
  constexpr absl::string_view kFp8Error =
      "FP8 convolutions are only supported on CUDA GPUs";
  return {
      // Types that hipDNN does not convolve.
      {"f64", ForwardConvolutionOfType("f64"), Fallback::kAbort},
      {"s8", ForwardConvolutionOfType("s8"), Fallback::kMIOpenWithAnotherResult,
       absl::StatusCode::kOk, "", S8},
      {"s32", ForwardConvolutionOfType("s32"), Fallback::kError,
       absl::StatusCode::kUnimplemented, std::string(kIntegerError)},
      {"s64", ForwardConvolutionOfType("s64"), Fallback::kError,
       absl::StatusCode::kUnimplemented, std::string(kIntegerError)},
      {"u8", ForwardConvolutionOfType("u8"), Fallback::kError,
       absl::StatusCode::kUnimplemented, std::string(kIntegerError)},
      {"f8e4m3fn", ForwardConvolutionOfType("f8e4m3fn"), Fallback::kError,
       absl::StatusCode::kUnimplemented, std::string(kFp8Error)},
      {"f8e5m2", ForwardConvolutionOfType("f8e5m2"), Fallback::kError,
       absl::StatusCode::kUnimplemented, std::string(kFp8Error)},
      {"c64", ForwardConvolutionOfType("c64"), Fallback::kError,
       absl::StatusCode::kUnimplemented,
       "Convolutions must have floating-point or integral operands/outputs"},
      // A reversed filter. MIOpen gets the convolution if every spatial
      // dimension is reversed, and XLA compiles it otherwise, which is always
      // so for one spatial dimension: MIOpen gets a second one, which is not
      // reversed.
      {"reversed_filter", ForwardConvolutionOfType("f32", " rhs_reversal=1x1"),
       Fallback::kMIOpenWithAnotherResult},
      {"reversed_filter_f16",
       ForwardConvolutionOfType("f16", " rhs_reversal=1x1"),
       Fallback::kMIOpenWithAnotherResult, absl::StatusCode::kOk, "", F16},
      {"partly_reversed_filter",
       ForwardConvolutionOfType("f32", " rhs_reversal=1x0"), Fallback::kXla},
      {"reversed_filter_1d", R"(
  ENTRY main {
    input = f32[2,8,16] parameter(0)
    filter = f32[16,8,3] parameter(1)
    ROOT conv = f32[2,16,16] convolution(input, filter),
      window={size=3 pad=1_1 rhs_reversal=1}, dim_labels=bf0_oi0->bf0
  })",
       Fallback::kXla},
      // No spatial dimension, and more than three.
      {"no_spatial_dimensions",
       std::string(kConvolutionWithoutSpatialDimensions), Fallback::kMIOpen},
      {"no_spatial_dimensions_f16", R"(
  ENTRY main {
    input = f16[10,5] parameter(0)
    filter = f16[7,5] parameter(1)
    ROOT conv = f16[10,7] convolution(input, filter), window={},
      dim_labels=bf_oi->bf
  })",
       Fallback::kMIOpen, absl::StatusCode::kOk, "", F16},
      {"four_spatial_dimensions", R"(
  ENTRY main {
    input = f32[2,4,5,6,7,8] parameter(0)
    filter = f32[6,4,3,3,3,3] parameter(1)
    ROOT conv = f32[2,6,5,6,7,8] convolution(input, filter),
      window={size=3x3x3x3 pad=1_1x1_1x1_1x1_1},
      dim_labels=bf0123_oi0123->bf0123
  })",
       Fallback::kXla},
      // An operand without elements.
      {"empty_input", R"(
  ENTRY main {
    input = f32[0,8,12,14] parameter(0)
    filter = f32[16,8,3,3] parameter(1)
    ROOT conv = f32[0,16,12,14] convolution(input, filter),
      window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_oi01->bf01
  })",
       Fallback::kNone},
  };
}

// Returns the cases of FallbackCases() whose convolution the compiler gets as
// far as `stage` with: the passes for convolutions (every case), the whole
// compilation (the process does not abort), or the execution (the compilation
// succeeds).
enum class FallbackStage { kConvolutionPasses, kCompilation, kExecution };

std::vector<FallbackCase> FallbackCasesFor(FallbackStage stage) {
  std::vector<FallbackCase> cases;
  for (FallbackCase& fallback_case : FallbackCases()) {
    if ((fallback_case.fallback == Fallback::kAbort &&
         stage != FallbackStage::kConvolutionPasses) ||
        (fallback_case.fallback == Fallback::kError &&
         stage == FallbackStage::kExecution)) {
      continue;
    }
    cases.push_back(std::move(fallback_case));
  }
  return cases;
}

std::string FallbackCaseName(
    const ::testing::TestParamInfo<FallbackCase>& info) {
  return info.param.name;
}

class AMDGPUCompilerFallbackTest
    : public AMDGPUCompilerTest,
      public ::testing::WithParamInterface<FallbackCase> {
 protected:
  // Runs the passes of the compiler that decide what runs a convolution on
  // `module`: hipDNN, if they give the convolution a kind, or MIOpen, if they
  // make a custom call of it.
  absl::Status RunConvolutionCanonicalization(HloModule* module) {
    AMDGPUCompiler compiler;
    return compiler.OptimizeHloConvolutionCanonicalization(
        module, device_description().gpu_compute_capability(),
        se::dnn::VersionInfo(device_description().dnn_version()),
        device_description().runtime_version(), /*compilation_stats=*/nullptr);
  }
};

// The passes that give the convolutions of hipDNN their kind leave a
// convolution that hipDNN does not run exactly as they leave it without the
// flag: the module after them is the same, or they fail with the same error.
TEST_P(AMDGPUCompilerFallbackTest, FlagChangesNothingInConvolutionPasses) {
  const FallbackCase& fallback_case = GetParam();
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(fallback_case.hlo, ConfigWithHipDnn(false)));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> hipdnn_module,
      ParseAndReturnVerifiedModule(fallback_case.hlo, ConfigWithHipDnn(true)));
  const absl::Status status = RunConvolutionCanonicalization(module.get());
  const absl::Status hipdnn_status =
      RunConvolutionCanonicalization(hipdnn_module.get());

  if (fallback_case.fallback == Fallback::kError) {
    // The pass that refuses the convolution is not the same one with the flag
    // as without it, the error is.
    for (const absl::Status& error : {status, hipdnn_status}) {
      EXPECT_THAT(error, StatusIs(fallback_case.error_code,
                                  HasSubstr(fallback_case.error_message)));
    }
    return;
  }
  ASSERT_OK(status);
  ASSERT_OK(hipdnn_status);
  EXPECT_EQ(hipdnn_module->ToString(), module->ToString());
  // The convolution has no kind: it is not one of hipDNN's.
  EXPECT_THAT(hipdnn_module->ToString(), Not(HasSubstr("convolution_kind")));
  const Convolutions convolutions = FindConvolutions(*hipdnn_module);
  switch (fallback_case.fallback) {
    case Fallback::kMIOpen:
    case Fallback::kMIOpenWithAnotherResult:
    case Fallback::kAbort:
      EXPECT_THAT(convolutions.miopen_custom_calls, SizeIs(1));
      EXPECT_THAT(convolutions.others, IsEmpty());
      break;
    case Fallback::kXla:
      EXPECT_THAT(convolutions.miopen_custom_calls, IsEmpty());
      EXPECT_THAT(convolutions.others, SizeIs(1));
      break;
    default:
      break;
  }
}

INSTANTIATE_TEST_SUITE_P(
    All, AMDGPUCompilerFallbackTest,
    ::testing::ValuesIn(FallbackCasesFor(FallbackStage::kConvolutionPasses)),
    FallbackCaseName);

using AMDGPUCompilerFallbackCompilationTest = AMDGPUCompilerFallbackTest;

// The same for the whole compiler: with the flag, the module that it has
// optimized has no hipDNN fusion, and the same convolutions as without it. A
// compilation that fails without the flag fails with the same error.
TEST_P(AMDGPUCompilerFallbackCompilationTest,
       FlagChangesNothingInOptimizedModule) {
  const FallbackCase& fallback_case = GetParam();
  if (fallback_case.fallback == Fallback::kError) {
    for (bool enable_hipdnn : {false, true}) {
      SCOPED_TRACE(absl::StrCat("hipDNN: ", enable_hipdnn));
      ASSERT_OK_AND_ASSIGN(
          std::unique_ptr<HloModule> module,
          ParseAndReturnVerifiedModule(fallback_case.hlo,
                                       ConfigWithHipDnn(enable_hipdnn)));
      EXPECT_THAT(CreateExecutable(std::move(module), /*run_hlo_passes=*/true),
                  StatusIs(fallback_case.error_code,
                           HasSubstr(fallback_case.error_message)));
    }
    return;
  }

  // What describes a convolution of an optimized module: its window, its
  // dimensions and the shapes of its operands and its result.
  const auto describe = [](const std::vector<const HloInstruction*>& convs) {
    std::vector<std::string> descriptions;
    for (const HloInstruction* conv : convs) {
      descriptions.push_back(absl::StrCat(
          conv->opcode() == HloOpcode::kCustomCall ? conv->custom_call_target()
                                                   : "convolution",
          " ", conv->window().ShortDebugString(), " ",
          conv->convolution_dimension_numbers().ShortDebugString(), " ",
          conv->shape().ToString(), " ", conv->operand(0)->shape().ToString(),
          " ", conv->operand(1)->shape().ToString()));
    }
    return descriptions;
  };
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      GetOptimizedModule(fallback_case.hlo, ConfigWithHipDnn(false)));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> hipdnn_module,
      GetOptimizedModule(fallback_case.hlo, ConfigWithHipDnn(true)));
  const Convolutions convolutions = FindConvolutions(*module);
  const Convolutions hipdnn_convolutions = FindConvolutions(*hipdnn_module);
  EXPECT_THAT(hipdnn_convolutions.hipdnn_fusions, IsEmpty());
  EXPECT_THAT(hipdnn_module->ToString(), Not(HasSubstr("convolution_kind")));
  EXPECT_EQ(describe(hipdnn_convolutions.miopen_custom_calls),
            describe(convolutions.miopen_custom_calls));
  EXPECT_EQ(describe(hipdnn_convolutions.others),
            describe(convolutions.others));
  switch (fallback_case.fallback) {
    case Fallback::kMIOpen:
    case Fallback::kMIOpenWithAnotherResult:
      EXPECT_THAT(hipdnn_convolutions.miopen_custom_calls, SizeIs(1));
      EXPECT_THAT(hipdnn_convolutions.others, IsEmpty());
      break;
    case Fallback::kXla:
      EXPECT_THAT(hipdnn_convolutions.miopen_custom_calls, IsEmpty());
      EXPECT_THAT(hipdnn_convolutions.others, SizeIs(1));
      break;
    default:
      EXPECT_THAT(hipdnn_convolutions.miopen_custom_calls, IsEmpty());
      EXPECT_THAT(hipdnn_convolutions.others, IsEmpty());
      break;
  }
}

INSTANTIATE_TEST_SUITE_P(
    All, AMDGPUCompilerFallbackCompilationTest,
    ::testing::ValuesIn(FallbackCasesFor(FallbackStage::kCompilation)),
    FallbackCaseName);

using AMDGPUCompilerFallbackExecutionTest = AMDGPUCompilerFallbackTest;

// Where a convolution that hipDNN does not run works without the flag, it
// works with it, and where it has another result than it should have, it has
// that result with the flag too.
TEST_P(AMDGPUCompilerFallbackExecutionTest, ResultIsTheSameWithTheFlag) {
  const FallbackCase& fallback_case = GetParam();
  switch (fallback_case.fallback) {
    case Fallback::kMIOpenWithAnotherResult: {
      // The result is not that of the interpreter, and it is the same with
      // the flag and without it.
      const std::optional<ErrorSpec> error =
          primitive_util::IsIntegralType(fallback_case.type)
              ? std::optional<ErrorSpec>()
              : ErrorSpecFor(fallback_case.type);
      EXPECT_TRUE(RunAndCompareTwoModules(fallback_case.hlo, fallback_case.hlo,
                                          ConfigWithHipDnn(true),
                                          ConfigWithHipDnn(false), error));
      ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                           ParseAndReturnVerifiedModule(
                               fallback_case.hlo, ConfigWithHipDnn(true)));
      EXPECT_FALSE(RunAndCompare(std::move(module), error))
          << "The convolution has the result of the interpreter now: MIOpen "
             "runs it correctly, and it is to be compared with it.";
      break;
    }
    default:
      ExpectCorrectWithAndWithoutHipDnn(fallback_case.hlo,
                                        ConfigWithHipDnn(true),
                                        ErrorSpecFor(fallback_case.type));
      break;
  }
}

INSTANTIATE_TEST_SUITE_P(
    All, AMDGPUCompilerFallbackExecutionTest,
    ::testing::ValuesIn(FallbackCasesFor(FallbackStage::kExecution)),
    FallbackCaseName);

// The operands and the result of a convolution that hipDNN runs have one
// type. A convolution that mixes types does not get to the passes of hipDNN as
// it is: the compiler converts its operands or its result first, and what is
// left is a convolution of one type, which hipDNN runs.
TEST_F(AMDGPUCompilerTest, ConvolutionOfMixedTypesIsConvertedForHipDnn) {
  struct MixedTypes {
    absl::string_view input;
    absl::string_view filter;
    absl::string_view result;
    // The type that the convolution is computed in, and the type of the
    // result of the module.
    PrimitiveType convolution_type;
    PrimitiveType result_type;
  };
  for (const MixedTypes& types : {MixedTypes{"f16", "f16", "f32", F32, F32},
                                  MixedTypes{"bf16", "bf16", "f32", F32, F32},
                                  MixedTypes{"f16", "f32", "f32", F32, F32},
                                  MixedTypes{"f32", "f16", "f32", F32, F32},
                                  MixedTypes{"f16", "bf16", "f32", F32, F32},
                                  MixedTypes{"f32", "f32", "f16", F32, F16},
                                  MixedTypes{"s8", "s8", "f32", F32, F32}}) {
    const std::string hlo =
        absl::Substitute(R"(
  ENTRY main {
    input = $0[2,8,12,14] parameter(0)
    filter = $1[16,8,3,3] parameter(1)
    ROOT conv = $2[2,16,12,14] convolution(input, filter),
      window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_oi01->bf01
  })",
                         types.input, types.filter, types.result);
    SCOPED_TRACE(hlo);
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> optimized_module,
                         GetOptimizedModule(hlo, ConfigWithHipDnn(true)));
    const Convolutions convolutions = FindConvolutions(*optimized_module);
    ASSERT_THAT(convolutions.hipdnn_fusions, SizeIs(1))
        << optimized_module->ToString();
    EXPECT_THAT(convolutions.miopen_custom_calls, IsEmpty());
    EXPECT_THAT(convolutions.others, IsEmpty());
    const HloConvolutionInstruction* conv =
        ConvolutionOf(convolutions.hipdnn_fusions[0]);
    EXPECT_EQ(conv->convolution_kind(), CONVOLUTION_KIND_FPROP);
    EXPECT_EQ(conv->shape().element_type(), types.convolution_type);
    EXPECT_EQ(conv->operand(0)->shape().element_type(), types.convolution_type);
    EXPECT_EQ(conv->operand(1)->shape().element_type(), types.convolution_type);
    ExpectCorrectWithAndWithoutHipDnn(hlo, ConfigWithHipDnn(true),
                                      ErrorSpecFor(types.result_type));
  }
}

// A convolution without spatial dimensions is not one that the passes hand
// over to hipDNN (IsConvSupportedByHipDnn): MIOpen runs it, see the fallback
// cases above. hipDNN does run a fusion of such a convolution that is written
// by hand, as a convolution with a 1x1 window, and its result is right.
TEST_F(AMDGPUCompilerTest, HandWrittenFusionWithoutSpatialDimensionsRuns) {
  constexpr absl::string_view kHlo = R"(
  fused_conv {
    p0 = f32[10,5] parameter(0)
    p1 = f32[7,5] parameter(1)
    ROOT conv = f32[10,7] convolution(p0, p1), window={},
      dim_labels=bf_oi->bf, convolution_kind=fprop
  }

  ENTRY main {
    input = f32[10,5] parameter(0)
    filter = f32[7,5] parameter(1)
    ROOT fusion = f32[10,7] fusion(input, filter), kind=kCustom,
      calls=fused_conv,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$fusion"}}
  })";
  for (bool deterministic : {false, true}) {
    SCOPED_TRACE(absl::StrCat("deterministic: ", deterministic));
    HloModuleConfig config = ConfigWithHipDnn(true);
    if (deterministic) {
      config.mutable_debug_options().set_xla_gpu_deterministic_ops(true);
    } else {
      config.mutable_debug_options().set_xla_gpu_autotune_level(0);
    }
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> optimized_module,
                         GetOptimizedModule(kHlo, config));
    const Convolutions convolutions = FindConvolutions(*optimized_module);
    ASSERT_THAT(convolutions.hipdnn_fusions, SizeIs(1));
    EXPECT_THAT(convolutions.miopen_custom_calls, IsEmpty());
    EXPECT_THAT(convolutions.others, IsEmpty());
    EXPECT_EQ(PlanOf(convolutions.hipdnn_fusions[0]), deterministic ? 1 : 0);
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         ParseAndReturnVerifiedModule(kHlo, config));
    EXPECT_TRUE(RunAndCompare(std::move(module), ErrorSpecFor(F32)));
  }
}

// An f32 convolution that requests the highest precision is one that hipDNN
// runs, like any other: its engines do not lower the precision of their
// inputs. (cuDNN gets none of them, because it cannot be kept from TF32.)
TEST_F(AMDGPUCompilerTest, ConvolutionOfHighestPrecisionIsHipDnnFusion) {
  constexpr absl::string_view kHlo = R"(
  ENTRY main {
    input = f32[2,8,12,14] parameter(0)
    filter = f32[16,8,3,3] parameter(1)
    ROOT conv = f32[2,16,12,14] convolution(input, filter),
      window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_oi01->bf01,
      operand_precision={highest,highest}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> optimized_module,
                       GetOptimizedModule(kHlo, ConfigWithHipDnn(true)));
  const Convolutions convolutions = FindConvolutions(*optimized_module);
  EXPECT_THAT(convolutions.hipdnn_fusions, SizeIs(1));
  EXPECT_THAT(convolutions.miopen_custom_calls, IsEmpty());
  EXPECT_THAT(convolutions.others, IsEmpty());
  ExpectCorrectWithAndWithoutHipDnn(kHlo, ConfigWithHipDnn(true),
                                    ErrorSpecFor(F32));
}

// hipDNN has two plans for a convolution: the first one is the plan of an
// engine that is not deterministic, the second one that of the deterministic
// engine. With determinism required the first plan cannot be built, and the
// convolution gets the second one.
TEST_F(AMDGPUCompilerTest, DeterminismSelectsTheDeterministicPlan) {
  for (absl::string_view convolution :
       {kForwardConvolution, kBackwardInputConvolution,
        kBackwardFilterConvolution}) {
    const std::string hlo = absl::Substitute(convolution, "f32");
    SCOPED_TRACE(hlo);
    HloModuleConfig config = ConfigWithHipDnn(true);
    config.mutable_debug_options().set_xla_gpu_deterministic_ops(true);
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> optimized_module,
                         GetOptimizedModule(hlo, config));
    const Convolutions convolutions = FindConvolutions(*optimized_module);
    ASSERT_THAT(convolutions.hipdnn_fusions, SizeIs(1));
    EXPECT_THAT(convolutions.miopen_custom_calls, IsEmpty());
    EXPECT_THAT(convolutions.others, IsEmpty());
    EXPECT_EQ(PlanOf(convolutions.hipdnn_fusions[0]), 1);
    ExpectCorrectWithAndWithoutHipDnn(hlo, config, ErrorSpecFor(F32));
  }
}

// The two kinds of convolutions work side by side in a module.
TEST_F(AMDGPUCompilerTest, HipDnnAndMIOpenConvolutionsInOneModule) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> optimized_module,
      GetOptimizedModule(kHipDnnAndMIOpenConvolutions, ConfigWithHipDnn(true)));
  const Convolutions convolutions = FindConvolutions(*optimized_module);
  ASSERT_THAT(convolutions.hipdnn_fusions, SizeIs(1));
  EXPECT_EQ(ConvolutionOf(convolutions.hipdnn_fusions[0])
                ->convolution_dimension_numbers()
                .input_spatial_dimensions_size(),
            2);
  ASSERT_THAT(convolutions.miopen_custom_calls, SizeIs(1));
  EXPECT_EQ(convolutions.miopen_custom_calls[0]
                ->convolution_dimension_numbers()
                .input_spatial_dimensions_size(),
            0);
  EXPECT_THAT(convolutions.others, IsEmpty());
  ExpectCorrectWithAndWithoutHipDnn(kHipDnnAndMIOpenConvolutions,
                                    ConfigWithHipDnn(true), ErrorSpecFor(F32));
}

// Convolutions of a module that are the same are compiled to one hipDNN
// graph, which each of their fusions runs, next to another convolution.
TEST_F(AMDGPUCompilerTest, SameConvolutionSeveralTimesInOneModule) {
  constexpr absl::string_view kHlo = R"(
  ENTRY main {
    input = f32[2,8,12,14] parameter(0)
    filter1 = f32[8,8,3,3] parameter(1)
    filter2 = f32[8,8,3,3] parameter(2)
    filter3 = f32[8,8,3,3] parameter(3)
    filter4 = f32[16,8,3,3] parameter(4)
    conv1 = f32[2,8,12,14] convolution(input, filter1),
      window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_oi01->bf01
    conv2 = f32[2,8,12,14] convolution(conv1, filter2),
      window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_oi01->bf01
    conv3 = f32[2,8,12,14] convolution(conv2, filter3),
      window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_oi01->bf01
    ROOT conv4 = f32[2,16,6,7] convolution(conv3, filter4),
      window={size=3x3 stride=2x2 pad=1_1x1_1}, dim_labels=bf01_oi01->bf01
  })";
  for (bool autotune : {true, false}) {
    SCOPED_TRACE(absl::StrCat("autotune: ", autotune));
    HloModuleConfig config = ConfigWithHipDnn(true);
    if (!autotune) {
      config.mutable_debug_options().set_xla_gpu_autotune_level(0);
    }
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> optimized_module,
                         GetOptimizedModule(kHlo, config));
    const Convolutions convolutions = FindConvolutions(*optimized_module);
    EXPECT_THAT(convolutions.hipdnn_fusions, SizeIs(4));
    EXPECT_THAT(convolutions.miopen_custom_calls, IsEmpty());
    EXPECT_THAT(convolutions.others, IsEmpty());
    ExpectCorrectWithAndWithoutHipDnn(kHlo, config, ErrorSpecFor(F32));
  }
}

// A call that is annotated with a stream is compiled to a computation of
// another execution thread than the main one. The convolutions of that
// computation become hipDNN fusions like the others, and their graphs are
// compiled.
TEST_F(AMDGPUCompilerTest, ConvolutionOfStreamAnnotatedCallIsHipDnnFusion) {
  constexpr absl::string_view kHlo = R"(
  annotated {
    input = f32[2,8,12,14] parameter(0)
    filter = f32[16,8,3,3] parameter(1)
    ROOT conv = f32[2,16,12,14] convolution(input, filter),
      window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_oi01->bf01
  }

  ENTRY main {
    input = f32[2,8,12,14] parameter(0)
    filter = f32[16,8,3,3] parameter(1)
    ROOT call = f32[2,16,12,14] call(input, filter), to_apply=annotated,
      frontend_attributes={_xla_stream_annotation="1",inlineable="false"}
  })";
  HloModuleConfig config = ConfigWithHipDnn(true);
  config.mutable_debug_options().set_xla_gpu_experimental_stream_annotation(
      true);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> optimized_module,
                       GetOptimizedModule(kHlo, config));
  const Convolutions convolutions = FindConvolutions(*optimized_module);
  ASSERT_THAT(convolutions.hipdnn_fusions, SizeIs(1))
      << optimized_module->ToString();
  EXPECT_THAT(convolutions.miopen_custom_calls, IsEmpty());
  EXPECT_THAT(convolutions.others, IsEmpty());
  EXPECT_EQ(convolutions.hipdnn_fusions[0]->parent()->execution_thread(),
            HloInstruction::kParallelExecutionThread)
      << optimized_module->ToString();

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo, config));
  EXPECT_TRUE(RunAndCompare(std::move(module), ErrorSpecFor(F32)));
}

// --xla_gpu_experimental_disable_binary_libraries takes the libraries out of
// the compiler, hipDNN among them: with it the flag changes nothing, and XLA
// compiles the convolution itself.
TEST_F(AMDGPUCompilerTest, NoHipDnnFusionWithoutBinaryLibraries) {
  const std::string hlo = absl::Substitute(kForwardConvolution, "f32");
  for (bool enable_hipdnn : {false, true}) {
    SCOPED_TRACE(absl::StrCat("hipDNN: ", enable_hipdnn));
    HloModuleConfig config = ConfigWithHipDnn(enable_hipdnn);
    config.mutable_debug_options()
        .set_xla_gpu_experimental_disable_binary_libraries(true);
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> optimized_module,
                         GetOptimizedModule(hlo, config));
    const Convolutions convolutions = FindConvolutions(*optimized_module);
    EXPECT_THAT(convolutions.hipdnn_fusions, IsEmpty());
    EXPECT_THAT(convolutions.miopen_custom_calls, IsEmpty());
    EXPECT_THAT(convolutions.others, SizeIs(1));
    EXPECT_THAT(optimized_module->ToString(),
                AllOf(Not(HasSubstr(kCuDnnFusionKind)),
                      Not(HasSubstr("convolution_kind"))));
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         ParseAndReturnVerifiedModule(hlo, config));
    EXPECT_TRUE(RunAndCompare(std::move(module), ErrorSpecFor(F32)));
  }
}

// hipDNN does not say why it declines a graph: the error of the compilation
// says how to find out. No pass makes a cuDNN fusion of a convolution that
// hipDNN declines, this one is written by hand.
TEST_F(AMDGPUCompilerTest, ReportsAConvolutionThatHipDnnDeclines) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kFusionThatHipDnnDeclines,
                                                    ConfigWithHipDnn(true)));
  EXPECT_THAT(
      CreateExecutable(std::move(module), /*run_hlo_passes=*/true).status(),
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("No engine configurations available"),
                     HasSubstr("HIPDNN_LOG_LEVEL=info"))));

  // Where no config is searched for the fusion, the fusion that the DNN
  // library declines is left to the emitters of XLA, as it is on other
  // devices, and its result is right.
  HloModuleConfig config = ConfigWithHipDnn(true);
  config.mutable_debug_options().set_xla_gpu_autotune_level(0);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> optimized_module,
                       GetOptimizedModule(kFusionThatHipDnnDeclines, config));
  EXPECT_THAT(FindConvolutions(*optimized_module).hipdnn_fusions, IsEmpty());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module_without_autotuning,
      ParseAndReturnVerifiedModule(kFusionThatHipDnnDeclines, config));
  EXPECT_TRUE(
      RunAndCompare(std::move(module_without_autotuning), ErrorSpecFor(F32)));
}

// What is run from a graph of the DNN library needs hipDNN on a ROCm device.
// No pass produces such an instruction without the flag: a module that comes
// with one fails to compile, with an error that names the flag.
TEST_F(AMDGPUCompilerTest, ReportsACudnnFusionWithoutHipDnn) {
  constexpr absl::string_view kHlo = R"(
  fused_conv {
    p0 = f32[2,8,12,14] parameter(0)
    p1 = f32[16,8,3,3] parameter(1)
    ROOT conv = f32[2,16,12,14] convolution(p0, p1),
      window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_oi01->bf01,
      convolution_kind=fprop
  }

  ENTRY main {
    input = f32[2,8,12,14] parameter(0)
    filter = f32[16,8,3,3] parameter(1)
    ROOT conv_fusion = f32[2,16,12,14] fusion(input, filter), kind=kCustom,
      calls=fused_conv,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$fusion"}}
  })";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kHlo, ConfigWithHipDnn(false)));
  EXPECT_THAT(
      CreateExecutable(std::move(module), /*run_hlo_passes=*/false).status(),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               AllOf(HasSubstr("conv_fusion"),
                     HasSubstr("--xla_gpu_enable_hipdnn=true"))));

  // The same module compiles and runs with the flag.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> hipdnn_module,
      ParseAndReturnVerifiedModule(kHlo, ConfigWithHipDnn(true)));
  EXPECT_TRUE(RunAndCompare(std::move(hipdnn_module), ErrorSpecFor(F32)));
}

// Fused attention, as a frontend makes a custom call of it for the DNN
// library: softmax(q * k^T) * v, for bf16[2,4,64,32] tensors.
constexpr absl::string_view kFusedAttention = R"(
  ENTRY main {
    q = bf16[2,4,64,32] parameter(0)
    k = bf16[2,4,64,32] parameter(1)
    v = bf16[2,4,64,32] parameter(2)
    fmha = (bf16[2,4,64,32], u8[0]) custom-call(q, k, v),
      custom_call_target="__cudnn$fmhaSoftmax",
      operand_layout_constraints={bf16[2,4,64,32]{3,2,1,0},
                                  bf16[2,4,64,32]{3,2,1,0},
                                  bf16[2,4,64,32]{3,2,1,0}},
      backend_config={"cudnn_fmha_backend_config": {
        "algorithm": {"algo_id": "0", "math_type": "TENSOR_OP_MATH",
                      "tuning_knobs": {"17": "1", "24": "0"},
                      "workspace_size": "0"},
        "fmha_scale": 1, "dropout_rate": 0,
        "bmm1_dot_dimension_numbers": {
          "lhs_contracting_dimensions": ["3"],
          "rhs_contracting_dimensions": ["3"],
          "lhs_batch_dimensions": ["0", "1"],
          "rhs_batch_dimensions": ["0", "1"]},
        "bmm2_dot_dimension_numbers": {
          "lhs_contracting_dimensions": ["3"],
          "rhs_contracting_dimensions": ["2"],
          "lhs_batch_dimensions": ["0", "1"],
          "rhs_batch_dimensions": ["0", "1"]},
        "intermediate_tensor_shape": {
          "element_type": "BF16", "dimensions": ["2", "4", "64", "64"],
          "layout": {"minor_to_major": ["3", "2", "1", "0"]},
          "is_dynamic_dimension": [false, false, false, false]},
        "seed": "42", "is_flash_attention": true, "mask_type": "NO_MASK"}}
    ROOT result = bf16[2,4,64,32] get-tuple-element(fmha), index=0
  })";

// The same attention in instructions of HLO.
constexpr absl::string_view kAttention = R"(
  maximum {
    a = f32[] parameter(0)
    b = f32[] parameter(1)
    ROOT max = f32[] maximum(a, b)
  }

  sum {
    a = f32[] parameter(0)
    b = f32[] parameter(1)
    ROOT add = f32[] add(a, b)
  }

  ENTRY main {
    q = bf16[2,4,64,32] parameter(0)
    k = bf16[2,4,64,32] parameter(1)
    v = bf16[2,4,64,32] parameter(2)
    q32 = f32[2,4,64,32] convert(q)
    k32 = f32[2,4,64,32] convert(k)
    v32 = f32[2,4,64,32] convert(v)
    scores = f32[2,4,64,64] dot(q32, k32),
      lhs_batch_dims={0,1}, rhs_batch_dims={0,1},
      lhs_contracting_dims={3}, rhs_contracting_dims={3}
    minus_infinity = f32[] constant(-inf)
    maxima = f32[2,4,64] reduce(scores, minus_infinity), dimensions={3},
      to_apply=maximum
    maxima_broadcast = f32[2,4,64,64] broadcast(maxima), dimensions={0,1,2}
    shifted = f32[2,4,64,64] subtract(scores, maxima_broadcast)
    exponentials = f32[2,4,64,64] exponential(shifted)
    zero = f32[] constant(0)
    sums = f32[2,4,64] reduce(exponentials, zero), dimensions={3},
      to_apply=sum
    sums_broadcast = f32[2,4,64,64] broadcast(sums), dimensions={0,1,2}
    weights = f32[2,4,64,64] divide(exponentials, sums_broadcast)
    result = f32[2,4,64,32] dot(weights, v32),
      lhs_batch_dims={0,1}, rhs_batch_dims={0,1},
      lhs_contracting_dims={3}, rhs_contracting_dims={2}
    ROOT converted = bf16[2,4,64,32] convert(result)
  })";

// With the flag, hipDNN compiles and runs fused attention: the custom calls
// of it are the ones that cuDNN runs on a CUDA device.
TEST_F(AMDGPUCompilerTest, FusedAttentionRunsWithHipDnn) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> optimized_module,
      GetOptimizedModule(kFusedAttention, ConfigWithHipDnn(true)));
  int fused_attention_calls = 0;
  for (const HloInstruction* instruction :
       optimized_module->entry_computation()->instructions()) {
    fused_attention_calls += IsCustomCallTofMHA(*instruction);
  }
  EXPECT_EQ(fused_attention_calls, 1) << optimized_module->ToString();

  EXPECT_TRUE(RunAndCompareTwoModules(
      kFusedAttention, kAttention, ConfigWithHipDnn(true),
      ConfigWithHipDnn(false), ErrorSpec{/*aabs=*/2e-2, /*arel=*/2e-2}));
}

// Without the flag nothing runs fused attention on a ROCm device. The error
// of the compilation names the flag.
TEST_F(AMDGPUCompilerTest, FusedAttentionNeedsHipDnn) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kFusedAttention, ConfigWithHipDnn(false)));
  EXPECT_THAT(
      CreateExecutable(std::move(module), /*run_hlo_passes=*/true).status(),
      StatusIs(
          absl::StatusCode::kFailedPrecondition,
          AllOf(HasSubstr("fmha"), HasSubstr("--xla_gpu_enable_hipdnn=true"))));
}

// hipDNN compiles a graph on the device that runs it.
TEST_F(AMDGPUCompilerTest, ReportsThatHipDnnNeedsADevice) {
  const std::string hlo = absl::Substitute(kForwardConvolution, "f32");
  Compiler::CompileOptions compile_options;
  compile_options.gpu_topology =
      GetSingleDeviceGpuTopology(/*platform_version=*/"", gpu_target_config());

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(hlo, ConfigWithHipDnn(true)));
  EXPECT_THAT(
      compiler()
          ->RunHloPasses(std::move(module), /*executor=*/nullptr,
                         compile_options)
          .status(),
      StatusIs(absl::StatusCode::kUnimplemented,
               AllOf(HasSubstr("hipDNN cannot be used without a device"),
                     HasSubstr("--xla_gpu_enable_hipdnn"))));
}

}  // namespace
}  // namespace gpu
}  // namespace xla
