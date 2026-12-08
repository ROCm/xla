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

#include "xla/backends/gpu/hlo/transforms/fusion/fusion_pipeline.h"

#include <memory>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/string_view.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/pass/hlo_pass_pipeline.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/service/gpu/cublas_cudnn.h"
#include "xla/service/gpu/gpu_device_info_for_tests.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/service/hlo_module_config.h"
#include "xla/shape.h"
#include "xla/stream_executor/device_description.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {
namespace {

using ::testing::IsEmpty;
using ::testing::SizeIs;

// A forward convolution with a kind, as ConvKindAssignment leaves it, followed
// by a bias and a ReLU. The numbers of input and output features are odd.
constexpr absl::string_view kConvBiasRelu = R"(
    HloModule Test

    ENTRY Test {
      input = f16[2,9,9,3] parameter(0)
      filter = f16[3,3,3,5] parameter(1)
      bias = f16[5] parameter(2)
      conv = f16[2,9,9,5] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f, convolution_kind=fprop
      bias_broadcast = f16[2,9,9,5] broadcast(bias), dimensions={3}
      sum = f16[2,9,9,5] add(conv, bias_broadcast)
      zero = f16[] constant(0)
      zeros = f16[2,9,9,5] broadcast(zero), dimensions={}
      ROOT relu = f16[2,9,9,5] maximum(sum, zeros)
    })";

class FusionPipelineTest : public HloHardwareIndependentTestBase {
 protected:
  FusionPipelineTest() { RegisterSymbolicExprStorage(&mlir_context_); }

  // Parses `kConvBiasRelu` and runs the fusion pipeline for `device_info` on
  // it.
  void RunFusionPipeline(const se::DeviceDescription& device_info,
                         bool enable_hipdnn, bool enable_conv_fusion) {
    HloModuleConfig config = GetModuleConfigForTest();
    DebugOptions& debug_options = config.mutable_debug_options();
    debug_options.set_xla_gpu_enable_hipdnn(enable_hipdnn);
    debug_options.set_xla_gpu_experimental_enable_conv_fusion(
        enable_conv_fusion);
    ASSERT_OK_AND_ASSIGN(module_,
                         ParseAndReturnVerifiedModule(kConvBiasRelu, config));
    GpuAliasInfo alias_info(device_info);
    HloPassPipeline pipeline = FusionPipeline(
        module_->config().debug_options(), HloCostAnalysis::DefaultShapeSize,
        &alias_info, /*thread_pool=*/nullptr, device_info, &mlir_context_);
    ASSERT_OK(pipeline.Run(module_.get()).status());
  }

  // Returns the fusions of the entry computation that a DNN library runs.
  std::vector<const HloInstruction*> DnnFusions() const {
    std::vector<const HloInstruction*> fusions;
    for (const HloInstruction* hlo :
         module_->entry_computation()->instructions()) {
      if (IsCudnnFusion(*hlo)) {
        fusions.push_back(hlo);
      }
    }
    return fusions;
  }

  // Returns the convolution of a DNN fusion.
  static const HloInstruction* Convolution(const HloInstruction* fusion) {
    return hlo_query::GetFirstInstructionWithOpcode(
        *fusion->fused_instructions_computation(), HloOpcode::kConvolution);
  }

  mlir::MLIRContext mlir_context_;
  std::unique_ptr<VerifiedHloModule> module_;
};

// On ROCm with --xla_gpu_enable_hipdnn the convolution, its bias and its ReLU
// become one fusion for hipDNN, and nothing prepares the convolution for
// cuDNN.
TEST_F(FusionPipelineTest, HipDnnRewritesConvolutionAsFusion) {
  RunFusionPipeline(TestGpuDeviceInfo::AMDMI350DeviceInfo(),
                    /*enable_hipdnn=*/true, /*enable_conv_fusion=*/false);
  SCOPED_TRACE(module_->ToString());
  const std::vector<const HloInstruction*> fusions = DnnFusions();
  ASSERT_THAT(fusions, SizeIs(1));
  EXPECT_EQ(module_->entry_computation()->root_instruction(), fusions[0]);
  EXPECT_EQ(fusions[0]->operand_count(), 3);
  const HloInstruction* conv = Convolution(fusions[0]);
  ASSERT_NE(conv, nullptr);
  EXPECT_EQ(conv->operand(0)->shape().dimensions(3), 3);
  EXPECT_EQ(conv->shape().dimensions(3), 5);
  EXPECT_EQ(fusions[0]
                ->fused_instructions_computation()
                ->root_instruction()
                ->opcode(),
            HloOpcode::kMaximum);
}

// The cuDNN flag does not change that.
TEST_F(FusionPipelineTest, HipDnnTakesPrecedenceOverCudnnConvFusionOnRocm) {
  RunFusionPipeline(TestGpuDeviceInfo::AMDMI350DeviceInfo(),
                    /*enable_hipdnn=*/true, /*enable_conv_fusion=*/true);
  SCOPED_TRACE(module_->ToString());
  const std::vector<const HloInstruction*> fusions = DnnFusions();
  ASSERT_THAT(fusions, SizeIs(1));
  const HloInstruction* conv = Convolution(fusions[0]);
  ASSERT_NE(conv, nullptr);
  EXPECT_EQ(conv->operand(0)->shape().dimensions(3), 3);
  EXPECT_EQ(conv->shape().dimensions(3), 5);
}

// Without the flag the pipeline does not rewrite convolutions on ROCm.
TEST_F(FusionPipelineTest, NoConvolutionFusionOnRocmWithoutHipDnn) {
  RunFusionPipeline(TestGpuDeviceInfo::AMDMI350DeviceInfo(),
                    /*enable_hipdnn=*/false, /*enable_conv_fusion=*/false);
  SCOPED_TRACE(module_->ToString());
  EXPECT_THAT(DnnFusions(), IsEmpty());
  EXPECT_NE(hlo_query::GetFirstInstructionWithOpcode(
                *module_->entry_computation(), HloOpcode::kConvolution),
            nullptr);
}

// The flag does not replace the cuDNN flag on ROCm, and has no effect on CUDA:
// in both cases the convolution is prepared for cuDNN, which pads its features
// to even numbers.
TEST_F(FusionPipelineTest, HipDnnFlagDoesNotChangeCudnnConvFusion) {
  struct TestCase {
    se::DeviceDescription device_info;
    bool enable_hipdnn;
  };
  const TestCase test_cases[] = {
      {TestGpuDeviceInfo::AMDMI350DeviceInfo(), /*enable_hipdnn=*/false},
      {TestGpuDeviceInfo::RTXA6000DeviceInfo(), /*enable_hipdnn=*/false},
      {TestGpuDeviceInfo::RTXA6000DeviceInfo(), /*enable_hipdnn=*/true},
  };
  for (const TestCase& test_case : test_cases) {
    SCOPED_TRACE(test_case.device_info.gpu_compute_capability().ToString());
    SCOPED_TRACE(test_case.enable_hipdnn);
    RunFusionPipeline(test_case.device_info, test_case.enable_hipdnn,
                      /*enable_conv_fusion=*/true);
    SCOPED_TRACE(module_->ToString());
    const std::vector<const HloInstruction*> fusions = DnnFusions();
    ASSERT_THAT(fusions, SizeIs(1));
    const HloInstruction* conv = Convolution(fusions[0]);
    ASSERT_NE(conv, nullptr);
    EXPECT_EQ(conv->operand(0)->shape().dimensions(3), 4);
    EXPECT_EQ(conv->shape().dimensions(3), 6);
  }
}

}  // namespace
}  // namespace gpu
}  // namespace xla
