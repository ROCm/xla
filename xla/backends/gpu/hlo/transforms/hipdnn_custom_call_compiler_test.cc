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

// The fused attention path of --xla_gpu_enable_hipdnn, without a device: how
// the custom calls are described to hipDNN and what the compiler pass stores
// and reports. hipDNN is a fake here; the tests that run the real one are in
// xla/backends/gpu/tests/gpu_fused_mha_test.cc.

#include "xla/backends/gpu/hlo/transforms/hipdnn_custom_call_compiler.h"

#include <memory>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/hlo/transforms/fake_hipdnn.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/ir_emission_utils.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/rocm/hipdnn_graph_spec.pb.h"
#include "xla/stream_executor/rocm/rocm_hipdnn.h"
#include "xla/tsl/protobuf/dnn.pb.h"
#include "xla/tsl/util/proto/proto_matchers.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::SizeIs;
using ::tsl::proto_testing::EqualsProto;

// The backend config JAX gives a fused attention call on tensors laid out as
// [batch, heads, sequence, head dim]. $MASK, $EXTRA and the shape of the
// attention probabilities vary.
constexpr absl::string_view kBnthConfig =
    R"({"cudnn_fmha_backend_config":{"fmha_scale":0.5,)"
    R"("bmm1_dot_dimension_numbers":{"lhs_contracting_dimensions":["3"],)"
    R"("rhs_contracting_dimensions":["3"],"lhs_batch_dimensions":["0","1"],)"
    R"("rhs_batch_dimensions":["0","1"]},)"
    R"("bmm2_dot_dimension_numbers":{"lhs_contracting_dimensions":["3"],)"
    R"("rhs_contracting_dimensions":["2"],"lhs_batch_dimensions":["0","1"],)"
    R"("rhs_batch_dimensions":["0","1"]},)"
    R"("bmm1_grad_gemm1_dot_dimension_numbers":{)"
    R"("lhs_contracting_dimensions":["2"],"rhs_contracting_dimensions":["2"],)"
    R"("lhs_batch_dimensions":["0","1"],"rhs_batch_dimensions":["0","1"]},)"
    R"("bmm1_grad_gemm2_dot_dimension_numbers":{)"
    R"("lhs_contracting_dimensions":["3"],"rhs_contracting_dimensions":["2"],)"
    R"("lhs_batch_dimensions":["0","1"],"rhs_batch_dimensions":["0","1"]},)"
    R"("bmm2_grad_gemm1_dot_dimension_numbers":{)"
    R"("lhs_contracting_dimensions":["2"],"rhs_contracting_dimensions":["2"],)"
    R"("lhs_batch_dimensions":["0","1"],"rhs_batch_dimensions":["0","1"]},)"
    R"("bmm2_grad_gemm2_dot_dimension_numbers":{)"
    R"("lhs_contracting_dimensions":["3"],"rhs_contracting_dimensions":["3"],)"
    R"("lhs_batch_dimensions":["0","1"],"rhs_batch_dimensions":["0","1"]},)"
    R"("intermediate_tensor_shape":{"element_type":"BF16",)"
    R"("dimensions":["2","4","16","24"],)"
    R"("layout":{"minor_to_major":["3","2","1","0"]},)"
    R"("is_dynamic_dimension":[false,false,false,false]},)"
    R"("is_flash_attention":true,"mask_type":"$MASK"$EXTRA}})";

std::string Config(absl::string_view mask = "NO_MASK",
                   absl::string_view extra = "") {
  return absl::StrReplaceAll(kBnthConfig, {{"$MASK", mask}, {"$EXTRA", extra}});
}

// Q is [2,4,16,32], K and V are [2,4,24,32]: batch 2, 4 heads, 16 queries,
// 24 keys, head dim 32.
std::string ForwardHlo(absl::string_view config, bool with_stats = false) {
  return absl::StrCat(R"(
    ENTRY e {
      q = bf16[2,4,16,32] parameter(0)
      k = bf16[2,4,24,32] parameter(1)
      v = bf16[2,4,24,32] parameter(2)
      fmha = )",
                      with_stats ? "(bf16[2,4,16,32], f32[2,4,16], u8[0])"
                                 : "(bf16[2,4,16,32], u8[0])",
                      R"( custom-call(q, k, v),
        custom_call_target="__cudnn$fmhaSoftmax", backend_config=)",
                      config, R"(
      ROOT o = bf16[2,4,16,32] get-tuple-element(fmha), index=0
    })");
}

const HloCustomCallInstruction& CustomCall(const HloModule& module) {
  return *Cast<HloCustomCallInstruction>(
      hlo_query::GetFirstInstructionWithOpcode(*module.entry_computation(),
                                               HloOpcode::kCustomCall));
}

class HipDnnCustomCallCompilerTest : public HloHardwareIndependentTestBase {
 protected:
  absl::StatusOr<se::gpu::HipDnnGraphSpec> Spec(absl::string_view hlo) {
    ABSL_ASSIGN_OR_RETURN(module_, ParseAndReturnVerifiedModule(hlo));
    return HipDnnFmhaSpec(CustomCall(*module_));
  }

  absl::StatusOr<bool> Compile(absl::string_view hlo,
                               absl::StatusOr<se::gpu::HipDnn*> hipdnn) {
    ABSL_ASSIGN_OR_RETURN(module_, ParseAndReturnVerifiedModule(hlo));
    HipDnnCustomCallCompiler compiler(std::move(hipdnn), compiled_graphs_);
    return RunHloPass(&compiler, module_.get());
  }

  std::unique_ptr<HloModule> module_;
  BinaryMap compiled_graphs_;
};

TEST_F(HipDnnCustomCallCompilerTest, ForwardAttention) {
  // The operands of the graph are the operands of the call, then its results.
  // The workspace, the last result, is not part of the graph.
  EXPECT_THAT(Spec(ForwardHlo(Config())), IsOkAndHolds(EqualsProto(R"pb(
                name: "sdpa_fwd"
                io_data_type: kBF16
                tensors {
                  kind: OPERAND
                  name: "q"
                  data_type: kBF16
                  dims: [ 2, 4, 16, 32 ]
                  strides: [ 2048, 512, 32, 1 ]
                  operand_index: 0
                }
                tensors {
                  kind: OPERAND
                  name: "k"
                  data_type: kBF16
                  dims: [ 2, 4, 24, 32 ]
                  strides: [ 3072, 768, 32, 1 ]
                  operand_index: 1
                }
                tensors {
                  kind: OPERAND
                  name: "v"
                  data_type: kBF16
                  dims: [ 2, 4, 24, 32 ]
                  strides: [ 3072, 768, 32, 1 ]
                  operand_index: 2
                }
                tensors {
                  kind: OPERAND
                  name: "o"
                  data_type: kBF16
                  dims: [ 2, 4, 16, 32 ]
                  strides: [ 2048, 512, 32, 1 ]
                  operand_index: 3
                }
                nodes {
                  name: "sdpa"
                  sdpa { q: 0 k: 1 v: 2 result_o: 3 scale: 0.5 }
                }
              )pb")));
}

TEST_F(HipDnnCustomCallCompilerTest, StatisticsAndMasks) {
  // A call that is traced for its gradient also returns the softmax
  // statistics, [batch, heads, sequence] in XLA and one dimension more in the
  // graph.
  ASSERT_OK_AND_ASSIGN(
      const se::gpu::HipDnnGraphSpec spec,
      Spec(ForwardHlo(Config("CAUSAL", R"(,"sliding_window_length":3)"),
                      /*with_stats=*/true)));
  const se::gpu::HipDnnSdpaSpec& sdpa = spec.nodes(0).sdpa();
  EXPECT_TRUE(sdpa.causal_mask());
  EXPECT_FALSE(sdpa.padding_mask());
  EXPECT_EQ(sdpa.sliding_window_length(), 3);
  ASSERT_TRUE(sdpa.has_result_stats());
  const se::gpu::HipDnnTensorSpec& stats = spec.tensors(sdpa.result_stats());
  EXPECT_EQ(stats.data_type(), se::dnn::DataType::kFloat);
  EXPECT_THAT(stats.dims(), ElementsAre(2, 4, 16, 1));
  EXPECT_THAT(stats.strides(), ElementsAre(64, 16, 1, 1));
  EXPECT_EQ(stats.operand_index(), 4);
}

TEST_F(HipDnnCustomCallCompilerTest, SequenceFirstLayoutIsDescribedByStrides) {
  // JAX's default layout is [batch, sequence, heads, head dim]. The graph
  // still sees [batch, heads, sequence, head dim]; the strides tell where the
  // elements are.
  const std::string hlo = absl::StrCat(
      R"(
    ENTRY e {
      q = f16[2,16,4,32] parameter(0)
      k = f16[2,24,4,32] parameter(1)
      v = f16[2,24,4,32] parameter(2)
      ROOT fmha = (f16[2,4,16,32]{3,1,2,0}, u8[0]) custom-call(q, k, v),
        custom_call_target="__cudnn$fmhaSoftmax", backend_config=)",
      R"({"cudnn_fmha_backend_config":{"fmha_scale":1,)"
      R"("bmm1_dot_dimension_numbers":{"lhs_contracting_dimensions":["3"],)"
      R"("rhs_contracting_dimensions":["3"],)"
      R"("lhs_batch_dimensions":["0","2"],"rhs_batch_dimensions":["0","2"]},)"
      R"("bmm2_dot_dimension_numbers":{"lhs_contracting_dimensions":["3"],)"
      R"("rhs_contracting_dimensions":["1"],)"
      R"("lhs_batch_dimensions":["0","1"],"rhs_batch_dimensions":["0","2"]},)"
      R"("mask_type":"NO_MASK"}})",
      "\n    }");
  ASSERT_OK_AND_ASSIGN(const se::gpu::HipDnnGraphSpec spec, Spec(hlo));
  EXPECT_EQ(spec.io_data_type(), se::dnn::DataType::kHalf);
  EXPECT_THAT(spec.tensors(0).dims(), ElementsAre(2, 4, 16, 32));
  EXPECT_THAT(spec.tensors(0).strides(), ElementsAre(2048, 32, 128, 1));
  EXPECT_THAT(spec.tensors(1).dims(), ElementsAre(2, 4, 24, 32));
  EXPECT_THAT(spec.tensors(1).strides(), ElementsAre(3072, 32, 128, 1));
  EXPECT_THAT(spec.tensors(2).dims(), ElementsAre(2, 4, 24, 32));
  EXPECT_THAT(spec.tensors(2).strides(), ElementsAre(3072, 32, 128, 1));
  // The output is [batch, heads, sequence, head dim] with the layout of the
  // operands.
  EXPECT_THAT(spec.tensors(3).dims(), ElementsAre(2, 4, 16, 32));
  EXPECT_THAT(spec.tensors(3).strides(), ElementsAre(2048, 32, 128, 1));
}

TEST_F(HipDnnCustomCallCompilerTest, BiasPaddingAndDropout) {
  const std::string hlo = absl::StrCat(
      R"(
    ENTRY e {
      q = bf16[2,4,16,32] parameter(0)
      k = bf16[2,4,24,32] parameter(1)
      v = bf16[2,4,24,32] parameter(2)
      bias = bf16[1,4,16,24] parameter(3)
      q_lengths = s32[2] parameter(4)
      kv_lengths = s32[2] parameter(5)
      ROOT fmha = (bf16[2,4,16,32], u8[0]) custom-call(
          q, k, v, bias, q_lengths, kv_lengths),
        custom_call_target="__cudnn$fmhaScaleBiasSoftmaxDropout",
        backend_config=)",
      Config("PADDING", R"(,"dropout_rate":0.25,"seed":7)"), "\n    }");
  ASSERT_OK_AND_ASSIGN(const se::gpu::HipDnnGraphSpec spec, Spec(hlo));
  const se::gpu::HipDnnSdpaSpec& sdpa = spec.nodes(0).sdpa();
  EXPECT_TRUE(sdpa.padding_mask());
  EXPECT_FALSE(sdpa.causal_mask());
  EXPECT_FLOAT_EQ(sdpa.dropout_probability(), 0.25f);

  const se::gpu::HipDnnTensorSpec& bias = spec.tensors(sdpa.bias());
  EXPECT_THAT(bias.dims(), ElementsAre(1, 4, 16, 24));
  EXPECT_EQ(bias.operand_index(), 3);
  // One length per batch entry, as [batch, 1, 1, 1].
  const se::gpu::HipDnnTensorSpec& q_lengths = spec.tensors(sdpa.seq_len_q());
  EXPECT_EQ(q_lengths.data_type(), se::dnn::DataType::kInt32);
  EXPECT_THAT(q_lengths.dims(), ElementsAre(2, 1, 1, 1));
  EXPECT_EQ(q_lengths.operand_index(), 4);
  EXPECT_EQ(spec.tensors(sdpa.seq_len_kv()).operand_index(), 5);
  // The seed and the per-execution offset are not operands: hipDNN reads them
  // from host memory when the graph executes.
  const se::gpu::HipDnnTensorSpec& seed = spec.tensors(sdpa.dropout_seed());
  EXPECT_EQ(seed.kind(), se::gpu::HipDnnTensorSpec::HOST_SCALAR);
  EXPECT_EQ(seed.host_scalar(), se::gpu::HipDnnTensorSpec::DROPOUT_SEED);
  EXPECT_EQ(seed.data_type(), se::dnn::DataType::kInt64);
  EXPECT_EQ(spec.tensors(sdpa.dropout_offset()).host_scalar(),
            se::gpu::HipDnnTensorSpec::DROPOUT_OFFSET);
  // The output follows the six operands.
  EXPECT_EQ(spec.tensors(sdpa.result_o()).operand_index(), 6);
}

TEST_F(HipDnnCustomCallCompilerTest, BackwardAttention) {
  // Operands: Q, K, V, the softmax statistics, dO, the bias, O. Results: dQ,
  // dK, dV, the gradient of the bias, the workspace.
  const std::string hlo = absl::StrCat(R"(
    ENTRY e {
      q = bf16[2,4,16,32] parameter(0)
      k = bf16[2,4,24,32] parameter(1)
      v = bf16[2,4,24,32] parameter(2)
      stats = f32[2,4,16] parameter(3)
      d_o = bf16[2,4,16,32] parameter(4)
      bias = bf16[1,4,16,24] parameter(5)
      o = bf16[2,4,16,32] parameter(6)
      ROOT fmha = (bf16[2,4,16,32], bf16[2,4,24,32], bf16[2,4,24,32],
                   bf16[1,4,16,24], u8[0]) custom-call(
          q, k, v, stats, d_o, bias, o),
        custom_call_target="__cudnn$fmhaScaleBiasSoftmaxBackward",
        backend_config=)",
                                       Config(), "\n    }");
  ASSERT_OK_AND_ASSIGN(const se::gpu::HipDnnGraphSpec spec, Spec(hlo));
  EXPECT_EQ(spec.name(), "sdpa_bwd");
  const se::gpu::HipDnnSdpaSpec& sdpa = spec.nodes(0).sdpa();
  EXPECT_TRUE(sdpa.backward());
  EXPECT_FLOAT_EQ(sdpa.scale(), 0.5f);
  auto operand = [&](int tensor) { return spec.tensors(tensor); };
  EXPECT_EQ(operand(sdpa.q()).operand_index(), 0);
  EXPECT_THAT(operand(sdpa.q()).dims(), ElementsAre(2, 4, 16, 32));
  EXPECT_EQ(operand(sdpa.k()).operand_index(), 1);
  EXPECT_THAT(operand(sdpa.k()).dims(), ElementsAre(2, 4, 24, 32));
  EXPECT_EQ(operand(sdpa.v()).operand_index(), 2);
  EXPECT_THAT(operand(sdpa.v()).dims(), ElementsAre(2, 4, 24, 32));
  // The statistics have the layout of the probabilities without their last
  // dimension.
  EXPECT_EQ(operand(sdpa.stats()).operand_index(), 3);
  EXPECT_EQ(operand(sdpa.stats()).data_type(), se::dnn::DataType::kFloat);
  EXPECT_THAT(operand(sdpa.stats()).dims(), ElementsAre(2, 4, 16, 1));
  EXPECT_THAT(operand(sdpa.stats()).strides(), ElementsAre(64, 16, 1, 1));
  EXPECT_EQ(operand(sdpa.d_o()).operand_index(), 4);
  EXPECT_EQ(operand(sdpa.bias()).operand_index(), 5);
  EXPECT_EQ(operand(sdpa.o()).operand_index(), 6);
  EXPECT_THAT(operand(sdpa.o()).dims(), ElementsAre(2, 4, 16, 32));
  EXPECT_EQ(operand(sdpa.result_dq()).operand_index(), 7);
  EXPECT_EQ(operand(sdpa.result_dk()).operand_index(), 8);
  EXPECT_THAT(operand(sdpa.result_dk()).dims(), ElementsAre(2, 4, 24, 32));
  EXPECT_EQ(operand(sdpa.result_dv()).operand_index(), 9);
  EXPECT_EQ(operand(sdpa.result_dbias()).operand_index(), 10);
  EXPECT_THAT(operand(sdpa.result_dbias()).dims(), ElementsAre(1, 4, 16, 24));
}

TEST_F(HipDnnCustomCallCompilerTest, PackedSequences) {
  // Three sequences are packed into every batch entry: the graph sees one
  // batch entry per sequence, with the offsets of the sequences attached to
  // the packed tensors.
  const std::string hlo =
      absl::StrCat(R"(
    ENTRY e {
      q = bf16[2,4,16,32] parameter(0)
      k = bf16[2,4,24,32] parameter(1)
      v = bf16[2,4,24,32] parameter(2)
      q_lengths = s32[6] parameter(3)
      kv_lengths = s32[6] parameter(4)
      q_offsets = s32[7] parameter(5)
      kv_offsets = s32[7] parameter(6)
      ROOT fmha = (bf16[2,4,16,32], u8[0]) custom-call(
          q, k, v, q_lengths, kv_lengths, q_offsets, kv_offsets),
        custom_call_target="__cudnn$fmhaSoftmax", backend_config=)",
                   Config("NO_MASK", R"(,"max_seg_per_batch":3)"), "\n    }");
  ASSERT_OK_AND_ASSIGN(const se::gpu::HipDnnGraphSpec spec, Spec(hlo));
  const se::gpu::HipDnnSdpaSpec& sdpa = spec.nodes(0).sdpa();
  EXPECT_TRUE(sdpa.padding_mask());
  EXPECT_THAT(spec.tensors(sdpa.q()).dims(), ElementsAre(6, 4, 16, 32));
  EXPECT_THAT(spec.tensors(sdpa.seq_len_q()).dims(), ElementsAre(6, 1, 1, 1));
  const int q_offsets = spec.tensors(sdpa.q()).ragged_offset();
  EXPECT_THAT(spec.tensors(q_offsets).dims(), ElementsAre(7, 1, 1, 1));
  EXPECT_EQ(spec.tensors(q_offsets).operand_index(), 5);
  const int kv_offsets = spec.tensors(sdpa.k()).ragged_offset();
  EXPECT_EQ(spec.tensors(kv_offsets).operand_index(), 6);
  EXPECT_EQ(spec.tensors(sdpa.v()).ragged_offset(), kv_offsets);
  EXPECT_EQ(spec.tensors(sdpa.result_o()).ragged_offset(), q_offsets);
  EXPECT_THAT(spec.tensors(sdpa.result_o()).dims(), ElementsAre(6, 4, 16, 32));
}

TEST_F(HipDnnCustomCallCompilerTest, NamesWhatHipDnnHasNoGraphFor) {
  EXPECT_THAT(Spec(ForwardHlo(Config("ALIBI"))),
              StatusIs(absl::StatusCode::kUnimplemented, HasSubstr("ALiBi")));
  EXPECT_THAT(
      Spec(ForwardHlo(Config("NO_MASK", R"(,"is_paged_attention":true)"))),
      StatusIs(absl::StatusCode::kUnimplemented, HasSubstr("paged attention")));
  const std::string fp8 = absl::StrReplaceAll(
      ForwardHlo(Config()), {{"__cudnn$fmhaSoftmax", "__cudnn$fmhaSoftmaxF8"}});
  EXPECT_THAT(Spec(fp8), StatusIs(absl::StatusCode::kUnimplemented,
                                  HasSubstr("FP8 attention")));
}

TEST_F(HipDnnCustomCallCompilerTest, StoresTheGraphAndReservesItsWorkspace) {
  FakeHipDnn hipdnn(/*workspace_size=*/1024);
  EXPECT_THAT(Compile(ForwardHlo(Config()), &hipdnn), IsOkAndHolds(true));

  // The workspace is the last result of the call.
  const HloCustomCallInstruction& call = CustomCall(*module_);
  EXPECT_EQ(ShapeUtil::ByteSizeOf(call.shape().tuple_shapes().back()), 1024);
  // The emitter looks the graph up by the fingerprint of the call as it is
  // now.
  ASSERT_OK_AND_ASSIGN(const std::string fingerprint,
                       FingerprintWithBackendConfig<GpuBackendConfig>(call));
  ASSERT_THAT(compiled_graphs_, SizeIs(1));
  ASSERT_TRUE(compiled_graphs_.contains(fingerprint));
  ASSERT_OK_AND_ASSIGN(
      const se::gpu::HipDnnCompiledGraph compiled,
      se::gpu::ParseHipDnnCompiledGraph(compiled_graphs_.at(fingerprint)));
  EXPECT_EQ(compiled.spec().name(), "sdpa_fwd");
  EXPECT_EQ(compiled.workspace_size(), 1024);
  ASSERT_THAT(hipdnn.compile_requests, SizeIs(1));
  EXPECT_FALSE(hipdnn.compile_requests[0].require_determinism);
}

TEST_F(HipDnnCustomCallCompilerTest, IdenticalCallsShareOneGraph) {
  const std::string config = Config();
  const std::string hlo = absl::StrCat(R"(
    ENTRY e {
      q = bf16[2,4,16,32] parameter(0)
      k = bf16[2,4,24,32] parameter(1)
      v = bf16[2,4,24,32] parameter(2)
      first = (bf16[2,4,16,32], u8[0]) custom-call(q, k, v),
        custom_call_target="__cudnn$fmhaSoftmax", backend_config=)",
                                       config, R"(
      second = (bf16[2,4,16,32], u8[0]) custom-call(q, k, v),
        custom_call_target="__cudnn$fmhaSoftmax", backend_config=)",
                                       config, R"(
      a = bf16[2,4,16,32] get-tuple-element(first), index=0
      b = bf16[2,4,16,32] get-tuple-element(second), index=0
      ROOT sum = bf16[2,4,16,32] add(a, b)
    })");
  FakeHipDnn hipdnn(/*workspace_size=*/512);
  EXPECT_THAT(Compile(hlo, &hipdnn), IsOkAndHolds(true));
  EXPECT_THAT(hipdnn.compiled, SizeIs(1));
  EXPECT_THAT(compiled_graphs_, SizeIs(1));
  for (const HloInstruction* hlo_instruction :
       module_->entry_computation()->instructions()) {
    if (hlo_instruction->opcode() == HloOpcode::kCustomCall) {
      EXPECT_EQ(
          ShapeUtil::ByteSizeOf(hlo_instruction->shape().tuple_shapes().back()),
          512);
    }
  }
}

TEST_F(HipDnnCustomCallCompilerTest, DeterminismIsPartOfTheQuestion) {
  HloModuleConfig config = GetModuleConfigForTest();
  config.mutable_debug_options().set_xla_gpu_deterministic_ops(true);
  ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(ForwardHlo(Config()), config));
  // hipDNN's attention engines are not deterministic.
  FakeHipDnn hipdnn([](const se::gpu::HipDnnGraphSpec&,
                       const se::gpu::HipDnnPlanRequest& request)
                        -> absl::StatusOr<se::gpu::HipDnnPlanInfo> {
    if (request.require_determinism) {
      return absl::UnimplementedError("hipDNN: no engine accepts the graph.");
    }
    return se::gpu::HipDnnPlanInfo{FakeHipDnn::kEngineId, "FAKE_ENGINE", 0};
  });
  HipDnnCustomCallCompiler compiler(&hipdnn, compiled_graphs_);
  EXPECT_THAT(RunHloPass(&compiler, module_.get()),
              StatusIs(absl::StatusCode::kUnimplemented,
                       AllOf(HasSubstr("--xla_gpu_deterministic_ops"),
                             HasSubstr("has no other implementation"),
                             HasSubstr("__cudnn$fmhaSoftmax"))));
  ASSERT_THAT(hipdnn.compile_requests, SizeIs(1));
  EXPECT_TRUE(hipdnn.compile_requests[0].require_determinism);
  EXPECT_THAT(compiled_graphs_, IsEmpty());
}

TEST_F(HipDnnCustomCallCompilerTest,
       MeasuresTheEnginesWhereTheCompilerAutotunes) {
  FakeHipDnn hipdnn(/*workspace_size=*/512);
  ASSERT_OK_AND_ASSIGN(module_,
                       ParseAndReturnVerifiedModule(ForwardHlo(Config())));
  se::gpu::HipDnnMeasurementCache cache;
  cache.directory = "/kept";
  cache.read = false;
  HipDnnCustomCallCompiler measuring(&hipdnn, compiled_graphs_,
                                     /*measure=*/true, cache);
  EXPECT_THAT(RunHloPass(&measuring, module_.get()), IsOkAndHolds(true));
  ASSERT_THAT(hipdnn.compile_requests, SizeIs(1));
  EXPECT_TRUE(hipdnn.compile_requests[0].measure);
  // What is measured is kept where the compiler says, the way it says.
  EXPECT_EQ(hipdnn.compile_requests[0].cache.directory, "/kept");
  EXPECT_FALSE(hipdnn.compile_requests[0].cache.read);
  EXPECT_TRUE(hipdnn.compile_requests[0].cache.write);
  // This stage of the compilation has no allocator: the scratch operands of
  // the measurement come from the device.
  EXPECT_EQ(hipdnn.compile_requests[0].allocator, nullptr);

  // Without it, the engine is the first one of hipDNN's heuristic.
  EXPECT_THAT(Compile(ForwardHlo(Config()), &hipdnn), IsOkAndHolds(true));
  ASSERT_THAT(hipdnn.compile_requests, SizeIs(2));
  EXPECT_FALSE(hipdnn.compile_requests[1].measure);
  EXPECT_THAT(hipdnn.compile_requests[1].cache.directory, IsEmpty());
}

TEST_F(HipDnnCustomCallCompilerTest, ReportsWhyHipDnnCannotRunACall) {
  // Without the flag.
  EXPECT_THAT(Compile(ForwardHlo(Config()),
                      absl::FailedPreconditionError(
                          "hipDNN is disabled. Enable it with "
                          "XLA_FLAGS=--xla_gpu_enable_hipdnn=true.")),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       AllOf(HasSubstr("--xla_gpu_enable_hipdnn=true"),
                             HasSubstr("has no other implementation"),
                             HasSubstr("__cudnn$fmhaSoftmax"))));
  // With a hipDNN that cannot be loaded.
  FakeHipDnn hipdnn;
  hipdnn.unavailable = absl::FailedPreconditionError(
      "hipDNN is not available: libhipdnn_backend.so was not found.");
  EXPECT_THAT(Compile(ForwardHlo(Config()), &hipdnn),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       AllOf(HasSubstr("libhipdnn_backend.so"),
                             HasSubstr("has no other implementation"))));
  // With a call hipDNN has no graph for.
  FakeHipDnn usable;
  EXPECT_THAT(Compile(ForwardHlo(Config("ALIBI")), &usable),
              StatusIs(absl::StatusCode::kUnimplemented, HasSubstr("ALiBi")));
  EXPECT_THAT(usable.compiled, IsEmpty());
}

TEST_F(HipDnnCustomCallCompilerTest, ModulesWithoutAttentionDoNotNeedHipDnn) {
  constexpr absl::string_view kHlo = R"(
    ENTRY e {
      x = f32[4] parameter(0)
      ROOT y = f32[4] negate(x)
    })";
  EXPECT_THAT(
      Compile(kHlo, absl::FailedPreconditionError("hipDNN is disabled.")),
      IsOkAndHolds(false));
  EXPECT_THAT(compiled_graphs_, IsEmpty());
}

}  // namespace
}  // namespace gpu
}  // namespace xla
