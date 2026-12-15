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

// Padding the head dim of fused attention calls hipDNN has no engine for,
// without a device. hipDNN is a fake that takes the head dims a test names;
// the tests that run the real one are in
// xla/backends/gpu/tests/gpu_fused_mha_test.cc.

#include "xla/backends/gpu/hlo/transforms/hipdnn_fmha_head_dim_padding.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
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
#include "xla/backends/gpu/hlo/transforms/fake_hipdnn.h"
#include "xla/backends/gpu/hlo/transforms/hipdnn_custom_call_compiler.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/service/gpu/cublas_cudnn.h"
#include "xla/service/hlo_verifier.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/rocm/hipdnn_graph_spec.pb.h"
#include "xla/stream_executor/rocm/rocm_hipdnn.h"
#include "xla/tsl/util/proto/proto_matchers.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::tsl::proto_testing::EqualsProto;

// The backend config of a fused attention call on tensors laid out as
// [batch, sequence, heads, head dim], which is JAX's default.
constexpr absl::string_view kBtnhConfig =
    R"({"cudnn_fmha_backend_config":{"fmha_scale":0.5,)"
    R"("bmm1_dot_dimension_numbers":{"lhs_contracting_dimensions":["3"],)"
    R"("rhs_contracting_dimensions":["3"],"lhs_batch_dimensions":["0","2"],)"
    R"("rhs_batch_dimensions":["0","2"]},)"
    R"("bmm2_dot_dimension_numbers":{"lhs_contracting_dimensions":["3"],)"
    R"("rhs_contracting_dimensions":["1"],"lhs_batch_dimensions":["0","1"],)"
    R"("rhs_batch_dimensions":["0","2"]},)"
    R"("bmm1_grad_gemm1_dot_dimension_numbers":{)"
    R"("lhs_contracting_dimensions":["2"],"rhs_contracting_dimensions":["1"],)"
    R"("lhs_batch_dimensions":["0","1"],"rhs_batch_dimensions":["0","2"]},)"
    R"("bmm1_grad_gemm2_dot_dimension_numbers":{)"
    R"("lhs_contracting_dimensions":["3"],"rhs_contracting_dimensions":["1"],)"
    R"("lhs_batch_dimensions":["0","1"],"rhs_batch_dimensions":["0","2"]},)"
    R"("bmm2_grad_gemm1_dot_dimension_numbers":{)"
    R"("lhs_contracting_dimensions":["2"],"rhs_contracting_dimensions":["1"],)"
    R"("lhs_batch_dimensions":["0","1"],"rhs_batch_dimensions":["0","2"]},)"
    R"("bmm2_grad_gemm2_dot_dimension_numbers":{)"
    R"("lhs_contracting_dimensions":["3"],"rhs_contracting_dimensions":["3"],)"
    R"("lhs_batch_dimensions":["0","1"],"rhs_batch_dimensions":["0","2"]},)"
    R"("intermediate_tensor_shape":{"element_type":"BF16",)"
    R"("dimensions":["2","4","16","24"],)"
    R"("layout":{"minor_to_major":["3","2","1","0"]},)"
    R"("is_dynamic_dimension":[false,false,false,false]},)"
    R"("is_flash_attention":true,"mask_type":"NO_MASK"}})";

// A forward call as it looks after layout assignment: 2 batch entries, 4
// heads, 16 queries, 24 keys and the head dim $H. The call returns
// [batch, heads, sequence, head dim] in the layout of its operands, and the
// softmax statistics.
std::string ForwardHlo(int64_t head_dim) {
  return absl::StrReplaceAll(
      R"(
    HloModule m

    ENTRY e {
      q = bf16[2,16,4,$H]{3,2,1,0} parameter(0)
      k = bf16[2,24,4,$H]{3,2,1,0} parameter(1)
      v = bf16[2,24,4,$H]{3,2,1,0} parameter(2)
      fmha = (bf16[2,4,16,$H]{3,1,2,0}, f32[2,4,16]{2,1,0}, u8[0]{0}) custom-call(q, k, v),
        custom_call_target="__cudnn$fmhaSoftmax",
        operand_layout_constraints={bf16[2,16,4,$H]{3,2,1,0}, bf16[2,24,4,$H]{3,2,1,0}, bf16[2,24,4,$H]{3,2,1,0}},
        backend_config=$CONFIG
      o = bf16[2,4,16,$H]{3,1,2,0} get-tuple-element(fmha), index=0
      stats = f32[2,4,16]{2,1,0} get-tuple-element(fmha), index=1
      result = bf16[2,16,4,$H]{3,2,1,0} transpose(o), dimensions={0,2,1,3}
      ROOT results = (bf16[2,16,4,$H]{3,2,1,0}, f32[2,4,16]{2,1,0}) tuple(result, stats)
    })",
      {{"$H", absl::StrCat(head_dim)}, {"$CONFIG", kBtnhConfig}});
}

// The backward call that belongs to ForwardHlo(), with a bias. Operands: Q,
// K, V, the softmax statistics, dO, the bias, O. Results: dQ, dK, dV, the
// gradient of the bias, the workspace.
std::string BackwardHlo(int64_t head_dim) {
  return absl::StrReplaceAll(
      R"(
    HloModule m

    ENTRY e {
      q = bf16[2,16,4,$H]{3,2,1,0} parameter(0)
      k = bf16[2,24,4,$H]{3,2,1,0} parameter(1)
      v = bf16[2,24,4,$H]{3,2,1,0} parameter(2)
      stats = f32[2,4,16]{2,1,0} parameter(3)
      d_o = bf16[2,16,4,$H]{3,2,1,0} parameter(4)
      bias = bf16[1,4,16,24]{3,2,1,0} parameter(5)
      o = bf16[2,16,4,$H]{3,2,1,0} parameter(6)
      fmha = (bf16[2,4,16,$H]{3,1,2,0}, bf16[2,4,24,$H]{3,1,2,0}, bf16[2,4,24,$H]{3,1,2,0}, bf16[1,4,16,24]{3,2,1,0}, u8[0]{0}) custom-call(q, k, v, stats, d_o, bias, o),
        custom_call_target="__cudnn$fmhaScaleBiasSoftmaxBackward",
        backend_config=$CONFIG
      d_q = bf16[2,4,16,$H]{3,1,2,0} get-tuple-element(fmha), index=0
      d_k = bf16[2,4,24,$H]{3,1,2,0} get-tuple-element(fmha), index=1
      d_v = bf16[2,4,24,$H]{3,1,2,0} get-tuple-element(fmha), index=2
      d_bias = bf16[1,4,16,24]{3,2,1,0} get-tuple-element(fmha), index=3
      ROOT results = (bf16[2,4,16,$H]{3,1,2,0}, bf16[2,4,24,$H]{3,1,2,0}, bf16[2,4,24,$H]{3,1,2,0}, bf16[1,4,16,24]{3,2,1,0}) tuple(d_q, d_k, d_v, d_bias)
    })",
      {{"$H", absl::StrCat(head_dim)}, {"$CONFIG", kBtnhConfig}});
}

int64_t HeadDim(const se::gpu::HipDnnGraphSpec& spec) {
  return spec.tensors(spec.nodes(0).sdpa().q()).dims(3);
}

// A hipDNN whose attention engines take the head dims `takes` says they do.
// What it is asked about is in `probed`.
std::unique_ptr<FakeHipDnn> HipDnnThatTakes(
    std::function<bool(int64_t head_dim, bool require_determinism)> takes) {
  return std::make_unique<FakeHipDnn>(
      [takes](const se::gpu::HipDnnGraphSpec& spec,
              const se::gpu::HipDnnPlanRequest& request)
          -> absl::StatusOr<se::gpu::HipDnnPlanInfo> {
        if (!takes(HeadDim(spec), request.require_determinism)) {
          return absl::UnimplementedError("no engine accepts the graph");
        }
        return se::gpu::HipDnnPlanInfo{FakeHipDnn::kEngineId, "FAKE_ENGINE", 0};
      });
}

std::vector<int64_t> ProbedHeadDims(const FakeHipDnn& hipdnn) {
  std::vector<int64_t> head_dims;
  for (const se::gpu::HipDnnGraphSpec& spec : hipdnn.probed) {
    head_dims.push_back(HeadDim(spec));
  }
  return head_dims;
}

class HipDnnFmhaHeadDimPaddingTest : public HloHardwareIndependentTestBase {
 protected:
  absl::StatusOr<bool> Run(absl::string_view hlo, se::gpu::HipDnn* hipdnn,
                           bool require_determinism = false) {
    ABSL_ASSIGN_OR_RETURN(module_, ParseAndReturnVerifiedModule(hlo));
    HipDnnFmhaHeadDimPadding padding(hipdnn, require_determinism);
    ABSL_ASSIGN_OR_RETURN(const bool changed,
                          RunHloPass(&padding, module_.get()));
    // What is left has layouts everywhere, as the passes after layout
    // assignment need it.
    ABSL_RETURN_IF_ERROR(
        HloVerifier(/*layout_sensitive=*/true, /*allow_mixed_precision=*/false)
            .Run(module_.get())
            .status());
    return changed;
  }

  // The fused attention calls of the module.
  std::vector<const HloCustomCallInstruction*> Calls() const {
    std::vector<const HloCustomCallInstruction*> calls;
    for (const HloInstruction* instruction :
         module_->entry_computation()->MakeInstructionPostOrder()) {
      if (IsCustomCallTofMHA(*instruction)) {
        calls.push_back(Cast<HloCustomCallInstruction>(instruction));
      }
    }
    return calls;
  }

  const HloInstruction* Find(absl::string_view name) const {
    for (const HloInstruction* instruction :
         module_->entry_computation()->instructions()) {
      if (instruction->name() == name) {
        return instruction;
      }
    }
    return nullptr;
  }

  // Checks that `operand` is `original` with its head dim padded with zeros
  // to `head_dim`, in the layout of `original`.
  void ExpectPadded(const HloInstruction* operand, absl::string_view original,
                    int64_t head_dim) {
    SCOPED_TRACE(operand->ToString());
    ASSERT_EQ(operand->opcode(), HloOpcode::kPad);
    const HloInstruction* padded = operand->operand(0);
    EXPECT_EQ(padded->name(), original);
    Shape expected = padded->shape();
    const int64_t original_head_dim = expected.dimensions(3);
    expected.set_dimensions(3, head_dim);
    EXPECT_EQ(operand->shape(), expected);
    EXPECT_TRUE(operand->operand(1)->IsConstant());
    EXPECT_TRUE(operand->operand(1)->literal().IsAll(0));
    const PaddingConfig& padding = operand->padding_config();
    for (int dimension = 0; dimension < 4; ++dimension) {
      const PaddingConfig::PaddingConfigDimension& config =
          padding.dimensions(dimension);
      EXPECT_EQ(config.edge_padding_low(), 0);
      EXPECT_EQ(config.interior_padding(), 0);
      EXPECT_EQ(config.edge_padding_high(),
                dimension == 3 ? head_dim - original_head_dim : 0);
    }
  }

  // Checks that `result` is the first `shape` entries of result `index` of
  // `call` along the head dim.
  void ExpectSliced(const HloInstruction* result,
                    const HloCustomCallInstruction* call, int index,
                    const Shape& shape) {
    SCOPED_TRACE(result->ToString());
    ASSERT_EQ(result->opcode(), HloOpcode::kSlice);
    EXPECT_EQ(result->shape(), shape);
    EXPECT_THAT(result->slice_starts(), ElementsAre(0, 0, 0, 0));
    EXPECT_THAT(result->slice_strides(), ElementsAre(1, 1, 1, 1));
    EXPECT_EQ(result->slice_limits(),
              std::vector<int64_t>(shape.dimensions().begin(),
                                   shape.dimensions().end()));
    const HloInstruction* element = result->operand(0);
    ASSERT_EQ(element->opcode(), HloOpcode::kGetTupleElement);
    EXPECT_EQ(element->tuple_index(), index);
    EXPECT_EQ(element->operand(0), call);
  }

  std::unique_ptr<HloModule> module_;
};

TEST(HipDnnFmhaPaddedHeadDimsTest, NextMultipleOfEightThenPowersOfTwo) {
  EXPECT_THAT(HipDnnFmhaPaddedHeadDims(20),
              ElementsAre(24, 32, 64, 128, 256, 512, 1024));
  EXPECT_THAT(HipDnnFmhaPaddedHeadDims(12),
              ElementsAre(16, 32, 64, 128, 256, 512, 1024));
  EXPECT_THAT(HipDnnFmhaPaddedHeadDims(32),
              ElementsAre(64, 128, 256, 512, 1024));
  EXPECT_THAT(HipDnnFmhaPaddedHeadDims(100),
              ElementsAre(104, 128, 256, 512, 1024));
  EXPECT_THAT(HipDnnFmhaPaddedHeadDims(1020), ElementsAre(1024));
  EXPECT_THAT(HipDnnFmhaPaddedHeadDims(1024), IsEmpty());
  EXPECT_THAT(HipDnnFmhaPaddedHeadDims(0), IsEmpty());
}

TEST_F(HipDnnFmhaHeadDimPaddingTest, PadsToAHeadDimWithADeterministicEngine) {
  // Any head dim has an engine, but only 64 has a deterministic one.
  const std::unique_ptr<FakeHipDnn> hipdnn =
      HipDnnThatTakes([](int64_t head_dim, bool require_determinism) {
        return !require_determinism || head_dim == 64;
      });
  const Shape output_shape =
      ShapeUtil::MakeShapeWithDenseLayout(BF16, {2, 4, 16, 32}, {3, 1, 2, 0});
  EXPECT_THAT(Run(ForwardHlo(32), hipdnn.get(), /*require_determinism=*/true),
              IsOkAndHolds(true));
  // The call as it is, then with the head dims it can be padded to.
  EXPECT_THAT(ProbedHeadDims(*hipdnn), ElementsAre(32, 64));
  for (const se::gpu::HipDnnPlanRequest& request : hipdnn->probe_requests) {
    EXPECT_TRUE(request.require_determinism);
    EXPECT_FALSE(request.measure);
  }

  const std::vector<const HloCustomCallInstruction*> calls = Calls();
  ASSERT_EQ(calls.size(), 1);
  const HloCustomCallInstruction* call = calls[0];
  EXPECT_EQ(call->custom_call_target(), "__cudnn$fmhaSoftmax");
  ASSERT_EQ(call->operand_count(), 3);
  ExpectPadded(call->operand(0), "q", 64);
  ExpectPadded(call->operand(1), "k", 64);
  ExpectPadded(call->operand(2), "v", 64);
  // The layouts the call asks its operands for are those of the pads.
  ASSERT_TRUE(call->layout_constrained());
  for (int i = 0; i < 3; ++i) {
    EXPECT_EQ(call->operand_shapes_with_layout()[i], call->operand(i)->shape());
  }
  // The padded output is sliced; the statistics have no head dim.
  EXPECT_EQ(
      call->shape(),
      ShapeUtil::MakeTupleShape(
          {ShapeUtil::MakeShapeWithDenseLayout(BF16, {2, 4, 16, 64},
                                               {3, 1, 2, 0}),
           ShapeUtil::MakeShapeWithDenseLayout(F32, {2, 4, 16}, {2, 1, 0}),
           ShapeUtil::MakeShapeWithDenseLayout(U8, {0}, {0})}));
  const HloInstruction* result = Find("result");
  ASSERT_NE(result, nullptr);
  ExpectSliced(result->operand(0), call, 0, output_shape);
  const HloInstruction* root = module_->entry_computation()->root_instruction();
  const HloInstruction* stats = root->operand(1);
  ASSERT_EQ(stats->opcode(), HloOpcode::kGetTupleElement);
  EXPECT_EQ(stats->tuple_index(), 1);
  EXPECT_EQ(stats->operand(0), call);

  // The padded call is what hipDNN said it has an engine for.
  EXPECT_THAT(HipDnnFmhaSpec(*call),
              IsOkAndHolds(EqualsProto(hipdnn->probed.back())));
}

TEST_F(HipDnnFmhaHeadDimPaddingTest, LeavesACallWithAnEngineAlone) {
  const std::unique_ptr<FakeHipDnn> hipdnn =
      HipDnnThatTakes([](int64_t head_dim, bool require_determinism) {
        return !require_determinism || head_dim == 64;
      });
  // Without determinism every head dim has an engine...
  EXPECT_THAT(Run(ForwardHlo(32), hipdnn.get()), IsOkAndHolds(false));
  EXPECT_THAT(ProbedHeadDims(*hipdnn), ElementsAre(32));
  EXPECT_FALSE(hipdnn->probe_requests[0].require_determinism);
  // ... and with it, 64 has one.
  EXPECT_THAT(Run(ForwardHlo(64), hipdnn.get(), /*require_determinism=*/true),
              IsOkAndHolds(false));
  EXPECT_THAT(ProbedHeadDims(*hipdnn), ElementsAre(32, 64));
}

TEST_F(HipDnnFmhaHeadDimPaddingTest,
       LeavesACallWithoutAnEngineAtAnyHeadDimAlone) {
  const std::unique_ptr<FakeHipDnn> hipdnn =
      HipDnnThatTakes([](int64_t, bool) { return false; });
  EXPECT_THAT(Run(ForwardHlo(520), hipdnn.get()), IsOkAndHolds(false));
  // The compiler reports the call as it was written.
  EXPECT_THAT(ProbedHeadDims(*hipdnn), ElementsAre(520, 1024));
  ASSERT_EQ(Calls().size(), 1);
  EXPECT_EQ(Calls()[0]->operand(0)->name(), "q");
}

TEST_F(HipDnnFmhaHeadDimPaddingTest, OnlyAMissingEngineIsAReasonToPad) {
  // hipDNN cannot be used at all: that does not depend on the head dim.
  FakeHipDnn broken(
      [](const se::gpu::HipDnnGraphSpec&, const se::gpu::HipDnnPlanRequest&)
          -> absl::StatusOr<se::gpu::HipDnnPlanInfo> {
        return absl::InternalError("hipDNN threw");
      });
  EXPECT_THAT(Run(ForwardHlo(20), &broken), IsOkAndHolds(false));
  EXPECT_EQ(broken.probed.size(), 1);
  FakeHipDnn unavailable;
  unavailable.unavailable = absl::FailedPreconditionError("no hipDNN");
  EXPECT_THAT(Run(ForwardHlo(20), &unavailable), IsOkAndHolds(false));
  EXPECT_EQ(Calls()[0]->operand(0)->name(), "q");
}

TEST_F(HipDnnFmhaHeadDimPaddingTest, PadsABackwardCallToAMultipleOfEight) {
  const std::unique_ptr<FakeHipDnn> hipdnn =
      HipDnnThatTakes([](int64_t head_dim, bool) { return head_dim % 8 == 0; });
  EXPECT_THAT(Run(BackwardHlo(20), hipdnn.get()), IsOkAndHolds(true));
  EXPECT_THAT(ProbedHeadDims(*hipdnn), ElementsAre(20, 24));

  const std::vector<const HloCustomCallInstruction*> calls = Calls();
  ASSERT_EQ(calls.size(), 1);
  const HloCustomCallInstruction* call = calls[0];
  EXPECT_EQ(call->custom_call_target(), "__cudnn$fmhaScaleBiasSoftmaxBackward");
  ASSERT_EQ(call->operand_count(), 7);
  ExpectPadded(call->operand(0), "q", 24);
  ExpectPadded(call->operand(1), "k", 24);
  ExpectPadded(call->operand(2), "v", 24);
  ExpectPadded(call->operand(4), "d_o", 24);
  ExpectPadded(call->operand(6), "o", 24);
  // The statistics and the bias have no head dim.
  EXPECT_EQ(call->operand(3)->name(), "stats");
  EXPECT_EQ(call->operand(5)->name(), "bias");

  // The gradients of the query, the key and the value are sliced; the
  // gradient of the bias is not.
  const HloInstruction* root = module_->entry_computation()->root_instruction();
  ASSERT_EQ(root->operand_count(), 4);
  ExpectSliced(
      root->operand(0), call, 0,
      ShapeUtil::MakeShapeWithDenseLayout(BF16, {2, 4, 16, 20}, {3, 1, 2, 0}));
  ExpectSliced(
      root->operand(1), call, 1,
      ShapeUtil::MakeShapeWithDenseLayout(BF16, {2, 4, 24, 20}, {3, 1, 2, 0}));
  ExpectSliced(
      root->operand(2), call, 2,
      ShapeUtil::MakeShapeWithDenseLayout(BF16, {2, 4, 24, 20}, {3, 1, 2, 0}));
  const HloInstruction* d_bias = root->operand(3);
  ASSERT_EQ(d_bias->opcode(), HloOpcode::kGetTupleElement);
  EXPECT_EQ(d_bias->tuple_index(), 3);
  EXPECT_EQ(d_bias->operand(0), call);
  EXPECT_EQ(
      ShapeUtil::GetSubshape(call->shape(), {0}),
      ShapeUtil::MakeShapeWithDenseLayout(BF16, {2, 4, 16, 24}, {3, 1, 2, 0}));
  EXPECT_EQ(
      ShapeUtil::GetSubshape(call->shape(), {3}),
      ShapeUtil::MakeShapeWithDenseLayout(BF16, {1, 4, 16, 24}, {3, 2, 1, 0}));
}

TEST_F(HipDnnFmhaHeadDimPaddingTest, TheLayersOfAModelAreAskedAboutOnce) {
  const std::unique_ptr<FakeHipDnn> hipdnn =
      HipDnnThatTakes([](int64_t head_dim, bool) { return head_dim == 128; });
  const std::string hlo = absl::StrReplaceAll(
      R"(
    HloModule m

    ENTRY e {
      q = bf16[2,16,4,96]{3,2,1,0} parameter(0)
      k = bf16[2,24,4,96]{3,2,1,0} parameter(1)
      v = bf16[2,24,4,96]{3,2,1,0} parameter(2)
      fmha = (bf16[2,4,16,96]{3,1,2,0}, u8[0]{0}) custom-call(q, k, v),
        custom_call_target="__cudnn$fmhaSoftmax", backend_config=$CONFIG
      o = bf16[2,4,16,96]{3,1,2,0} get-tuple-element(fmha), index=0
      q.1 = bf16[2,16,4,96]{3,2,1,0} transpose(o), dimensions={0,2,1,3}
      fmha.1 = (bf16[2,4,16,96]{3,1,2,0}, u8[0]{0}) custom-call(q.1, k, v),
        custom_call_target="__cudnn$fmhaSoftmax", backend_config=$CONFIG
      ROOT o.1 = bf16[2,4,16,96]{3,1,2,0} get-tuple-element(fmha.1), index=0
    })",
      {{"$CONFIG", kBtnhConfig}});
  EXPECT_THAT(Run(hlo, hipdnn.get()), IsOkAndHolds(true));
  EXPECT_THAT(ProbedHeadDims(*hipdnn), ElementsAre(96, 128));
  const std::vector<const HloCustomCallInstruction*> calls = Calls();
  ASSERT_EQ(calls.size(), 2);
  for (const HloCustomCallInstruction* call : calls) {
    EXPECT_EQ(ShapeUtil::GetSubshape(call->shape(), {0}),
              ShapeUtil::MakeShapeWithDenseLayout(BF16, {2, 4, 16, 128},
                                                  {3, 1, 2, 0}));
  }
  // The second call reads the sliced output of the first one.
  ExpectPadded(calls[1]->operand(0), "q.1", 128);
  ExpectSliced(
      Find("q.1")->operand(0), calls[0], 0,
      ShapeUtil::MakeShapeWithDenseLayout(BF16, {2, 4, 16, 96}, {3, 1, 2, 0}));
  EXPECT_EQ(module_->entry_computation()->root_instruction()->opcode(),
            HloOpcode::kSlice);
}

TEST_F(HipDnnFmhaHeadDimPaddingTest, CallsWhoseResultsAreNotReadOneByOne) {
  // The call is the result of the module: there is no get-tuple-element to
  // put a slice behind. The compiler reports that hipDNN has no engine.
  const std::unique_ptr<FakeHipDnn> hipdnn =
      HipDnnThatTakes([](int64_t head_dim, bool) { return head_dim == 64; });
  const std::string hlo = absl::StrReplaceAll(
      R"(
    HloModule m

    ENTRY e {
      q = bf16[2,16,4,32]{3,2,1,0} parameter(0)
      k = bf16[2,24,4,32]{3,2,1,0} parameter(1)
      v = bf16[2,24,4,32]{3,2,1,0} parameter(2)
      ROOT fmha = (bf16[2,4,16,32]{3,1,2,0}, u8[0]{0}) custom-call(q, k, v),
        custom_call_target="__cudnn$fmhaSoftmax", backend_config=$CONFIG
    })",
      {{"$CONFIG", kBtnhConfig}});
  EXPECT_THAT(Run(hlo, hipdnn.get()), IsOkAndHolds(false));
  EXPECT_THAT(hipdnn->probed, IsEmpty());
}

TEST_F(HipDnnFmhaHeadDimPaddingTest, ModulesWithoutAttentionAreNotAskedAbout) {
  FakeHipDnn hipdnn;
  EXPECT_THAT(Run(R"(
    HloModule m

    ENTRY e {
      x = f32[4,4]{1,0} parameter(0)
      ROOT y = f32[4,4]{1,0} add(x, x)
    })",
                  &hipdnn),
              IsOkAndHolds(false));
  EXPECT_THAT(hipdnn.probed, IsEmpty());
}

}  // namespace
}  // namespace gpu
}  // namespace xla
