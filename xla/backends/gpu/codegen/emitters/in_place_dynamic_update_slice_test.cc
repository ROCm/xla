/* Copyright 2026 The OpenXLA Authors. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * ============================================================================
 */

#include "xla/backends/gpu/codegen/emitters/in_place_dynamic_update_slice.h"

#include <optional>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/hlo/analysis/indexing_map.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/service/gpu/gpu_device_info_for_tests.h"
#include "xla/stream_executor/device_description.h"

namespace xla::gpu {
namespace {

class InPlaceDynamicUpdateSliceFusionTest
    : public HloHardwareIndependentTestBase {
 protected:
  InPlaceDynamicUpdateSliceFusionTest() {
    RegisterSymbolicExprStorage(&mlir_context_);
  }

  mlir::MLIRContext mlir_context_;
  se::DeviceDescription device_info_ = TestGpuDeviceInfo::RTXA6000DeviceInfo();
};

TEST_F(InPlaceDynamicUpdateSliceFusionTest,
       ThreadIdToInputIndexingDefinesOnlyTheUpdate) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
    fused_computation {
      in = f32[20,30] parameter(0)
      updates = f32[5,6] parameter(1)
      i0 = s32[] parameter(2)
      i1 = s32[] parameter(3)
      ROOT updated = f32[20,30] dynamic-update-slice(in, updates, i0, i1)
    }
    ENTRY entry {
      in = f32[20,30] parameter(0)
      updates = f32[5,6] parameter(1)
      i0 = s32[] parameter(2)
      i1 = s32[] parameter(3)
      ROOT fusion = f32[20,30] fusion(in, updates, i0, i1), kind=kLoop,
        calls=fused_computation
    })"));
  HloFusionAnalysis analysis = HloFusionAnalysis::Create(
      *module->entry_computation()->root_instruction(), device_info_);
  InPlaceDynamicUpdateSliceFusion fusion(analysis);

  std::optional<std::vector<IndexingMap>> indexing =
      fusion.ComputeThreadIdToInputIndexing(/*root_index=*/0, &mlir_context_);

  ASSERT_TRUE(indexing.has_value());
  ASSERT_EQ(indexing->size(), 4);
  EXPECT_TRUE((*indexing)[0].IsUndefined());
  EXPECT_FALSE((*indexing)[1].IsUndefined());
  EXPECT_TRUE((*indexing)[2].IsUndefined());
  EXPECT_TRUE((*indexing)[3].IsUndefined());
}

TEST_F(InPlaceDynamicUpdateSliceFusionTest,
       ThreadIdToInputIndexingOfBitcastRootHasOneMapPerHeroOperand) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
    fused_computation {
      in = f32[20,30] parameter(0)
      updates = f32[5,6] parameter(1)
      i0 = s32[] parameter(2)
      i1 = s32[] parameter(3)
      updated = f32[20,30] dynamic-update-slice(in, updates, i0, i1)
      ROOT bitcast = f32[600] bitcast(updated)
    }
    ENTRY entry {
      in = f32[20,30] parameter(0)
      updates = f32[5,6] parameter(1)
      i0 = s32[] parameter(2)
      i1 = s32[] parameter(3)
      ROOT fusion = f32[600] fusion(in, updates, i0, i1), kind=kLoop,
        calls=fused_computation
    })"));
  HloFusionAnalysis analysis = HloFusionAnalysis::Create(
      *module->entry_computation()->root_instruction(), device_info_);
  // The hero of the root is the bitcast, which has a single operand.
  ASSERT_EQ(analysis.fusion_hero(0).opcode(), HloOpcode::kBitcast);
  InPlaceDynamicUpdateSliceFusion fusion(analysis);

  // Writing the update's map at index 1 would write past the end of the
  // result. This test detects that only as a memory error (a crash, ASan or a
  // hardened standard library): the assertions below hold either way.
  std::optional<std::vector<IndexingMap>> indexing =
      fusion.ComputeThreadIdToInputIndexing(/*root_index=*/0, &mlir_context_);

  ASSERT_TRUE(indexing.has_value());
  ASSERT_EQ(indexing->size(), 1);
  EXPECT_TRUE(indexing->front().IsUndefined());
}

TEST_F(InPlaceDynamicUpdateSliceFusionTest,
       ThreadIdToInputIndexingOfMultiOutputFusionWithBitcastRoot) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
    fused_computation {
      in0 = f32[20,30] parameter(0)
      in1 = f32[20,30] parameter(1)
      updates = f32[5,6] parameter(2)
      i0 = s32[] parameter(3)
      i1 = s32[] parameter(4)
      updated0 = f32[20,30] dynamic-update-slice(in0, updates, i0, i1)
      updated1 = f32[20,30] dynamic-update-slice(in1, updates, i0, i1)
      bitcast = f32[600] bitcast(updated1)
      ROOT tuple = (f32[20,30], f32[600]) tuple(updated0, bitcast)
    }
    ENTRY entry {
      in0 = f32[20,30] parameter(0)
      in1 = f32[20,30] parameter(1)
      updates = f32[5,6] parameter(2)
      i0 = s32[] parameter(3)
      i1 = s32[] parameter(4)
      ROOT fusion = (f32[20,30], f32[600]) fusion(in0, in1, updates, i0, i1),
        kind=kLoop, calls=fused_computation
    })"));
  HloFusionAnalysis analysis = HloFusionAnalysis::Create(
      *module->entry_computation()->root_instruction(), device_info_);
  ASSERT_EQ(analysis.fusion_hero(0).opcode(), HloOpcode::kDynamicUpdateSlice);
  ASSERT_EQ(analysis.fusion_hero(1).opcode(), HloOpcode::kBitcast);
  InPlaceDynamicUpdateSliceFusion fusion(analysis);

  std::optional<std::vector<IndexingMap>> dus_indexing =
      fusion.ComputeThreadIdToInputIndexing(/*root_index=*/0, &mlir_context_);
  // Writing the update's map at index 1 would write past the end of this
  // result; only a memory error detects that.
  std::optional<std::vector<IndexingMap>> bitcast_indexing =
      fusion.ComputeThreadIdToInputIndexing(/*root_index=*/1, &mlir_context_);

  ASSERT_TRUE(dus_indexing.has_value());
  ASSERT_EQ(dus_indexing->size(), 4);
  EXPECT_TRUE((*dus_indexing)[0].IsUndefined());
  EXPECT_FALSE((*dus_indexing)[1].IsUndefined());
  EXPECT_TRUE((*dus_indexing)[2].IsUndefined());
  EXPECT_TRUE((*dus_indexing)[3].IsUndefined());
  ASSERT_TRUE(bitcast_indexing.has_value());
  ASSERT_EQ(bitcast_indexing->size(), 1);
  EXPECT_TRUE(bitcast_indexing->front().IsUndefined());
}

}  // namespace
}  // namespace xla::gpu
