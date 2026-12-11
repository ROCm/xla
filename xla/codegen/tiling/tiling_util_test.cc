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

#include "xla/codegen/tiling/tiling_util.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <memory>

#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/shape.h"

namespace xla {
namespace {

using TilingUtilTest = HloHardwareIndependentTestBase;

TEST_F(TilingUtilTest, IsSameShapeMultiOutputFusion_SameShapes) {
  const char* hlo_string = R"(
    HloModule m

    f {
      p0 = f32[10,20] parameter(0)
      p1 = f32[10,20] parameter(1)
      ROOT tuple = (f32[10,20], f32[10,20]) tuple(p0, p1)
    }

    ENTRY entry {
      p0 = f32[10,20] parameter(0)
      p1 = f32[10,20] parameter(1)
      ROOT fusion = (f32[10,20], f32[10,20]) fusion(p0, p1), kind=kLoop, calls=f
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  std::unique_ptr<HloFusionAdaptor> adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());
  EXPECT_TRUE(
      IsSameShapeMultiOutputFusion(adaptor->GetRoots(), Shape::Equal()));
}

TEST_F(TilingUtilTest, IsSameShapeMultiOutputFusion_DifferentShapes) {
  const char* hlo_string = R"(
    HloModule m

    f {
      p0 = f32[10,20] parameter(0)
      p1 = f32[10,21] parameter(1)
      ROOT tuple = (f32[10,20], f32[10,21]) tuple(p0, p1)
    }

    ENTRY entry {
      p0 = f32[10,20] parameter(0)
      p1 = f32[10,21] parameter(1)
      ROOT fusion = (f32[10,20], f32[10,21]) fusion(p0, p1), kind=kLoop, calls=f
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  std::unique_ptr<HloFusionAdaptor> adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());
  EXPECT_FALSE(
      IsSameShapeMultiOutputFusion(adaptor->GetRoots(), Shape::Equal()));
}

TEST_F(TilingUtilTest, IsSameShapeMultiOutputFusion_CustomComparator) {
  const char* hlo_string = R"(
    HloModule m

    f {
      p0 = f32[10,20] parameter(0)
      p1 = s32[10,20] parameter(1)
      ROOT tuple = (f32[10,20], s32[10,20]) tuple(p0, p1)
    }

    ENTRY entry {
      p0 = f32[10,20] parameter(0)
      p1 = s32[10,20] parameter(1)
      ROOT fusion = (f32[10,20], s32[10,20]) fusion(p0, p1), kind=kLoop, calls=f
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  std::unique_ptr<HloFusionAdaptor> adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());
  EXPECT_TRUE(IsSameShapeMultiOutputFusion(adaptor->GetRoots(),
                                           Shape::Equal().IgnoreElementType()));
}

TEST_F(TilingUtilTest, IsSameShapeMultiOutputFusion_SingleOutput) {
  const char* hlo_string = R"(
    HloModule m

    f {
      ROOT p0 = f32[10,20] parameter(0)
    }

    ENTRY entry {
      p0 = f32[10,20] parameter(0)
      ROOT fusion = f32[10,20] fusion(p0), kind=kLoop, calls=f
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  std::unique_ptr<HloFusionAdaptor> adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());
  EXPECT_FALSE(
      IsSameShapeMultiOutputFusion(adaptor->GetRoots(), Shape::Equal()));
}

TEST_F(TilingUtilTest, AreTopKOutputs_ValuesAndIndices) {
  const char* hlo_string = R"(
    HloModule m

    f {
      p0 = f32[16,1000] parameter(0)
      topk = (f32[16,8], s32[16,8]) topk(p0), k=8, largest=true
      values = f32[16,8] get-tuple-element(topk), index=0
      indices = s32[16,8] get-tuple-element(topk), index=1
      ROOT tuple = (f32[16,8], s32[16,8]) tuple(values, indices)
    }

    ENTRY entry {
      p0 = f32[16,1000] parameter(0)
      ROOT fusion = (f32[16,8], s32[16,8]) fusion(p0), kind=kCustom, calls=f
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  std::unique_ptr<HloFusionAdaptor> adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());
  EXPECT_TRUE(AreTopKOutputs(adaptor->GetRoots()));
}

TEST_F(TilingUtilTest, AreTopKOutputs_OutputsOfDifferentTopKs) {
  const char* hlo_string = R"(
    HloModule m

    f {
      p0 = f32[16,1000] parameter(0)
      p1 = f32[16,1000] parameter(1)
      topk0 = (f32[16,8], s32[16,8]) topk(p0), k=8, largest=true
      topk1 = (f32[16,8], s32[16,8]) topk(p1), k=8, largest=true
      values = f32[16,8] get-tuple-element(topk0), index=0
      indices = s32[16,8] get-tuple-element(topk1), index=1
      ROOT tuple = (f32[16,8], s32[16,8]) tuple(values, indices)
    }

    ENTRY entry {
      p0 = f32[16,1000] parameter(0)
      p1 = f32[16,1000] parameter(1)
      ROOT fusion = (f32[16,8], s32[16,8]) fusion(p0, p1), kind=kCustom,
        calls=f
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  std::unique_ptr<HloFusionAdaptor> adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());
  EXPECT_FALSE(AreTopKOutputs(adaptor->GetRoots()));
}

}  // namespace
}  // namespace xla
