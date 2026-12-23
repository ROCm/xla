/* Copyright 2021 The OpenXLA Authors.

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

#include <string>

#include <gtest/gtest.h>
#include "xla/error_spec.h"
#include "xla/tests/hlo_pjrt_interpreter_reference_mixin.h"
#include "xla/tests/hlo_pjrt_test_base.h"

namespace xla::gpu {
namespace {

class KernelLaunchTest : public HloInterpreterReferenceMixin<HloTestBase> {};

TEST_F(KernelLaunchTest, Basic) {
  const char* hlo_text = R"(
    HloModule Test1

    add_F32 {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }

    ENTRY Test1 {
      a = f32[2, 2]{1,0} parameter(0)
      b = f32[2, 2]{1,0} parameter(1)
      ROOT r1 = f32[2, 2]{1,0} map(a, b), dimensions={0, 1}, to_apply=add_F32
    }
  )";

  EXPECT_TRUE(RunAndCompare(hlo_text, ErrorSpec{1e-5, 1e-5}));
}

TEST_F(KernelLaunchTest, KernelWithConstants) {
  const char* hlo_text = R"(
    HloModule Test2

    add_F32 {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }

    ENTRY Test2 {
      a = f32[2, 2]{1,0} constant({{1, 2}, {3, 4}})
      b = f32[2, 2]{1,0} constant({{5, 6}, {7, 8}})
      ROOT r1 = f32[2, 2]{1,0} map(a, b), dimensions={0, 1}, to_apply=add_F32
    }
  )";

  EXPECT_TRUE(RunAndCompare(hlo_text, ErrorSpec{1e-5, 1e-5}));
}

// The fused computation below squares x in the rows below n and, because the
// result shares the buffer of x, leaves x in the rows at or past n if and only
// if the kernel does not write them. The reference writes the same values
// with a `select` over all rows.
TEST_F(KernelLaunchTest, ValidPrefixExtentBoundsLoopFusion) {
  // Rows are 6 elements wide so that the groups of 4 elements that one loop
  // iteration handles do not end where rows end.
  for (int live_rows : {-3, 0, 1, 3, 7, 8, 11}) {
    std::string bounded = R"(
      HloModule ValidPrefixExtent,
        input_output_alias={ {}: (0, {}, must-alias) }

      fused_computation {
        x = f32[8,6] parameter(0)
        n = s32[] parameter(1)
        squared = f32[8,6] multiply(x, x)
        ROOT result = f32[8,6] custom-call(squared, n),
          custom_call_target="xla.valid_prefix"
      }

      ENTRY main {
        x = f32[8,6] parameter(0)
        n = s32[] constant(LIVE_ROWS)
        ROOT fusion = f32[8,6] fusion(x, n), kind=kLoop,
          calls=fused_computation
      })";
    std::string reference = R"(
      HloModule Reference,
        input_output_alias={ {}: (0, {}, must-alias) }

      fused_computation {
        x = f32[8,6] parameter(0)
        n = s32[] parameter(1)
        rows = s32[8,6] iota(), iota_dimension=0
        broadcast_n = s32[8,6] broadcast(n), dimensions={}
        is_live = pred[8,6] compare(rows, broadcast_n), direction=LT
        squared = f32[8,6] multiply(x, x)
        ROOT result = f32[8,6] select(is_live, squared, x)
      }

      ENTRY main {
        x = f32[8,6] parameter(0)
        n = s32[] constant(LIVE_ROWS)
        ROOT fusion = f32[8,6] fusion(x, n), kind=kLoop,
          calls=fused_computation
      })";
    for (std::string* hlo_text : {&bounded, &reference}) {
      hlo_text->replace(hlo_text->find("LIVE_ROWS"),
                        std::string("LIVE_ROWS").size(),
                        std::to_string(live_rows));
    }

    EXPECT_TRUE(RunAndCompareTwoModules(bounded, reference, ErrorSpec{0, 0},
                                        /*run_hlo_passes=*/false))
        << "live rows: " << live_rows;
  }
}

// Same as above for a fusion with two results: one guard on the row keeps
// the kernel from writing either of them at or past n.
TEST_F(KernelLaunchTest, ValidPrefixExtentBoundsMultiOutputLoopFusion) {
  for (int live_rows : {0, 3, 8}) {
    std::string bounded = R"(
      HloModule ValidPrefixExtentMultiOutput,
        input_output_alias={ {0}: (0, {}, must-alias),
                             {1}: (1, {}, must-alias) }

      fused_computation {
        x = f32[8,4] parameter(0)
        y = f32[8,4] parameter(1)
        n = s32[] parameter(2)
        squared = f32[8,4] multiply(x, x)
        sum = f32[8,4] add(y, squared)
        bounded_squared = f32[8,4] custom-call(squared, n),
          custom_call_target="xla.valid_prefix"
        bounded_sum = f32[8,4] custom-call(sum, n),
          custom_call_target="xla.valid_prefix"
        ROOT result = (f32[8,4], f32[8,4]) tuple(bounded_squared, bounded_sum)
      }

      ENTRY main {
        x = f32[8,4] parameter(0)
        y = f32[8,4] parameter(1)
        n = s32[] constant(LIVE_ROWS)
        ROOT fusion = (f32[8,4], f32[8,4]) fusion(x, y, n), kind=kLoop,
          calls=fused_computation
      })";
    std::string reference = R"(
      HloModule Reference,
        input_output_alias={ {0}: (0, {}, must-alias),
                             {1}: (1, {}, must-alias) }

      fused_computation {
        x = f32[8,4] parameter(0)
        y = f32[8,4] parameter(1)
        n = s32[] parameter(2)
        rows = s32[8,4] iota(), iota_dimension=0
        broadcast_n = s32[8,4] broadcast(n), dimensions={}
        is_live = pred[8,4] compare(rows, broadcast_n), direction=LT
        squared = f32[8,4] multiply(x, x)
        sum = f32[8,4] add(y, squared)
        masked_squared = f32[8,4] select(is_live, squared, x)
        masked_sum = f32[8,4] select(is_live, sum, y)
        ROOT result = (f32[8,4], f32[8,4]) tuple(masked_squared, masked_sum)
      }

      ENTRY main {
        x = f32[8,4] parameter(0)
        y = f32[8,4] parameter(1)
        n = s32[] constant(LIVE_ROWS)
        ROOT fusion = (f32[8,4], f32[8,4]) fusion(x, y, n), kind=kLoop,
          calls=fused_computation
      })";
    for (std::string* hlo_text : {&bounded, &reference}) {
      hlo_text->replace(hlo_text->find("LIVE_ROWS"),
                        std::string("LIVE_ROWS").size(),
                        std::to_string(live_rows));
    }

    EXPECT_TRUE(RunAndCompareTwoModules(bounded, reference, ErrorSpec{0, 0},
                                        /*run_hlo_passes=*/false))
        << "live rows: " << live_rows;
  }
}

// A bounded kernel and an unbounded kernel with the same body are different
// kernels: the second must not be served from the cache entry of the first.
TEST_F(KernelLaunchTest, ValidPrefixExtentDoesNotReuseUnboundedKernel) {
  const char* kBounded = R"(
    HloModule ValidPrefixExtentKernelReuse

    bounded_computation {
      x = f32[8,4] parameter(0)
      n = s32[] parameter(1)
      squared = f32[8,4] multiply(x, x)
      ROOT result = f32[8,4] custom-call(squared, n),
        custom_call_target="xla.valid_prefix"
    }

    unbounded_computation {
      x = f32[8,4] parameter(0)
      ROOT squared = f32[8,4] multiply(x, x)
    }

    ENTRY main {
      x = f32[8,4] parameter(0)
      n = s32[] constant(3)
      bounded = f32[8,4] fusion(x, n), kind=kLoop,
        calls=bounded_computation
      unbounded = f32[8,4] fusion(x), kind=kLoop,
        calls=unbounded_computation
      bounded_prefix = f32[3,4] slice(bounded), slice={[0:3], [0:4]}
      ROOT result = (f32[3,4], f32[8,4]) tuple(bounded_prefix, unbounded)
    }
  )";
  const char* kReference = R"(
    HloModule Reference

    first_computation {
      x = f32[8,4] parameter(0)
      ROOT squared = f32[8,4] multiply(x, x)
    }

    second_computation {
      x = f32[8,4] parameter(0)
      ROOT squared = f32[8,4] multiply(x, x)
    }

    ENTRY main {
      x = f32[8,4] parameter(0)
      first = f32[8,4] fusion(x), kind=kLoop, calls=first_computation
      second = f32[8,4] fusion(x), kind=kLoop, calls=second_computation
      first_prefix = f32[3,4] slice(first), slice={[0:3], [0:4]}
      ROOT result = (f32[3,4], f32[8,4]) tuple(first_prefix, second)
    }
  )";

  EXPECT_TRUE(RunAndCompareTwoModules(kBounded, kReference, ErrorSpec{0, 0},
                                      /*run_hlo_passes=*/false));
}

}  // namespace
}  // namespace xla::gpu
