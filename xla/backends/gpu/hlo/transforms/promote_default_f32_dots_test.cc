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

#include "xla/backends/gpu/hlo/transforms/promote_default_f32_dots.h"

#include <optional>

#include <gtest/gtest.h>
#include "absl/strings/string_view.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"

namespace xla::gpu {
namespace {

using PromoteDefaultF32DotsTest = HloHardwareIndependentTestBase;

TEST_F(PromoteDefaultF32DotsTest, PromotesDefaultF32Dot) {
  constexpr absl::string_view kHlo = R"(
ENTRY e {
  p0 = f32[16,32] parameter(0)
  p1 = f32[32,8] parameter(1)
  ROOT dot = f32[16,8] dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})";
  RunAndFilecheckHloRewrite(kHlo, PromoteDefaultF32Dots(), R"(
; CHECK: dot({{.*}}), {{.*}}operand_precision={high,high}
)");
}

TEST_F(PromoteDefaultF32DotsTest, KeepsExplicitPrecisionAndAlgorithm) {
  constexpr absl::string_view kHlo = R"(
ENTRY e {
  p0 = f32[16,32] parameter(0)
  p1 = f32[32,8] parameter(1)
  d0 = f32[16,8] dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    operand_precision={highest,highest}
  d1 = f32[16,8] dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    algorithm=dot_tf32_tf32_f32
  ROOT add = f32[16,8] add(d0, d1)
})";
  RunAndFilecheckHloRewrite(kHlo, PromoteDefaultF32Dots(), std::nullopt);
}

TEST_F(PromoteDefaultF32DotsTest, KeepsNonF32Dot) {
  constexpr absl::string_view kHlo = R"(
ENTRY e {
  p0 = bf16[16,32] parameter(0)
  p1 = bf16[32,8] parameter(1)
  ROOT dot = f32[16,8] dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})";
  RunAndFilecheckHloRewrite(kHlo, PromoteDefaultF32Dots(), std::nullopt);
}

}  // namespace
}  // namespace xla::gpu
