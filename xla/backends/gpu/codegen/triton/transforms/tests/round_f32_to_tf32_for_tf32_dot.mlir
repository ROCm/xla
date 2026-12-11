// Copyright 2026 The OpenXLA Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ==============================================================================
// RUN: xla-opt %s --round-f32-to-tf32-for-tf32-dot-rewrite \
// RUN:   | FileCheck %s --check-prefix=PTX
// RUN: xla-opt %s --round-f32-to-tf32-for-tf32-dot-rewrite="use_inline_ptx=false" \
// RUN:   | FileCheck %s --check-prefix=INT

// PTX-LABEL: @tf32_dot
// PTX-COUNT-2: tt.elementwise_inline_asm "cvt.rna.tf32.f32 $0, $1;"
// PTX: tt.dot {{.*}}tf32_arguments_rounded

// INT-LABEL: @tf32_dot
// INT-NOT: tt.elementwise_inline_asm
// INT-DAG: %[[BIAS:.*]] = arith.constant dense<4096> : tensor<16x32xi32>
// INT-DAG: %[[MASK:.*]] = arith.constant dense<-8192> : tensor<16x32xi32>
// INT: %[[BITS:.*]] = tt.bitcast %arg0 : tensor<16x32xf32> -> tensor<16x32xi32>
// INT: %[[BIASED:.*]] = arith.addi %[[BITS]], %[[BIAS]]
// INT: %[[MASKED:.*]] = arith.andi %[[BIASED]], %[[MASK]]
// INT: %[[ROUNDED:.*]] = tt.bitcast %[[MASKED]] : tensor<16x32xi32> -> tensor<16x32xf32>
// INT: %[[IS_NAN:.*]] = arith.cmpf uno, %arg0, %arg0
// INT: %[[LHS:.*]] = arith.select %[[IS_NAN]], %arg0, %[[ROUNDED]]
// INT: %[[RHS:.*]] = arith.select
// INT: tt.dot %[[LHS]], %[[RHS]], {{.*}}tf32_arguments_rounded
tt.func @tf32_dot(%lhs: tensor<16x32xf32>, %rhs: tensor<32x64xf32>,
                  %acc: tensor<16x64xf32>) -> tensor<16x64xf32> {
  %0 = tt.dot %lhs, %rhs, %acc, inputPrecision = tf32
      : tensor<16x32xf32> * tensor<32x64xf32> -> tensor<16x64xf32>
  tt.return %0 : tensor<16x64xf32>
}

// PTX-LABEL: @ieee_dot_is_unchanged
// PTX-NOT: cvt.rna.tf32.f32
// INT-LABEL: @ieee_dot_is_unchanged
// INT-NOT: arith.andi
tt.func @ieee_dot_is_unchanged(%lhs: tensor<16x32xf32>, %rhs: tensor<32x64xf32>,
                               %acc: tensor<16x64xf32>) -> tensor<16x64xf32> {
  %0 = tt.dot %lhs, %rhs, %acc, inputPrecision = ieee
      : tensor<16x32xf32> * tensor<32x64xf32> -> tensor<16x64xf32>
  tt.return %0 : tensor<16x64xf32>
}

// PTX-LABEL: @dot_allowing_truncation_is_unchanged
// PTX-NOT: cvt.rna.tf32.f32
// INT-LABEL: @dot_allowing_truncation_is_unchanged
// INT-NOT: arith.andi
tt.func @dot_allowing_truncation_is_unchanged(
    %lhs: tensor<16x32xf32>, %rhs: tensor<32x64xf32>,
    %acc: tensor<16x64xf32>) -> tensor<16x64xf32> {
  %0 = tt.dot %lhs, %rhs, %acc, inputPrecision = tf32 {tf32_truncation_allowed}
      : tensor<16x32xf32> * tensor<32x64xf32> -> tensor<16x64xf32>
  tt.return %0 : tensor<16x64xf32>
}
