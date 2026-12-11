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
// RUN: xla-opt %s -split-input-file \
// RUN: -stablehlo-lower-to-triton="mark-tf32-truncation-allowed=true" \
// RUN: | FileCheck %s
// RUN: xla-opt %s -split-input-file -stablehlo-lower-to-triton \
// RUN: | FileCheck %s --check-prefix=OFF

// Only tf32 dots with DEFAULT precision and no algorithm may truncate.

// CHECK-LABEL: func @default_precision_may_truncate
// CHECK: tt.dot {{.*}}inputPrecision = tf32 {tf32_truncation_allowed}
// OFF-LABEL: func @default_precision_may_truncate
// OFF-NOT: tf32_truncation_allowed
func.func @default_precision_may_truncate(%arg0: tensor<2x4xf32>, %arg1: tensor<4x8xf32>, %arg2: tensor<2x8xf32>) -> tensor<2x8xf32> {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<2x4xf32>, tensor<4x8xf32>) -> tensor<2x8xf32>
  %1 = arith.addf %0, %arg2 : tensor<2x8xf32>
  return %1 : tensor<2x8xf32>
}

// -----

// CHECK-LABEL: func @high_precision_rounds
// CHECK: tt.dot {{.*}}inputPrecision = tf32
// CHECK-NOT: tf32_truncation_allowed
func.func @high_precision_rounds(%arg0: tensor<2x4xf32>, %arg1: tensor<4x8xf32>, %arg2: tensor<2x8xf32>) -> tensor<2x8xf32> {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [HIGH, HIGH] : (tensor<2x4xf32>, tensor<4x8xf32>) -> tensor<2x8xf32>
  %1 = arith.addf %0, %arg2 : tensor<2x8xf32>
  return %1 : tensor<2x8xf32>
}

// -----

// CHECK-LABEL: func @tf32_algorithm_rounds
// CHECK: tt.dot {{.*}}inputPrecision = tf32
// CHECK-NOT: tf32_truncation_allowed
func.func @tf32_algorithm_rounds(%arg0: tensor<2x4xf32>, %arg1: tensor<4x8xf32>, %arg2: tensor<2x8xf32>) -> tensor<2x8xf32> {
  %0 = "stablehlo.dot_general"(%arg0, %arg1) {
    dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>,
    precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>],
    algorithm = #stablehlo.dot_algorithm<lhs_precision_type = tf32, rhs_precision_type = tf32, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false>
  } : (tensor<2x4xf32>, tensor<4x8xf32>) -> tensor<2x8xf32>
  %1 = arith.addf %0, %arg2 : tensor<2x8xf32>
  return %1 : tensor<2x8xf32>
}

// -----

// CHECK-LABEL: func @highest_precision_is_ieee
// CHECK: tt.dot
// CHECK-NOT: tf32
func.func @highest_precision_is_ieee(%arg0: tensor<2x4xf32>, %arg1: tensor<4x8xf32>, %arg2: tensor<2x8xf32>) -> tensor<2x8xf32> {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [HIGHEST, HIGHEST] : (tensor<2x4xf32>, tensor<4x8xf32>) -> tensor<2x8xf32>
  %1 = arith.addf %0, %arg2 : tensor<2x8xf32>
  return %1 : tensor<2x8xf32>
}
