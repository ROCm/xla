// Copyright 2026 The OpenXLA Authors.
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

// XTile functions that the FlyDSL lowering refuses, and the error that names
// the operation in the way. The first part is what XLA emits for matrix
// products that are outside of what the lowering supports, as
// `fusion_to_triton --xla_dump_to` writes it before any Triton pass. The second
// part is written by hand: one supported function, changed in one place at a
// time.

// RUN: xla-fly-opt %s -xtile-lower-to-fly="gfx_version=gfx950" \
// RUN:     -split-input-file -verify-diagnostics

// C[128,192] = A[128,40] * B[40,192] with bf16 operands and an f32 result.

#indexing_map = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid mod 2) * 64), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 4]">
#indexing_map1 = #xla.indexing_map<"(pid, tid)[k_0] -> (k_0 * 8), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 4]">
#indexing_map2 = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid / 2) * 64), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 4]">
#indexing_map3 = #xla.indexing_map<"(pid, tid) -> ((pid mod 2) * 64), domain: pid in [0, 5], tid in [0, 0]">
#indexing_map4 = #xla.indexing_map<"(pid, tid) -> ((pid / 2) * 64), domain: pid in [0, 5], tid in [0, 0]">
module {
  // expected-error@+1 {{'xtile.entry_func' op takes a buffer of type 'memref<128x40xbf16>', but the FlyDSL lowering supports only 1-D and 2-D f32 buffers with a static shape}}
  xtile.entry_func @triton_fn(%arg0: memref<128x40xbf16>, %arg1: memref<40x192xbf16>, %arg2: memref<128x192xf32>, %arg3: index {xla.range = [0 : index, 5 : index]}) {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
    %c0 = arith.constant 0 : index
    %c5 = arith.constant 5 : index
    %c1 = arith.constant 1 : index
    %0 = scf.for %arg4 = %c0 to %c5 step %c1 iter_args(%arg5 = %cst) -> (tensor<64x64xf32>) {
      %3 = arith.index_cast %arg4 : index to i32
      %4 = xla.apply_indexing #indexing_map(%arg3, %arg3)[%arg4]
      %5 = xla.apply_indexing #indexing_map1(%arg3, %arg3)[%arg4]
      %6 = xtile.extract %arg0[%4, %5] [64, 8] [1, 1] : memref<128x40xbf16> -> tensor<64x8xbf16>
      %7 = xla.apply_indexing #indexing_map1(%arg3, %arg3)[%arg4]
      %8 = xla.apply_indexing #indexing_map2(%arg3, %arg3)[%arg4]
      %9 = xtile.extract %arg1[%7, %8] [8, 64] [1, 1] : memref<40x192xbf16> -> tensor<8x64xbf16>
      %cst_0 = arith.constant 0.000000e+00 : bf16
      %cst_1 = arith.constant 0.000000e+00 : bf16
      %10 = stablehlo.dot_general %6, %9, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT], algorithm = <lhs_precision_type = bf16, rhs_precision_type = bf16, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false> : (tensor<64x8xbf16>, tensor<8x64xbf16>) -> tensor<64x64xf32>
      %11 = arith.addf %arg5, %10 : tensor<64x64xf32>
      scf.yield %11 : tensor<64x64xf32>
    }
    %1 = xla.apply_indexing #indexing_map3(%arg3, %arg3)
    %2 = xla.apply_indexing #indexing_map4(%arg3, %arg3)
    xtile.insert %0 into %arg2[%1, %2] [64, 64] [1, 1] : tensor<64x64xf32> -> memref<128x192xf32>
    xtile.return
  }
}

// -----

// C[2,128,192] = A[2,128,40] * B[2,40,192] for each element of a batch.

#indexing_map = #xla.indexing_map<"(pid, tid)[k_0] -> (pid / 6), domain: pid in [0, 11], tid in [0, 0], k_0 in [0, 4]">
#indexing_map1 = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid mod 2) * 64), domain: pid in [0, 11], tid in [0, 0], k_0 in [0, 4]">
#indexing_map2 = #xla.indexing_map<"(pid, tid)[k_0] -> (k_0 * 8), domain: pid in [0, 11], tid in [0, 0], k_0 in [0, 4]">
#indexing_map3 = #xla.indexing_map<"(pid, tid)[k_0] -> (((pid / 2) mod 3) * 64), domain: pid in [0, 11], tid in [0, 0], k_0 in [0, 4]">
#indexing_map4 = #xla.indexing_map<"(pid, tid) -> (pid / 6), domain: pid in [0, 11], tid in [0, 0]">
#indexing_map5 = #xla.indexing_map<"(pid, tid) -> ((pid mod 2) * 64), domain: pid in [0, 11], tid in [0, 0]">
#indexing_map6 = #xla.indexing_map<"(pid, tid) -> (((pid / 2) mod 3) * 64), domain: pid in [0, 11], tid in [0, 0]">
module {
  // expected-error@+1 {{'xtile.entry_func' op takes a buffer of type 'memref<2x128x40xf32>', but the FlyDSL lowering supports only 1-D and 2-D f32 buffers with a static shape}}
  xtile.entry_func @triton_fn(%arg0: memref<2x128x40xf32>, %arg1: memref<2x40x192xf32>, %arg2: memref<2x128x192xf32>, %arg3: index {xla.range = [0 : index, 11 : index]}) {
    %cst = arith.constant dense<0.000000e+00> : tensor<1x64x64xf32>
    %c0 = arith.constant 0 : index
    %c5 = arith.constant 5 : index
    %c1 = arith.constant 1 : index
    %0 = scf.for %arg4 = %c0 to %c5 step %c1 iter_args(%arg5 = %cst) -> (tensor<1x64x64xf32>) {
      %4 = arith.index_cast %arg4 : index to i32
      %5 = xla.apply_indexing #indexing_map(%arg3, %arg3)[%arg4]
      %6 = xla.apply_indexing #indexing_map1(%arg3, %arg3)[%arg4]
      %7 = xla.apply_indexing #indexing_map2(%arg3, %arg3)[%arg4]
      %8 = xtile.extract %arg0[%5, %6, %7] [1, 64, 8] [1, 1, 1] : memref<2x128x40xf32> -> tensor<1x64x8xf32>
      %9 = xla.apply_indexing #indexing_map(%arg3, %arg3)[%arg4]
      %10 = xla.apply_indexing #indexing_map2(%arg3, %arg3)[%arg4]
      %11 = xla.apply_indexing #indexing_map3(%arg3, %arg3)[%arg4]
      %12 = xtile.extract %arg1[%9, %10, %11] [1, 8, 64] [1, 1, 1] : memref<2x40x192xf32> -> tensor<1x8x64xf32>
      %cst_0 = arith.constant 0.000000e+00 : f32
      %cst_1 = arith.constant 0.000000e+00 : f32
      %13 = stablehlo.dot_general %8, %12, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT], algorithm = <lhs_precision_type = f32, rhs_precision_type = f32, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false> : (tensor<1x64x8xf32>, tensor<1x8x64xf32>) -> tensor<1x64x64xf32>
      %14 = arith.addf %arg5, %13 : tensor<1x64x64xf32>
      scf.yield %14 : tensor<1x64x64xf32>
    }
    %1 = xla.apply_indexing #indexing_map4(%arg3, %arg3)
    %2 = xla.apply_indexing #indexing_map5(%arg3, %arg3)
    %3 = xla.apply_indexing #indexing_map6(%arg3, %arg3)
    xtile.insert %0 into %arg2[%1, %2, %3] [1, 64, 64] [1, 1, 1] : tensor<1x64x64xf32> -> memref<2x128x192xf32>
    xtile.return
  }
}

// -----

// C[128,192] = exp(A[128,40] * B[40,192]): an operation after the product
// that is not an elementwise arith operation. XLA writes it in the math
// dialect, and a kernel would have to be linked with the function.

#indexing_map = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid / 3) * 64), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 4]">
#indexing_map1 = #xla.indexing_map<"(pid, tid)[k_0] -> (k_0 * 8), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 4]">
#indexing_map2 = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid mod 3) * 64), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 4]">
#indexing_map3 = #xla.indexing_map<"(pid, tid) -> ((pid / 3) * 64), domain: pid in [0, 5], tid in [0, 0]">
#indexing_map4 = #xla.indexing_map<"(pid, tid) -> ((pid mod 3) * 64), domain: pid in [0, 5], tid in [0, 0]">
module {
  xtile.entry_func @triton_fn(%arg0: memref<128x40xf32>, %arg1: memref<40x192xf32>, %arg2: memref<128x192xf32>, %arg3: index {xla.range = [0 : index, 5 : index]}) {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
    %c0 = arith.constant 0 : index
    %c5 = arith.constant 5 : index
    %c1 = arith.constant 1 : index
    %0 = scf.for %arg4 = %c0 to %c5 step %c1 iter_args(%arg5 = %cst) -> (tensor<64x64xf32>) {
      %4 = arith.index_cast %arg4 : index to i32
      %5 = xla.apply_indexing #indexing_map(%arg3, %arg3)[%arg4]
      %6 = xla.apply_indexing #indexing_map1(%arg3, %arg3)[%arg4]
      %7 = xtile.extract %arg0[%5, %6] [64, 8] [1, 1] : memref<128x40xf32> -> tensor<64x8xf32>
      %8 = xla.apply_indexing #indexing_map1(%arg3, %arg3)[%arg4]
      %9 = xla.apply_indexing #indexing_map2(%arg3, %arg3)[%arg4]
      %10 = xtile.extract %arg1[%8, %9] [8, 64] [1, 1] : memref<40x192xf32> -> tensor<8x64xf32>
      %cst_0 = arith.constant 0.000000e+00 : f32
      %cst_1 = arith.constant 0.000000e+00 : f32
      %11 = stablehlo.dot_general %7, %10, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT], algorithm = <lhs_precision_type = f32, rhs_precision_type = f32, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false> : (tensor<64x8xf32>, tensor<8x64xf32>) -> tensor<64x64xf32>
      %12 = arith.addf %arg5, %11 : tensor<64x64xf32>
      scf.yield %12 : tensor<64x64xf32>
    }
    // expected-error@+1 {{'math.exp' op is not supported here: the FlyDSL lowering handles a product of two f32 matrices: one loop that adds stablehlo.dot_general(xtile.extract, xtile.extract) to an accumulator, with elementwise arith operations on each tile and on constants before the product, then elementwise arith operations on the accumulator, on constants and on vectors that are repeated along the rows or the columns, and one xtile.insert}}
    %1 = math.exp %0 : tensor<64x64xf32>
    %2 = xla.apply_indexing #indexing_map3(%arg3, %arg3)
    %3 = xla.apply_indexing #indexing_map4(%arg3, %arg3)
    xtile.insert %1 into %arg2[%2, %3] [64, 64] [1, 1] : tensor<64x64xf32> -> memref<128x192xf32>
    xtile.return
  }
}

// -----

// C[128,192] = A[128,40] * B[40,192] with a 16x64 output tile: 16 along M is
// less than what the matrix instructions of a block cover.

#indexing_map = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid mod 8) * 16), domain: pid in [0, 23], tid in [0, 0], k_0 in [0, 4]">
#indexing_map1 = #xla.indexing_map<"(pid, tid)[k_0] -> (k_0 * 8), domain: pid in [0, 23], tid in [0, 0], k_0 in [0, 4]">
#indexing_map2 = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid / 8) * 64), domain: pid in [0, 23], tid in [0, 0], k_0 in [0, 4]">
#indexing_map3 = #xla.indexing_map<"(pid, tid) -> ((pid mod 8) * 16), domain: pid in [0, 23], tid in [0, 0]">
#indexing_map4 = #xla.indexing_map<"(pid, tid) -> ((pid / 8) * 64), domain: pid in [0, 23], tid in [0, 0]">
module {
  xtile.entry_func @triton_fn(%arg0: memref<128x40xf32>, %arg1: memref<40x192xf32>, %arg2: memref<128x192xf32>, %arg3: index {xla.range = [0 : index, 23 : index]}) {
    %cst = arith.constant dense<0.000000e+00> : tensor<16x64xf32>
    %c0 = arith.constant 0 : index
    %c5 = arith.constant 5 : index
    %c1 = arith.constant 1 : index
    %0 = scf.for %arg4 = %c0 to %c5 step %c1 iter_args(%arg5 = %cst) -> (tensor<16x64xf32>) {
      %3 = arith.index_cast %arg4 : index to i32
      %4 = xla.apply_indexing #indexing_map(%arg3, %arg3)[%arg4]
      %5 = xla.apply_indexing #indexing_map1(%arg3, %arg3)[%arg4]
      %6 = xtile.extract %arg0[%4, %5] [16, 8] [1, 1] : memref<128x40xf32> -> tensor<16x8xf32>
      %7 = xla.apply_indexing #indexing_map1(%arg3, %arg3)[%arg4]
      %8 = xla.apply_indexing #indexing_map2(%arg3, %arg3)[%arg4]
      %9 = xtile.extract %arg1[%7, %8] [8, 64] [1, 1] : memref<40x192xf32> -> tensor<8x64xf32>
      %cst_0 = arith.constant 0.000000e+00 : f32
      %cst_1 = arith.constant 0.000000e+00 : f32
      // expected-error@+1 {{'stablehlo.dot_general' op multiplies 16x8 by 8x64 tiles, but the matrix instructions of a block cover 32x4 by 4x32 at a time and the tiles must be a multiple of that}}
      %10 = stablehlo.dot_general %6, %9, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT], algorithm = <lhs_precision_type = f32, rhs_precision_type = f32, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false> : (tensor<16x8xf32>, tensor<8x64xf32>) -> tensor<16x64xf32>
      %11 = arith.addf %arg5, %10 : tensor<16x64xf32>
      scf.yield %11 : tensor<16x64xf32>
    }
    %1 = xla.apply_indexing #indexing_map3(%arg3, %arg3)
    %2 = xla.apply_indexing #indexing_map4(%arg3, %arg3)
    xtile.insert %0 into %arg2[%1, %2] [16, 64] [1, 1] : tensor<16x64xf32> -> memref<128x192xf32>
    xtile.return
  }
}

// -----

// From here on the functions are written by hand. Each is the function
// `@supported` of xtile_lower_to_fly_by_hand.mlir, changed in one place.

// The tile id has no range, so the number of blocks to launch is unknown.

// expected-error@+1 {{'xtile.entry_func' op does not say how many tiles there are: the tile id needs an xla.range that starts at 0}}
xtile.entry_func @no_tile_count(%a: memref<128x40xf32>, %b: memref<40x192xf32>, %c: memref<128x192xf32>, %pid: index) {
  %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
  %c0 = arith.constant 0 : index
  %c5 = arith.constant 5 : index
  %c1 = arith.constant 1 : index
  %acc = scf.for %k = %c0 to %c5 step %c1 iter_args(%sum = %zero) -> (tensor<64x64xf32>) {
    %lhs = xtile.extract %a[%c0, %c0] [64, 8] [1, 1] : memref<128x40xf32> -> tensor<64x8xf32>
    %rhs = xtile.extract %b[%c0, %c0] [8, 64] [1, 1] : memref<40x192xf32> -> tensor<8x64xf32>
    %dot = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0] : (tensor<64x8xf32>, tensor<8x64xf32>) -> tensor<64x64xf32>
    %next = arith.addf %sum, %dot : tensor<64x64xf32>
    scf.yield %next : tensor<64x64xf32>
  }
  xtile.insert %acc into %c[%c0, %c0] [64, 64] [1, 1] : tensor<64x64xf32> -> memref<128x192xf32>
  xtile.return
}

// -----

// The buffers of a collective operation.

// expected-error@+1 {{'xtile.entry_func' op takes the buffers of a collective}}
xtile.entry_func @collective(%a: memref<128x40xf32>, %b: memref<40x192xf32>, %c: memref<128x192xf32>, %signal: memref<2xi64>, %rank: index, %pid: index {xla.range = [0 : index, 0 : index]}) attributes {has_rank, has_signal_buffer} {
  %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
  %c0 = arith.constant 0 : index
  %c5 = arith.constant 5 : index
  %c1 = arith.constant 1 : index
  %acc = scf.for %k = %c0 to %c5 step %c1 iter_args(%sum = %zero) -> (tensor<64x64xf32>) {
    %lhs = xtile.extract %a[%c0, %c0] [64, 8] [1, 1] : memref<128x40xf32> -> tensor<64x8xf32>
    %rhs = xtile.extract %b[%c0, %c0] [8, 64] [1, 1] : memref<40x192xf32> -> tensor<8x64xf32>
    %dot = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0] : (tensor<64x8xf32>, tensor<8x64xf32>) -> tensor<64x64xf32>
    %next = arith.addf %sum, %dot : tensor<64x64xf32>
    scf.yield %next : tensor<64x64xf32>
  }
  xtile.insert %acc into %c[%c0, %c0] [64, 64] [1, 1] : tensor<64x64xf32> -> memref<128x192xf32>
  xtile.return
}

// -----

// No loop: a constant goes straight to the output.

// expected-error@+1 {{'xtile.entry_func' op has no loop: the FlyDSL lowering handles a product of two f32 matrices}}
xtile.entry_func @no_loop(%a: memref<128x40xf32>, %b: memref<40x192xf32>, %c: memref<128x192xf32>, %pid: index {xla.range = [0 : index, 0 : index]}) {
  %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
  %c0 = arith.constant 0 : index
  xtile.insert %zero into %c[%c0, %c0] [64, 64] [1, 1] : tensor<64x64xf32> -> memref<128x192xf32>
  xtile.return
}

// -----

// A loop that multiplies nothing.

xtile.entry_func @no_product(%a: memref<128x40xf32>, %b: memref<40x192xf32>, %c: memref<128x192xf32>, %pid: index {xla.range = [0 : index, 0 : index]}) {
  %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
  %c0 = arith.constant 0 : index
  %c5 = arith.constant 5 : index
  %c1 = arith.constant 1 : index
  // expected-error@+1 {{'scf.for' op does not accumulate a stablehlo.dot_general: the FlyDSL lowering handles a product of two f32 matrices}}
  %acc = scf.for %k = %c0 to %c5 step %c1 iter_args(%sum = %zero) -> (tensor<64x64xf32>) {
    scf.yield %sum : tensor<64x64xf32>
  }
  xtile.insert %acc into %c[%c0, %c0] [64, 64] [1, 1] : tensor<64x64xf32> -> memref<128x192xf32>
  xtile.return
}

// -----

// A loop that carries a second value.

xtile.entry_func @two_accumulators(%a: memref<128x40xf32>, %b: memref<40x192xf32>, %c: memref<128x192xf32>, %pid: index {xla.range = [0 : index, 0 : index]}) {
  %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
  %c0 = arith.constant 0 : index
  %c5 = arith.constant 5 : index
  %c1 = arith.constant 1 : index
  // expected-error@+1 {{'scf.for' op must carry exactly one value, the accumulator}}
  %acc, %other = scf.for %k = %c0 to %c5 step %c1 iter_args(%sum = %zero, %kept = %zero) -> (tensor<64x64xf32>, tensor<64x64xf32>) {
    %lhs = xtile.extract %a[%c0, %c0] [64, 8] [1, 1] : memref<128x40xf32> -> tensor<64x8xf32>
    %rhs = xtile.extract %b[%c0, %c0] [8, 64] [1, 1] : memref<40x192xf32> -> tensor<8x64xf32>
    %dot = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0] : (tensor<64x8xf32>, tensor<8x64xf32>) -> tensor<64x64xf32>
    %next = arith.addf %sum, %dot : tensor<64x64xf32>
    scf.yield %next, %kept : tensor<64x64xf32>, tensor<64x64xf32>
  }
  xtile.insert %acc into %c[%c0, %c0] [64, 64] [1, 1] : tensor<64x64xf32> -> memref<128x192xf32>
  xtile.return
}

// -----

// The loop adds the product to itself, not to the accumulator.

xtile.entry_func @product_plus_product(%a: memref<128x40xf32>, %b: memref<40x192xf32>, %c: memref<128x192xf32>, %pid: index {xla.range = [0 : index, 0 : index]}) {
  %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
  %c0 = arith.constant 0 : index
  %c5 = arith.constant 5 : index
  %c1 = arith.constant 1 : index
  %acc = scf.for %k = %c0 to %c5 step %c1 iter_args(%sum = %zero) -> (tensor<64x64xf32>) {
    %lhs = xtile.extract %a[%c0, %c0] [64, 8] [1, 1] : memref<128x40xf32> -> tensor<64x8xf32>
    %rhs = xtile.extract %b[%c0, %c0] [8, 64] [1, 1] : memref<40x192xf32> -> tensor<8x64xf32>
    %dot = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0] : (tensor<64x8xf32>, tensor<8x64xf32>) -> tensor<64x64xf32>
    // expected-error@+1 {{'arith.addf' op must add the product to the accumulator, and nothing else may use either}}
    %next = arith.addf %dot, %dot : tensor<64x64xf32>
    scf.yield %next : tensor<64x64xf32>
  }
  xtile.insert %acc into %c[%c0, %c0] [64, 64] [1, 1] : tensor<64x64xf32> -> memref<128x192xf32>
  xtile.return
}

// -----

// The loop yields the accumulator it got, not the sum.

xtile.entry_func @sum_not_yielded(%a: memref<128x40xf32>, %b: memref<40x192xf32>, %c: memref<128x192xf32>, %pid: index {xla.range = [0 : index, 0 : index]}) {
  %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
  %c0 = arith.constant 0 : index
  %c5 = arith.constant 5 : index
  %c1 = arith.constant 1 : index
  %acc = scf.for %k = %c0 to %c5 step %c1 iter_args(%sum = %zero) -> (tensor<64x64xf32>) {
    %lhs = xtile.extract %a[%c0, %c0] [64, 8] [1, 1] : memref<128x40xf32> -> tensor<64x8xf32>
    %rhs = xtile.extract %b[%c0, %c0] [8, 64] [1, 1] : memref<40x192xf32> -> tensor<8x64xf32>
    %dot = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0] : (tensor<64x8xf32>, tensor<8x64xf32>) -> tensor<64x64xf32>
    // expected-error@+1 {{'arith.addf' op must add the product to the accumulator, and nothing else may use either}}
    %next = arith.addf %sum, %dot : tensor<64x64xf32>
    scf.yield %sum : tensor<64x64xf32>
  }
  xtile.insert %acc into %c[%c0, %c0] [64, 64] [1, 1] : tensor<64x64xf32> -> memref<128x192xf32>
  xtile.return
}

// -----

// The accumulator starts at a constant whose elements differ. The tiles are
// small so that the constant can be written out.

xtile.entry_func @accumulator_not_uniform(%a: memref<4x4xf32>, %b: memref<4x4xf32>, %c: memref<4x4xf32>, %pid: index {xla.range = [0 : index, 0 : index]}) {
  %start = arith.constant dense<[[0.000000e+00, 1.000000e+00]]> : tensor<1x2xf32>
  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %c1 = arith.constant 1 : index
  // expected-error@+1 {{'scf.for' op must start the accumulator at a constant that repeats one value}}
  %acc = scf.for %k = %c0 to %c2 step %c1 iter_args(%sum = %start) -> (tensor<1x2xf32>) {
    %lhs = xtile.extract %a[%c0, %c0] [1, 2] [1, 1] : memref<4x4xf32> -> tensor<1x2xf32>
    %rhs = xtile.extract %b[%c0, %c0] [2, 2] [1, 1] : memref<4x4xf32> -> tensor<2x2xf32>
    %dot = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0] : (tensor<1x2xf32>, tensor<2x2xf32>) -> tensor<1x2xf32>
    %next = arith.addf %sum, %dot : tensor<1x2xf32>
    scf.yield %next : tensor<1x2xf32>
  }
  xtile.insert %acc into %c[%c0, %c0] [1, 2] [1, 1] : tensor<1x2xf32> -> memref<4x4xf32>
  xtile.return
}

// -----

// The function stores the constant, not the result of the loop.

xtile.entry_func @result_not_stored(%a: memref<128x40xf32>, %b: memref<40x192xf32>, %c: memref<128x192xf32>, %pid: index {xla.range = [0 : index, 0 : index]}) {
  %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
  %stored = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
  %c0 = arith.constant 0 : index
  %c5 = arith.constant 5 : index
  %c1 = arith.constant 1 : index
  %acc = scf.for %k = %c0 to %c5 step %c1 iter_args(%sum = %zero) -> (tensor<64x64xf32>) {
    %lhs = xtile.extract %a[%c0, %c0] [64, 8] [1, 1] : memref<128x40xf32> -> tensor<64x8xf32>
    %rhs = xtile.extract %b[%c0, %c0] [8, 64] [1, 1] : memref<40x192xf32> -> tensor<8x64xf32>
    %dot = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0] : (tensor<64x8xf32>, tensor<8x64xf32>) -> tensor<64x64xf32>
    %next = arith.addf %sum, %dot : tensor<64x64xf32>
    scf.yield %next : tensor<64x64xf32>
  }
  // expected-error@+1 {{'xtile.insert' op must store the accumulator of the loop, or what elementwise operations make of it}}
  xtile.insert %stored into %c[%c0, %c0] [64, 64] [1, 1] : tensor<64x64xf32> -> memref<128x192xf32>
  xtile.return
}

// -----

// The product takes the same tile twice.

xtile.entry_func @one_tile_twice(%a: memref<128x40xf32>, %b: memref<40x192xf32>, %c: memref<128x192xf32>, %pid: index {xla.range = [0 : index, 0 : index]}) {
  %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
  %c0 = arith.constant 0 : index
  %c5 = arith.constant 5 : index
  %c1 = arith.constant 1 : index
  %acc = scf.for %k = %c0 to %c5 step %c1 iter_args(%sum = %zero) -> (tensor<64x64xf32>) {
    %lhs = xtile.extract %a[%c0, %c0] [64, 8] [1, 1] : memref<128x40xf32> -> tensor<64x8xf32>
    %rhs = xtile.extract %b[%c0, %c0] [8, 64] [1, 1] : memref<40x192xf32> -> tensor<8x64xf32>
    // expected-error@+1 {{'stablehlo.dot_general' op must multiply two tiles that the loop reads with xtile.extract and uses for nothing else}}
    %dot = stablehlo.dot_general %lhs, %lhs, contracting_dims = [1] x [1] : (tensor<64x8xf32>, tensor<64x8xf32>) -> tensor<64x64xf32>
    %next = arith.addf %sum, %dot : tensor<64x64xf32>
    scf.yield %next : tensor<64x64xf32>
  }
  xtile.insert %acc into %c[%c0, %c0] [64, 64] [1, 1] : tensor<64x64xf32> -> memref<128x192xf32>
  xtile.return
}

// -----

// The loop reads a third tile.

xtile.entry_func @third_tile(%a: memref<128x40xf32>, %b: memref<40x192xf32>, %c: memref<128x192xf32>, %pid: index {xla.range = [0 : index, 0 : index]}) {
  %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
  %c0 = arith.constant 0 : index
  %c5 = arith.constant 5 : index
  %c1 = arith.constant 1 : index
  %acc = scf.for %k = %c0 to %c5 step %c1 iter_args(%sum = %zero) -> (tensor<64x64xf32>) {
    %lhs = xtile.extract %a[%c0, %c0] [64, 8] [1, 1] : memref<128x40xf32> -> tensor<64x8xf32>
    %rhs = xtile.extract %b[%c0, %c0] [8, 64] [1, 1] : memref<40x192xf32> -> tensor<8x64xf32>
    %unused = xtile.extract %c[%c0, %c0] [64, 64] [1, 1] : memref<128x192xf32> -> tensor<64x64xf32>
    // expected-error@+1 {{'stablehlo.dot_general' op must multiply two tiles that the loop reads with xtile.extract and uses for nothing else}}
    %dot = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0] : (tensor<64x8xf32>, tensor<8x64xf32>) -> tensor<64x64xf32>
    %next = arith.addf %sum, %dot : tensor<64x64xf32>
    scf.yield %next : tensor<64x64xf32>
  }
  xtile.insert %acc into %c[%c0, %c0] [64, 64] [1, 1] : tensor<64x64xf32> -> memref<128x192xf32>
  xtile.return
}

// -----

// A dot algorithm that computes in bf16.

xtile.entry_func @bf16_algorithm(%a: memref<128x40xf32>, %b: memref<40x192xf32>, %c: memref<128x192xf32>, %pid: index {xla.range = [0 : index, 0 : index]}) {
  %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
  %c0 = arith.constant 0 : index
  %c5 = arith.constant 5 : index
  %c1 = arith.constant 1 : index
  %acc = scf.for %k = %c0 to %c5 step %c1 iter_args(%sum = %zero) -> (tensor<64x64xf32>) {
    %lhs = xtile.extract %a[%c0, %c0] [64, 8] [1, 1] : memref<128x40xf32> -> tensor<64x8xf32>
    %rhs = xtile.extract %b[%c0, %c0] [8, 64] [1, 1] : memref<40x192xf32> -> tensor<8x64xf32>
    // expected-error@+1 {{'stablehlo.dot_general' op must be a plain f32 product: f32 operands, an f32 result and no other dot algorithm than dot_f32_f32_f32}}
    %dot = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT], algorithm = <lhs_precision_type = bf16, rhs_precision_type = bf16, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false> : (tensor<64x8xf32>, tensor<8x64xf32>) -> tensor<64x64xf32>
    %next = arith.addf %sum, %dot : tensor<64x64xf32>
    scf.yield %next : tensor<64x64xf32>
  }
  xtile.insert %acc into %c[%c0, %c0] [64, 64] [1, 1] : tensor<64x64xf32> -> memref<128x192xf32>
  xtile.return
}

// -----

// A tile that takes every second row of the lhs.

xtile.entry_func @strided_tile(%a: memref<128x40xf32>, %b: memref<40x192xf32>, %c: memref<128x192xf32>, %pid: index {xla.range = [0 : index, 0 : index]}) {
  %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
  %c0 = arith.constant 0 : index
  %c5 = arith.constant 5 : index
  %c1 = arith.constant 1 : index
  %acc = scf.for %k = %c0 to %c5 step %c1 iter_args(%sum = %zero) -> (tensor<64x64xf32>) {
    // expected-error@+1 {{'xtile.extract' op must address a contiguous 2-D tile; strides and dropped dimensions are not supported by the FlyDSL lowering}}
    %lhs = xtile.extract %a[%c0, %c0] [64, 8] [2, 1] : memref<128x40xf32> -> tensor<64x8xf32>
    %rhs = xtile.extract %b[%c0, %c0] [8, 64] [1, 1] : memref<40x192xf32> -> tensor<8x64xf32>
    %dot = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0] : (tensor<64x8xf32>, tensor<8x64xf32>) -> tensor<64x64xf32>
    %next = arith.addf %sum, %dot : tensor<64x64xf32>
    scf.yield %next : tensor<64x64xf32>
  }
  xtile.insert %acc into %c[%c0, %c0] [64, 64] [1, 1] : tensor<64x64xf32> -> memref<128x192xf32>
  xtile.return
}

// -----

// An offset that plain arithmetic computes: nothing says what values it takes.

xtile.entry_func @offset_without_range(%a: memref<128x40xf32>, %b: memref<40x192xf32>, %c: memref<128x192xf32>, %pid: index {xla.range = [0 : index, 1 : index]}) {
  %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
  %c0 = arith.constant 0 : index
  %c5 = arith.constant 5 : index
  %c1 = arith.constant 1 : index
  %c64 = arith.constant 64 : index
  %row = arith.muli %pid, %c64 : index
  %acc = scf.for %k = %c0 to %c5 step %c1 iter_args(%sum = %zero) -> (tensor<64x64xf32>) {
    // expected-error@+1 {{'xtile.extract' op has an offset in dimension 0 whose values are not known, so the tile cannot be shown to lie inside the buffer}}
    %lhs = xtile.extract %a[%row, %c0] [64, 8] [1, 1] : memref<128x40xf32> -> tensor<64x8xf32>
    %rhs = xtile.extract %b[%c0, %c0] [8, 64] [1, 1] : memref<40x192xf32> -> tensor<8x64xf32>
    %dot = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0] : (tensor<64x8xf32>, tensor<8x64xf32>) -> tensor<64x64xf32>
    %next = arith.addf %sum, %dot : tensor<64x64xf32>
    scf.yield %next : tensor<64x64xf32>
  }
  xtile.insert %acc into %c[%row, %c0] [64, 64] [1, 1] : tensor<64x64xf32> -> memref<128x192xf32>
  xtile.return
}

// -----

// The map of the row offset says that the tile id is 0 or 1, for which the
// tile lies inside the buffer. The function runs for the tile ids 0 to 5.

xtile.entry_func @tile_id_outside_of_map(%a: memref<128x40xf32>, %b: memref<40x192xf32>, %c: memref<128x192xf32>, %pid: index {xla.range = [0 : index, 5 : index]}) {
  %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
  %c0 = arith.constant 0 : index
  %c5 = arith.constant 5 : index
  %c1 = arith.constant 1 : index
  %row = xla.apply_indexing #xla.indexing_map<"(pid) -> (pid * 64), domain: pid in [0, 1]">(%pid)
  %acc = scf.for %k = %c0 to %c5 step %c1 iter_args(%sum = %zero) -> (tensor<64x64xf32>) {
    // expected-error@+1 {{'xtile.extract' op has an offset in dimension 0 whose values are not known, so the tile cannot be shown to lie inside the buffer: an offset must be a constant or an xla.apply_indexing whose operands stay inside the domain of its map}}
    %lhs = xtile.extract %a[%row, %c0] [64, 8] [1, 1] : memref<128x40xf32> -> tensor<64x8xf32>
    %rhs = xtile.extract %b[%c0, %c0] [8, 64] [1, 1] : memref<40x192xf32> -> tensor<8x64xf32>
    %dot = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0] : (tensor<64x8xf32>, tensor<8x64xf32>) -> tensor<64x64xf32>
    %next = arith.addf %sum, %dot : tensor<64x64xf32>
    scf.yield %next : tensor<64x64xf32>
  }
  xtile.insert %acc into %c[%row, %c0] [64, 64] [1, 1] : tensor<64x64xf32> -> memref<128x192xf32>
  xtile.return
}

// -----

// The loop runs one iteration more than the map of the column offset says,
// and in that iteration the tile would start at column 40 of 40.

xtile.entry_func @iteration_outside_of_map(%a: memref<128x40xf32>, %b: memref<40x192xf32>, %c: memref<128x192xf32>, %pid: index {xla.range = [0 : index, 0 : index]}) {
  %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
  %c0 = arith.constant 0 : index
  %c6 = arith.constant 6 : index
  %c1 = arith.constant 1 : index
  %acc = scf.for %k = %c0 to %c6 step %c1 iter_args(%sum = %zero) -> (tensor<64x64xf32>) {
    %column = xla.apply_indexing #xla.indexing_map<"(pid)[k] -> (k * 8), domain: pid in [0, 0], k in [0, 4]">(%pid)[%k]
    // expected-error@+1 {{'xtile.extract' op has an offset in dimension 1 whose values are not known, so the tile cannot be shown to lie inside the buffer}}
    %lhs = xtile.extract %a[%c0, %column] [64, 8] [1, 1] : memref<128x40xf32> -> tensor<64x8xf32>
    %rhs = xtile.extract %b[%column, %c0] [8, 64] [1, 1] : memref<40x192xf32> -> tensor<8x64xf32>
    %dot = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0] : (tensor<64x8xf32>, tensor<8x64xf32>) -> tensor<64x64xf32>
    %next = arith.addf %sum, %dot : tensor<64x64xf32>
    scf.yield %next : tensor<64x64xf32>
  }
  xtile.insert %acc into %c[%c0, %c0] [64, 64] [1, 1] : tensor<64x64xf32> -> memref<128x192xf32>
  xtile.return
}

// -----

// A tile of the output that starts at a constant column past where a whole
// tile fits.

xtile.entry_func @constant_offset_outside(%a: memref<128x40xf32>, %b: memref<40x192xf32>, %c: memref<128x192xf32>, %pid: index {xla.range = [0 : index, 0 : index]}) {
  %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
  %c0 = arith.constant 0 : index
  %c5 = arith.constant 5 : index
  %c1 = arith.constant 1 : index
  %c129 = arith.constant 129 : index
  %acc = scf.for %k = %c0 to %c5 step %c1 iter_args(%sum = %zero) -> (tensor<64x64xf32>) {
    %lhs = xtile.extract %a[%c0, %c0] [64, 8] [1, 1] : memref<128x40xf32> -> tensor<64x8xf32>
    %rhs = xtile.extract %b[%c0, %c0] [8, 64] [1, 1] : memref<40x192xf32> -> tensor<8x64xf32>
    %dot = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0] : (tensor<64x8xf32>, tensor<8x64xf32>) -> tensor<64x64xf32>
    %next = arith.addf %sum, %dot : tensor<64x64xf32>
    scf.yield %next : tensor<64x64xf32>
  }
  // expected-error@+1 {{'xtile.insert' op may reach outside its buffer in dimension 1: a tile of 64 at offsets [129, 129] in a dimension of 192. The FlyDSL lowering moves a tile back inside along M and along N}}
  xtile.insert %acc into %c[%c0, %c129] [64, 64] [1, 1] : tensor<64x64xf32> -> memref<128x192xf32>
  xtile.return
}

// -----

// From here on the functions are what XLA emits for
// C[100,192] = A[100,44] * B[44,192] with a 64x64 output tile and 8 of the
// contracted dimension per iteration, which the lowering supports (see
// xtile_lower_to_fly_partial_tiles.mlir), changed in one place. 44 is not a
// multiple of 8, so the function masks the last tile along K, and the kernel
// leaves out what the masks zero without computing them. So the masks have to
// be exactly the ones of a tile that sticks out.

// The mask of the lhs zeroes the elements from 40 on, not from 44 on.

#indexing_map = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid mod 2) * 64), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 5]">
#indexing_map1 = #xla.indexing_map<"(pid, tid)[k_0] -> (k_0 * 8), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 5]">
#indexing_map2 = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid / 2) * 64), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 5]">
#indexing_map3 = #xla.indexing_map<"(pid, tid) -> ((pid mod 2) * 64), domain: pid in [0, 5], tid in [0, 0]">
#indexing_map4 = #xla.indexing_map<"(pid, tid) -> ((pid / 2) * 64), domain: pid in [0, 5], tid in [0, 0]">
module {
  xtile.entry_func @mask_keeps_too_few(%arg0: memref<100x44xf32>, %arg1: memref<44x192xf32>, %arg2: memref<100x192xf32>, %arg3: index {xla.range = [0 : index, 5 : index]}) {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
    %c0 = arith.constant 0 : index
    %c6 = arith.constant 6 : index
    %c1 = arith.constant 1 : index
    %0 = scf.for %arg4 = %c0 to %c6 step %c1 iter_args(%arg5 = %cst) -> (tensor<64x64xf32>) {
      %3 = arith.index_cast %arg4 : index to i32
      %4 = xla.apply_indexing #indexing_map(%arg3, %arg3)[%arg4]
      %5 = xla.apply_indexing #indexing_map1(%arg3, %arg3)[%arg4]
      %6 = xtile.extract %arg0[%4, %5] [64, 8] [1, 1] : memref<100x44xf32> -> tensor<64x8xf32>
      %7 = xla.apply_indexing #indexing_map1(%arg3, %arg3)[%arg4]
      %8 = xla.apply_indexing #indexing_map2(%arg3, %arg3)[%arg4]
      %9 = xtile.extract %arg1[%7, %8] [8, 64] [1, 1] : memref<44x192xf32> -> tensor<8x64xf32>
      %cst_0 = arith.constant 0.000000e+00 : f32
      %c8_i32 = arith.constant 8 : i32
      %c44_i32 = arith.constant 44 : i32
      %10 = arith.divsi %c44_i32, %c8_i32 : i32
      %11 = arith.cmpi sge, %3, %10 : i32
      // expected-error@+1 {{'scf.if' op is not the mask of a tile that sticks out of its matrix along the contracted dimension: it does not keep the elements before the end of the matrix}}
      %12 = scf.if %11 -> (tensor<64x8xf32>) {
        %18 = arith.muli %3, %c8_i32 : i32
        %19 = stablehlo.iota dim = 0 : tensor<8xi32>
        %from_elements = tensor.from_elements %18 : tensor<i32>
        %20 = stablehlo.broadcast_in_dim %from_elements, dims = [] : (tensor<i32>) -> tensor<8xi32>
        %21 = arith.addi %19, %20 : tensor<8xi32>
        %cst_4 = arith.constant dense<40> : tensor<8xi32>
        %22 = arith.cmpi slt, %21, %cst_4 : tensor<8xi32>
        %23 = stablehlo.broadcast_in_dim %22, dims = [1] : (tensor<8xi1>) -> tensor<64x8xi1>
        %from_elements_5 = tensor.from_elements %cst_0 : tensor<f32>
        %24 = stablehlo.broadcast_in_dim %from_elements_5, dims = [] : (tensor<f32>) -> tensor<64x8xf32>
        %25 = arith.select %23, %6, %24 : tensor<64x8xi1>, tensor<64x8xf32>
        scf.yield %25 : tensor<64x8xf32>
      } else {
        scf.yield %6 : tensor<64x8xf32>
      }
      %cst_1 = arith.constant 0.000000e+00 : f32
      %c8_i32_2 = arith.constant 8 : i32
      %c44_i32_3 = arith.constant 44 : i32
      %13 = arith.divsi %c44_i32_3, %c8_i32_2 : i32
      %14 = arith.cmpi sge, %3, %13 : i32
      %15 = scf.if %14 -> (tensor<8x64xf32>) {
        %18 = arith.muli %3, %c8_i32_2 : i32
        %19 = stablehlo.iota dim = 0 : tensor<8xi32>
        %from_elements = tensor.from_elements %18 : tensor<i32>
        %20 = stablehlo.broadcast_in_dim %from_elements, dims = [] : (tensor<i32>) -> tensor<8xi32>
        %21 = arith.addi %19, %20 : tensor<8xi32>
        %cst_4 = arith.constant dense<44> : tensor<8xi32>
        %22 = arith.cmpi slt, %21, %cst_4 : tensor<8xi32>
        %23 = stablehlo.broadcast_in_dim %22, dims = [0] : (tensor<8xi1>) -> tensor<8x64xi1>
        %from_elements_5 = tensor.from_elements %cst_1 : tensor<f32>
        %24 = stablehlo.broadcast_in_dim %from_elements_5, dims = [] : (tensor<f32>) -> tensor<8x64xf32>
        %25 = arith.select %23, %9, %24 : tensor<8x64xi1>, tensor<8x64xf32>
        scf.yield %25 : tensor<8x64xf32>
      } else {
        scf.yield %9 : tensor<8x64xf32>
      }
      %16 = stablehlo.dot_general %12, %15, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT], algorithm = <lhs_precision_type = f32, rhs_precision_type = f32, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false> : (tensor<64x8xf32>, tensor<8x64xf32>) -> tensor<64x64xf32>
      %17 = arith.addf %arg5, %16 : tensor<64x64xf32>
      scf.yield %17 : tensor<64x64xf32>
    }
    %1 = xla.apply_indexing #indexing_map3(%arg3, %arg3)
    %2 = xla.apply_indexing #indexing_map4(%arg3, %arg3)
    xtile.insert %0 into %arg2[%1, %2] [64, 64] [1, 1] : tensor<64x64xf32> -> memref<100x192xf32>
    xtile.return
  }
}

// -----

// The product takes the tile of the rhs without its mask.

#indexing_map = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid mod 2) * 64), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 5]">
#indexing_map1 = #xla.indexing_map<"(pid, tid)[k_0] -> (k_0 * 8), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 5]">
#indexing_map2 = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid / 2) * 64), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 5]">
#indexing_map3 = #xla.indexing_map<"(pid, tid) -> ((pid mod 2) * 64), domain: pid in [0, 5], tid in [0, 0]">
#indexing_map4 = #xla.indexing_map<"(pid, tid) -> ((pid / 2) * 64), domain: pid in [0, 5], tid in [0, 0]">
module {
  xtile.entry_func @one_operand_masked(%arg0: memref<100x44xf32>, %arg1: memref<44x192xf32>, %arg2: memref<100x192xf32>, %arg3: index {xla.range = [0 : index, 5 : index]}) {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
    %c0 = arith.constant 0 : index
    %c6 = arith.constant 6 : index
    %c1 = arith.constant 1 : index
    %0 = scf.for %arg4 = %c0 to %c6 step %c1 iter_args(%arg5 = %cst) -> (tensor<64x64xf32>) {
      %3 = arith.index_cast %arg4 : index to i32
      %4 = xla.apply_indexing #indexing_map(%arg3, %arg3)[%arg4]
      %5 = xla.apply_indexing #indexing_map1(%arg3, %arg3)[%arg4]
      %6 = xtile.extract %arg0[%4, %5] [64, 8] [1, 1] : memref<100x44xf32> -> tensor<64x8xf32>
      %7 = xla.apply_indexing #indexing_map1(%arg3, %arg3)[%arg4]
      %8 = xla.apply_indexing #indexing_map2(%arg3, %arg3)[%arg4]
      %9 = xtile.extract %arg1[%7, %8] [8, 64] [1, 1] : memref<44x192xf32> -> tensor<8x64xf32>
      %cst_0 = arith.constant 0.000000e+00 : f32
      %c8_i32 = arith.constant 8 : i32
      %c44_i32 = arith.constant 44 : i32
      %10 = arith.divsi %c44_i32, %c8_i32 : i32
      %11 = arith.cmpi sge, %3, %10 : i32
      %12 = scf.if %11 -> (tensor<64x8xf32>) {
        %18 = arith.muli %3, %c8_i32 : i32
        %19 = stablehlo.iota dim = 0 : tensor<8xi32>
        %from_elements = tensor.from_elements %18 : tensor<i32>
        %20 = stablehlo.broadcast_in_dim %from_elements, dims = [] : (tensor<i32>) -> tensor<8xi32>
        %21 = arith.addi %19, %20 : tensor<8xi32>
        %cst_4 = arith.constant dense<44> : tensor<8xi32>
        %22 = arith.cmpi slt, %21, %cst_4 : tensor<8xi32>
        %23 = stablehlo.broadcast_in_dim %22, dims = [1] : (tensor<8xi1>) -> tensor<64x8xi1>
        %from_elements_5 = tensor.from_elements %cst_0 : tensor<f32>
        %24 = stablehlo.broadcast_in_dim %from_elements_5, dims = [] : (tensor<f32>) -> tensor<64x8xf32>
        %25 = arith.select %23, %6, %24 : tensor<64x8xi1>, tensor<64x8xf32>
        scf.yield %25 : tensor<64x8xf32>
      } else {
        scf.yield %6 : tensor<64x8xf32>
      }
      %cst_1 = arith.constant 0.000000e+00 : f32
      %c8_i32_2 = arith.constant 8 : i32
      %c44_i32_3 = arith.constant 44 : i32
      %13 = arith.divsi %c44_i32_3, %c8_i32_2 : i32
      %14 = arith.cmpi sge, %3, %13 : i32
      %15 = scf.if %14 -> (tensor<8x64xf32>) {
        %18 = arith.muli %3, %c8_i32_2 : i32
        %19 = stablehlo.iota dim = 0 : tensor<8xi32>
        %from_elements = tensor.from_elements %18 : tensor<i32>
        %20 = stablehlo.broadcast_in_dim %from_elements, dims = [] : (tensor<i32>) -> tensor<8xi32>
        %21 = arith.addi %19, %20 : tensor<8xi32>
        %cst_4 = arith.constant dense<44> : tensor<8xi32>
        %22 = arith.cmpi slt, %21, %cst_4 : tensor<8xi32>
        %23 = stablehlo.broadcast_in_dim %22, dims = [0] : (tensor<8xi1>) -> tensor<8x64xi1>
        %from_elements_5 = tensor.from_elements %cst_1 : tensor<f32>
        %24 = stablehlo.broadcast_in_dim %from_elements_5, dims = [] : (tensor<f32>) -> tensor<8x64xf32>
        %25 = arith.select %23, %9, %24 : tensor<8x64xi1>, tensor<8x64xf32>
        scf.yield %25 : tensor<8x64xf32>
      } else {
        scf.yield %9 : tensor<8x64xf32>
      }
      // expected-error@+1 {{'stablehlo.dot_general' op must multiply two tiles that the loop reads with xtile.extract and uses for nothing else, both or neither masked along the contracted dimension}}
      %16 = stablehlo.dot_general %12, %9, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT], algorithm = <lhs_precision_type = f32, rhs_precision_type = f32, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false> : (tensor<64x8xf32>, tensor<8x64xf32>) -> tensor<64x64xf32>
      %17 = arith.addf %arg5, %16 : tensor<64x64xf32>
      scf.yield %17 : tensor<64x64xf32>
    }
    %1 = xla.apply_indexing #indexing_map3(%arg3, %arg3)
    %2 = xla.apply_indexing #indexing_map4(%arg3, %arg3)
    xtile.insert %0 into %arg2[%1, %2] [64, 64] [1, 1] : tensor<64x64xf32> -> memref<100x192xf32>
    xtile.return
  }
}

// -----

// The tiles along K start 4 apart, so they overlap, and the masks are about
// other elements than the ones that stick out.

#indexing_map = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid mod 2) * 64), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 5]">
#indexing_map1 = #xla.indexing_map<"(pid, tid)[k_0] -> (k_0 * 4), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 5]">
#indexing_map2 = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid / 2) * 64), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 5]">
#indexing_map3 = #xla.indexing_map<"(pid, tid) -> ((pid mod 2) * 64), domain: pid in [0, 5], tid in [0, 0]">
#indexing_map4 = #xla.indexing_map<"(pid, tid) -> ((pid / 2) * 64), domain: pid in [0, 5], tid in [0, 0]">
module {
  xtile.entry_func @tiles_overlap_along_k(%arg0: memref<100x44xf32>, %arg1: memref<44x192xf32>, %arg2: memref<100x192xf32>, %arg3: index {xla.range = [0 : index, 5 : index]}) {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
    %c0 = arith.constant 0 : index
    %c6 = arith.constant 6 : index
    %c1 = arith.constant 1 : index
    // expected-error@+1 {{'scf.for' op masks its tiles along the contracted dimension, which the FlyDSL lowering supports only for a loop that counts the tiles from 0 and reads tile i of both operands at i times the tile size}}
    %0 = scf.for %arg4 = %c0 to %c6 step %c1 iter_args(%arg5 = %cst) -> (tensor<64x64xf32>) {
      %3 = arith.index_cast %arg4 : index to i32
      %4 = xla.apply_indexing #indexing_map(%arg3, %arg3)[%arg4]
      %5 = xla.apply_indexing #indexing_map1(%arg3, %arg3)[%arg4]
      %6 = xtile.extract %arg0[%4, %5] [64, 8] [1, 1] : memref<100x44xf32> -> tensor<64x8xf32>
      %7 = xla.apply_indexing #indexing_map1(%arg3, %arg3)[%arg4]
      %8 = xla.apply_indexing #indexing_map2(%arg3, %arg3)[%arg4]
      %9 = xtile.extract %arg1[%7, %8] [8, 64] [1, 1] : memref<44x192xf32> -> tensor<8x64xf32>
      %cst_0 = arith.constant 0.000000e+00 : f32
      %c8_i32 = arith.constant 8 : i32
      %c44_i32 = arith.constant 44 : i32
      %10 = arith.divsi %c44_i32, %c8_i32 : i32
      %11 = arith.cmpi sge, %3, %10 : i32
      %12 = scf.if %11 -> (tensor<64x8xf32>) {
        %18 = arith.muli %3, %c8_i32 : i32
        %19 = stablehlo.iota dim = 0 : tensor<8xi32>
        %from_elements = tensor.from_elements %18 : tensor<i32>
        %20 = stablehlo.broadcast_in_dim %from_elements, dims = [] : (tensor<i32>) -> tensor<8xi32>
        %21 = arith.addi %19, %20 : tensor<8xi32>
        %cst_4 = arith.constant dense<44> : tensor<8xi32>
        %22 = arith.cmpi slt, %21, %cst_4 : tensor<8xi32>
        %23 = stablehlo.broadcast_in_dim %22, dims = [1] : (tensor<8xi1>) -> tensor<64x8xi1>
        %from_elements_5 = tensor.from_elements %cst_0 : tensor<f32>
        %24 = stablehlo.broadcast_in_dim %from_elements_5, dims = [] : (tensor<f32>) -> tensor<64x8xf32>
        %25 = arith.select %23, %6, %24 : tensor<64x8xi1>, tensor<64x8xf32>
        scf.yield %25 : tensor<64x8xf32>
      } else {
        scf.yield %6 : tensor<64x8xf32>
      }
      %cst_1 = arith.constant 0.000000e+00 : f32
      %c8_i32_2 = arith.constant 8 : i32
      %c44_i32_3 = arith.constant 44 : i32
      %13 = arith.divsi %c44_i32_3, %c8_i32_2 : i32
      %14 = arith.cmpi sge, %3, %13 : i32
      %15 = scf.if %14 -> (tensor<8x64xf32>) {
        %18 = arith.muli %3, %c8_i32_2 : i32
        %19 = stablehlo.iota dim = 0 : tensor<8xi32>
        %from_elements = tensor.from_elements %18 : tensor<i32>
        %20 = stablehlo.broadcast_in_dim %from_elements, dims = [] : (tensor<i32>) -> tensor<8xi32>
        %21 = arith.addi %19, %20 : tensor<8xi32>
        %cst_4 = arith.constant dense<44> : tensor<8xi32>
        %22 = arith.cmpi slt, %21, %cst_4 : tensor<8xi32>
        %23 = stablehlo.broadcast_in_dim %22, dims = [0] : (tensor<8xi1>) -> tensor<8x64xi1>
        %from_elements_5 = tensor.from_elements %cst_1 : tensor<f32>
        %24 = stablehlo.broadcast_in_dim %from_elements_5, dims = [] : (tensor<f32>) -> tensor<8x64xf32>
        %25 = arith.select %23, %9, %24 : tensor<8x64xi1>, tensor<8x64xf32>
        scf.yield %25 : tensor<8x64xf32>
      } else {
        scf.yield %9 : tensor<8x64xf32>
      }
      %16 = stablehlo.dot_general %12, %15, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT], algorithm = <lhs_precision_type = f32, rhs_precision_type = f32, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false> : (tensor<64x8xf32>, tensor<8x64xf32>) -> tensor<64x64xf32>
      %17 = arith.addf %arg5, %16 : tensor<64x64xf32>
      scf.yield %17 : tensor<64x64xf32>
    }
    %1 = xla.apply_indexing #indexing_map3(%arg3, %arg3)
    %2 = xla.apply_indexing #indexing_map4(%arg3, %arg3)
    xtile.insert %0 into %arg2[%1, %2] [64, 64] [1, 1] : tensor<64x64xf32> -> memref<100x192xf32>
    xtile.return
  }
}

// -----

// The loop has a seventh step, whose tiles lie outside of K altogether.

#indexing_map = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid mod 2) * 64), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 6]">
#indexing_map1 = #xla.indexing_map<"(pid, tid)[k_0] -> (k_0 * 8), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 6]">
#indexing_map2 = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid / 2) * 64), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 6]">
#indexing_map3 = #xla.indexing_map<"(pid, tid) -> ((pid mod 2) * 64), domain: pid in [0, 5], tid in [0, 0]">
#indexing_map4 = #xla.indexing_map<"(pid, tid) -> ((pid / 2) * 64), domain: pid in [0, 5], tid in [0, 0]">
module {
  xtile.entry_func @tile_outside_of_k(%arg0: memref<100x44xf32>, %arg1: memref<44x192xf32>, %arg2: memref<100x192xf32>, %arg3: index {xla.range = [0 : index, 5 : index]}) {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
    %c0 = arith.constant 0 : index
    %c6 = arith.constant 7 : index
    %c1 = arith.constant 1 : index
    // expected-error@+1 {{'scf.for' op has 7 steps of 8 along a contracted dimension of 44: a tile that lies outside of it altogether is not supported by the FlyDSL lowering}}
    %0 = scf.for %arg4 = %c0 to %c6 step %c1 iter_args(%arg5 = %cst) -> (tensor<64x64xf32>) {
      %3 = arith.index_cast %arg4 : index to i32
      %4 = xla.apply_indexing #indexing_map(%arg3, %arg3)[%arg4]
      %5 = xla.apply_indexing #indexing_map1(%arg3, %arg3)[%arg4]
      %6 = xtile.extract %arg0[%4, %5] [64, 8] [1, 1] : memref<100x44xf32> -> tensor<64x8xf32>
      %7 = xla.apply_indexing #indexing_map1(%arg3, %arg3)[%arg4]
      %8 = xla.apply_indexing #indexing_map2(%arg3, %arg3)[%arg4]
      %9 = xtile.extract %arg1[%7, %8] [8, 64] [1, 1] : memref<44x192xf32> -> tensor<8x64xf32>
      %cst_0 = arith.constant 0.000000e+00 : f32
      %c8_i32 = arith.constant 8 : i32
      %c44_i32 = arith.constant 44 : i32
      %10 = arith.divsi %c44_i32, %c8_i32 : i32
      %11 = arith.cmpi sge, %3, %10 : i32
      %12 = scf.if %11 -> (tensor<64x8xf32>) {
        %18 = arith.muli %3, %c8_i32 : i32
        %19 = stablehlo.iota dim = 0 : tensor<8xi32>
        %from_elements = tensor.from_elements %18 : tensor<i32>
        %20 = stablehlo.broadcast_in_dim %from_elements, dims = [] : (tensor<i32>) -> tensor<8xi32>
        %21 = arith.addi %19, %20 : tensor<8xi32>
        %cst_4 = arith.constant dense<44> : tensor<8xi32>
        %22 = arith.cmpi slt, %21, %cst_4 : tensor<8xi32>
        %23 = stablehlo.broadcast_in_dim %22, dims = [1] : (tensor<8xi1>) -> tensor<64x8xi1>
        %from_elements_5 = tensor.from_elements %cst_0 : tensor<f32>
        %24 = stablehlo.broadcast_in_dim %from_elements_5, dims = [] : (tensor<f32>) -> tensor<64x8xf32>
        %25 = arith.select %23, %6, %24 : tensor<64x8xi1>, tensor<64x8xf32>
        scf.yield %25 : tensor<64x8xf32>
      } else {
        scf.yield %6 : tensor<64x8xf32>
      }
      %cst_1 = arith.constant 0.000000e+00 : f32
      %c8_i32_2 = arith.constant 8 : i32
      %c44_i32_3 = arith.constant 44 : i32
      %13 = arith.divsi %c44_i32_3, %c8_i32_2 : i32
      %14 = arith.cmpi sge, %3, %13 : i32
      %15 = scf.if %14 -> (tensor<8x64xf32>) {
        %18 = arith.muli %3, %c8_i32_2 : i32
        %19 = stablehlo.iota dim = 0 : tensor<8xi32>
        %from_elements = tensor.from_elements %18 : tensor<i32>
        %20 = stablehlo.broadcast_in_dim %from_elements, dims = [] : (tensor<i32>) -> tensor<8xi32>
        %21 = arith.addi %19, %20 : tensor<8xi32>
        %cst_4 = arith.constant dense<44> : tensor<8xi32>
        %22 = arith.cmpi slt, %21, %cst_4 : tensor<8xi32>
        %23 = stablehlo.broadcast_in_dim %22, dims = [0] : (tensor<8xi1>) -> tensor<8x64xi1>
        %from_elements_5 = tensor.from_elements %cst_1 : tensor<f32>
        %24 = stablehlo.broadcast_in_dim %from_elements_5, dims = [] : (tensor<f32>) -> tensor<8x64xf32>
        %25 = arith.select %23, %9, %24 : tensor<8x64xi1>, tensor<8x64xf32>
        scf.yield %25 : tensor<8x64xf32>
      } else {
        scf.yield %9 : tensor<8x64xf32>
      }
      %16 = stablehlo.dot_general %12, %15, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT], algorithm = <lhs_precision_type = f32, rhs_precision_type = f32, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false> : (tensor<64x8xf32>, tensor<8x64xf32>) -> tensor<64x64xf32>
      %17 = arith.addf %arg5, %16 : tensor<64x64xf32>
      scf.yield %17 : tensor<64x64xf32>
    }
    %1 = xla.apply_indexing #indexing_map3(%arg3, %arg3)
    %2 = xla.apply_indexing #indexing_map4(%arg3, %arg3)
    xtile.insert %0 into %arg2[%1, %2] [64, 64] [1, 1] : tensor<64x64xf32> -> memref<100x192xf32>
    xtile.return
  }
}
