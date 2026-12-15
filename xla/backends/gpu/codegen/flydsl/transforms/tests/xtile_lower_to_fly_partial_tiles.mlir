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

// XTile functions that XLA emits for matrix products whose tiles do not
// divide the matrices, as `fusion_to_triton --xla_dump_to` writes them before
// any Triton pass, but for the names of the functions. Along the contracted
// dimension the kernel multiplies what is left after the whole tiles on its
// own, after its loop. Along M and N it moves the last tile back inside.

// RUN: xla-fly-opt %s -xtile-lower-to-fly="gfx_version=gfx950" \
// RUN:     -split-input-file \
// RUN: | FileCheck %s --implicit-check-not='xtile.' \
// RUN:     --implicit-check-not='stablehlo.' --implicit-check-not='tensor<'

// RUN: xla-fly-opt %s -xtile-lower-to-fly="gfx_version=gfx950" \
// RUN:     -xla-simplify-affine -split-input-file \
// RUN: | fly-opt -split-input-file --pass-pipeline='builtin.module(fly-canonicalize,fly-rocdl-expand-ops,fly-layout-lowering,fly-int-swizzle-simplify,canonicalize,fly-convert-atom-call-to-ssa-form,fly-promote-regmem-to-vectorssa,convert-fly-to-rocdl,canonicalize,gpu.module(convert-scf-to-cf,cse,convert-rocdl-math-ops,convert-gpu-to-rocdl{chipset=gfx950 index-bitwidth=0 runtime=HIP use-bare-ptr-memref-call-conv=true},fly-rocdl-cluster-attr),func.func(convert-scf-to-cf),convert-vector-to-llvm,gpu-to-llvm{use-bare-pointers-for-host=true use-bare-pointers-for-kernels=true},reconcile-unrealized-casts,fly-emit-gpu-binary)' \
// RUN: | FileCheck %s --check-prefix=BINARY

// Every one of them compiles to a binary.
// BINARY: #gpu.kernel_metadata<"k_44"
// BINARY-SAME: bin = "\7FELF
// BINARY: #gpu.kernel_metadata<"k_43"
// BINARY-SAME: bin = "\7FELF
// BINARY: #gpu.kernel_metadata<"n_192"
// BINARY-SAME: bin = "\7FELF

// C[100,192] = A[100,44] * B[44,192] with a 64x64 output tile and 8 of the
// contracted dimension per iteration. 44 is not a multiple of 8, so XLA's
// loop has a sixth step whose tiles stick out of A and of B, and masks them.
//
// The kernel's loop runs the five whole tiles: it loads the first before the
// loop, takes two steps per iteration, and multiplies the last after it.
// CHECK-LABEL: gpu.func @k_44(
// CHECK: %[[PID:.*]] = gpu.block_id x
// CHECK: %[[MMA_ATOM:.*]] = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.mfma<16x16x4, (f32, f32) -> f32>>
// CHECK: %[[C_REGS:.*]] = fly.mma.make_fragment(c,
// CHECK: %[[C0:.*]] = arith.constant 0 : index
// CHECK: %[[C2:.*]] = arith.constant 2 : index
// CHECK: %[[C4:.*]] = arith.constant 4 : index
// CHECK: scf.for %{{.*}} = %[[C0]] to %[[C4]] step %[[C2]] {
// CHECK: fly.gemm
// CHECK: fly.gemm
// CHECK: }
// CHECK: fly.gemm(%[[MMA_ATOM]], %[[C_REGS]], %{{[^)]*}}) :
//
// Then the 4 that are left, from where the sixth tile starts: one matrix
// instruction along K, with registers of its own for A and B. This is the
// multiplication that completes the accumulator, so it is the one that has
// the order which completes it bit by bit, not the last one of whole tiles.
// CHECK: %[[TAIL:.*]] = arith.constant 5 : index
// CHECK: xla.apply_indexing #{{.*}}(%[[PID]], %[[PID]]){{\[}}%[[TAIL]]{{\]}}
// CHECK: %[[TAIL_MMA:.*]] = fly.make_tiled_mma(%[[MMA_ATOM]],
// CHECK: %[[A_VIEW:.*]] = fly.make_view(%{{.*}}, %{{.*}}) : {{.*}} -> !fly.memref<f32, global, (64,4):(44,1)>
// CHECK: %[[A_TAIL:.*]] = fly.mma.make_fragment(a, %[[TAIL_MMA]], %[[A_VIEW]])
// CHECK: fly.make_view(%{{.*}}, %{{.*}}) : {{.*}} -> !fly.memref<f32, #fly_rocdl.buffer_desc, (64,4):(44,1)>
// CHECK: %[[A_TO:.*]] = fly.tiled_copy.retile(%{{.*}}, %[[A_TAIL]])
// All of it exists, so every thread loads.
// CHECK: fly.copy(%{{[^,]*}}, %{{[^,]*}}, %[[A_TO]]) :
// CHECK: %[[B_VIEW:.*]] = fly.make_view(%{{.*}}, %{{.*}}) : {{.*}} -> !fly.memref<f32, global, (64,4):(1,192)>
// CHECK: %[[B_TAIL:.*]] = fly.mma.make_fragment(b, %[[TAIL_MMA]], %[[B_VIEW]])
// CHECK: %[[B_TO:.*]] = fly.tiled_copy.retile(%{{.*}}, %[[B_TAIL]])
// CHECK: fly.copy(%{{[^,]*}}, %{{[^,]*}}, %[[B_TO]]) :
// CHECK: %[[LAST_ORDER:.*]] = fly.static : !fly.layout<(2,1,1,2):(2,4,4,1)>
// CHECK: fly.gemm(%[[MMA_ATOM]], %[[C_REGS]], %[[A_TAIL]], %[[B_TAIL]], %[[C_REGS]]) traversalLayout = %[[LAST_ORDER]]
// CHECK-NOT: fly.gemm
// CHECK: gpu.return

#indexing_map = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid mod 2) * 64), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 5]">
#indexing_map1 = #xla.indexing_map<"(pid, tid)[k_0] -> (k_0 * 8), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 5]">
#indexing_map2 = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid / 2) * 64), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 5]">
#indexing_map3 = #xla.indexing_map<"(pid, tid) -> ((pid mod 2) * 64), domain: pid in [0, 5], tid in [0, 0]">
#indexing_map4 = #xla.indexing_map<"(pid, tid) -> ((pid / 2) * 64), domain: pid in [0, 5], tid in [0, 0]">
module {
  xtile.entry_func @k_44(%arg0: memref<100x44xf32>, %arg1: memref<44x192xf32>, %arg2: memref<100x192xf32>, %arg3: index {xla.range = [0 : index, 5 : index]}) {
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

// The same product with a contracted dimension of 43, which leaves 3: less
// than the 4 that a matrix instruction takes. The registers of the tail start
// at zero, and a thread loads only if the place along K that it holds is one
// of the 3 that exist.
// CHECK-LABEL: gpu.func @k_43(
// CHECK: %[[TID:.*]] = gpu.thread_id x
// CHECK: %[[TID32:.*]] = arith.index_cast %[[TID]] : index to i32
// CHECK: %[[MMA_ATOM:.*]] = fly.make_mma_atom
// CHECK: %[[C_REGS:.*]] = fly.mma.make_fragment(c,
// CHECK: scf.for
// CHECK: }
// CHECK: fly.gemm(%[[MMA_ATOM]], %[[C_REGS]],
// CHECK: %[[TAIL_MMA:.*]] = fly.make_tiled_mma(%[[MMA_ATOM]],
//
// A: the tile is 64 x 4, with the 64 rows first, so a thread that holds
// element e of it holds the place e / 64 along K. A wave has half of the
// rows, which is why a thread's index is divided by 32.
// CHECK: %[[A_TAIL:.*]] = fly.mma.make_fragment(a, %[[TAIL_MMA]],
// CHECK: %[[A_ZERO:.*]] = arith.constant dense<0.000000e+00> : vector<2xf32>
// CHECK: fly.memref.store_vec(%[[A_ZERO]], %[[A_TAIL]])
// CHECK: %[[A_FIRST_VALUE:.*]] = fly.make_int_tuple(%[[TID32]]) : (i32) -> !fly.int_tuple<(?,0)>
// CHECK: %[[A_ELEMENT_TUPLE:.*]] = fly.crd2idx(%[[A_FIRST_VALUE]], %{{.*}})
// CHECK: %[[A_ELEMENT:.*]] = fly.get_scalar(%[[A_ELEMENT_TUPLE]])
// CHECK: %[[A_ROWS:.*]] = arith.constant 32 : i32
// CHECK: %[[A_PLACE:.*]] = arith.divui %[[A_ELEMENT]], %[[A_ROWS]] : i32
// CHECK: %[[A_VALID:.*]] = arith.constant 3 : i32
// CHECK: %[[A_EXISTS:.*]] = arith.cmpi ult, %[[A_PLACE]], %[[A_VALID]] : i32
// CHECK: %[[A_TO:.*]] = fly.tiled_copy.retile(%{{.*}}, %[[A_TAIL]])
// CHECK: %[[A_ONLY_IF:.*]] = fly.make_fragment_like(%[[A_TO]], i1)
// CHECK: %[[A_EVERY:.*]] = vector.broadcast %[[A_EXISTS]] : i1 to vector<2xi1>
// CHECK: fly.memref.store_vec(%[[A_EVERY]], %[[A_ONLY_IF]])
// One value per load, so that a load is of one place along K.
// CHECK: fly.copy(%{{[^,]*}}, %{{[^,]*}}, %[[A_TO]], %[[A_ONLY_IF]]) : (!fly.copy_atom<!fly_rocdl.cdna3.buffer_copy<32>, 32>,
//
// B likewise. A thread holds B for two instructions along N.
// CHECK: %[[B_TAIL:.*]] = fly.mma.make_fragment(b, %[[TAIL_MMA]],
// CHECK: %[[B_ZERO:.*]] = arith.constant dense<0.000000e+00> : vector<2xf32>
// CHECK: fly.memref.store_vec(%[[B_ZERO]], %[[B_TAIL]])
// CHECK: %[[B_ELEMENT:.*]] = fly.get_scalar(
// CHECK: %[[B_ROWS:.*]] = arith.constant 64 : i32
// CHECK: %[[B_PLACE:.*]] = arith.divui %[[B_ELEMENT]], %[[B_ROWS]] : i32
// CHECK: %[[B_VALID:.*]] = arith.constant 3 : i32
// CHECK: %[[B_EXISTS:.*]] = arith.cmpi ult, %[[B_PLACE]], %[[B_VALID]] : i32
// CHECK: %[[B_TO:.*]] = fly.tiled_copy.retile(%{{.*}}, %[[B_TAIL]])
// CHECK: %[[B_ONLY_IF:.*]] = fly.make_fragment_like(%[[B_TO]], i1)
// CHECK: fly.copy(%{{[^,]*}}, %{{[^,]*}}, %[[B_TO]], %[[B_ONLY_IF]]) : (!fly.copy_atom<!fly_rocdl.cdna3.buffer_copy<32>, 32>,
// CHECK: fly.gemm(%[[MMA_ATOM]], %[[C_REGS]], %[[A_TAIL]], %[[B_TAIL]], %[[C_REGS]])
// CHECK-NOT: fly.gemm
// CHECK: gpu.return

#indexing_map = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid mod 2) * 64), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 5]">
#indexing_map1 = #xla.indexing_map<"(pid, tid)[k_0] -> (k_0 * 8), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 5]">
#indexing_map2 = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid / 2) * 64), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 5]">
#indexing_map3 = #xla.indexing_map<"(pid, tid) -> ((pid mod 2) * 64), domain: pid in [0, 5], tid in [0, 0]">
#indexing_map4 = #xla.indexing_map<"(pid, tid) -> ((pid / 2) * 64), domain: pid in [0, 5], tid in [0, 0]">
module {
  xtile.entry_func @k_43(%arg0: memref<100x43xf32>, %arg1: memref<43x192xf32>, %arg2: memref<100x192xf32>, %arg3: index {xla.range = [0 : index, 5 : index]}) {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
    %c0 = arith.constant 0 : index
    %c6 = arith.constant 6 : index
    %c1 = arith.constant 1 : index
    %0 = scf.for %arg4 = %c0 to %c6 step %c1 iter_args(%arg5 = %cst) -> (tensor<64x64xf32>) {
      %3 = arith.index_cast %arg4 : index to i32
      %4 = xla.apply_indexing #indexing_map(%arg3, %arg3)[%arg4]
      %5 = xla.apply_indexing #indexing_map1(%arg3, %arg3)[%arg4]
      %6 = xtile.extract %arg0[%4, %5] [64, 8] [1, 1] : memref<100x43xf32> -> tensor<64x8xf32>
      %7 = xla.apply_indexing #indexing_map1(%arg3, %arg3)[%arg4]
      %8 = xla.apply_indexing #indexing_map2(%arg3, %arg3)[%arg4]
      %9 = xtile.extract %arg1[%7, %8] [8, 64] [1, 1] : memref<43x192xf32> -> tensor<8x64xf32>
      %cst_0 = arith.constant 0.000000e+00 : f32
      %c8_i32 = arith.constant 8 : i32
      %c43_i32 = arith.constant 43 : i32
      %10 = arith.divsi %c43_i32, %c8_i32 : i32
      %11 = arith.cmpi sge, %3, %10 : i32
      %12 = scf.if %11 -> (tensor<64x8xf32>) {
        %18 = arith.muli %3, %c8_i32 : i32
        %19 = stablehlo.iota dim = 0 : tensor<8xi32>
        %from_elements = tensor.from_elements %18 : tensor<i32>
        %20 = stablehlo.broadcast_in_dim %from_elements, dims = [] : (tensor<i32>) -> tensor<8xi32>
        %21 = arith.addi %19, %20 : tensor<8xi32>
        %cst_4 = arith.constant dense<43> : tensor<8xi32>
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
      %c43_i32_3 = arith.constant 43 : i32
      %13 = arith.divsi %c43_i32_3, %c8_i32_2 : i32
      %14 = arith.cmpi sge, %3, %13 : i32
      %15 = scf.if %14 -> (tensor<8x64xf32>) {
        %18 = arith.muli %3, %c8_i32_2 : i32
        %19 = stablehlo.iota dim = 0 : tensor<8xi32>
        %from_elements = tensor.from_elements %18 : tensor<i32>
        %20 = stablehlo.broadcast_in_dim %from_elements, dims = [] : (tensor<i32>) -> tensor<8xi32>
        %21 = arith.addi %19, %20 : tensor<8xi32>
        %cst_4 = arith.constant dense<43> : tensor<8xi32>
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

// C[128,192] = transpose(A[40,128]) * transpose(B[192,40]) with a 32x96
// output tile, which XLA pads to 32x128. 192 is not a multiple of 128, so the
// second tile along N reaches past the end of the rhs and of the output, and
// nothing in the function says so but the offsets.
//
// The kernel moves that tile back so that it ends where the matrices end: a
// tile of 128 starts no later than at 64. It does so with the tile of B in
// every load and with the tile of C, by the same amount.
// CHECK-LABEL: gpu.func @n_192(
// CHECK-SAME: known_grid_size = array<i32: 8, 1, 1>
// CHECK: %[[PID:.*]] = gpu.block_id x
// CHECK: fly.make_view(%{{.*}}, %{{.*}}) : {{.*}} -> !fly.memref<f32, global, (128,4):(40,1)>
// CHECK: %[[C_REGS:.*]] = fly.mma.make_fragment(c,
// CHECK: %[[B_N:.*]] = xla.apply_indexing #indexing_map2(%[[PID]], %[[PID]])
// CHECK: %[[B_LAST:.*]] = arith.constant 64 : index
// CHECK: arith.minsi %[[B_N]], %[[B_LAST]] : index
// CHECK: scf.for
// CHECK: arith.minsi
// CHECK: fly.gemm
// CHECK: }
// CHECK: %[[C_N:.*]] = xla.apply_indexing #indexing_map4(%[[PID]], %[[PID]])
// CHECK: %[[C_LAST:.*]] = arith.constant 64 : index
// CHECK: %[[C_START:.*]] = arith.minsi %[[C_N]], %[[C_LAST]] : index
// CHECK: fly.make_view(%{{.*}}, %{{.*}}) : {{.*}} -> !fly.memref<f32, global, (32,128):(192,1)>
// CHECK: gpu.return

#indexing_map = #xla.indexing_map<"(pid, tid)[k_0] -> (k_0 * 4), domain: pid in [0, 7], tid in [0, 0], k_0 in [0, 9]">
#indexing_map1 = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid mod 4) * 32), domain: pid in [0, 7], tid in [0, 0], k_0 in [0, 9]">
#indexing_map2 = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid / 4) * 128), domain: pid in [0, 7], tid in [0, 0], k_0 in [0, 9]">
#indexing_map3 = #xla.indexing_map<"(pid, tid) -> ((pid mod 4) * 32), domain: pid in [0, 7], tid in [0, 0]">
#indexing_map4 = #xla.indexing_map<"(pid, tid) -> ((pid / 4) * 128), domain: pid in [0, 7], tid in [0, 0]">
module {
  xtile.entry_func @n_192(%arg0: memref<40x128xf32>, %arg1: memref<192x40xf32>, %arg2: memref<128x192xf32>, %arg3: index {xla.range = [0 : index, 7 : index]}) {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x128xf32>
    %c0 = arith.constant 0 : index
    %c10 = arith.constant 10 : index
    %c1 = arith.constant 1 : index
    %0 = scf.for %arg4 = %c0 to %c10 step %c1 iter_args(%arg5 = %cst) -> (tensor<32x128xf32>) {
      %3 = arith.index_cast %arg4 : index to i32
      %4 = xla.apply_indexing #indexing_map(%arg3, %arg3)[%arg4]
      %5 = xla.apply_indexing #indexing_map1(%arg3, %arg3)[%arg4]
      %6 = xtile.extract %arg0[%4, %5] [4, 32] [1, 1] : memref<40x128xf32> -> tensor<4x32xf32>
      %7 = xla.apply_indexing #indexing_map2(%arg3, %arg3)[%arg4]
      %8 = xla.apply_indexing #indexing_map(%arg3, %arg3)[%arg4]
      %9 = xtile.extract %arg1[%7, %8] [128, 4] [1, 1] : memref<192x40xf32> -> tensor<128x4xf32>
      %cst_0 = arith.constant 0.000000e+00 : f32
      %cst_1 = arith.constant 0.000000e+00 : f32
      %10 = stablehlo.dot_general %6, %9, contracting_dims = [0] x [1], precision = [DEFAULT, DEFAULT], algorithm = <lhs_precision_type = f32, rhs_precision_type = f32, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false> : (tensor<4x32xf32>, tensor<128x4xf32>) -> tensor<32x128xf32>
      %11 = arith.addf %arg5, %10 : tensor<32x128xf32>
      scf.yield %11 : tensor<32x128xf32>
    }
    %1 = xla.apply_indexing #indexing_map3(%arg3, %arg3)
    %2 = xla.apply_indexing #indexing_map4(%arg3, %arg3)
    xtile.insert %0 into %arg2[%1, %2] [32, 128] [1, 1] : tensor<32x128xf32> -> memref<128x192xf32>
    xtile.return
  }
}
