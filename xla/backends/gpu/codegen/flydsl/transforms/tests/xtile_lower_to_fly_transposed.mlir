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

// The XTile function that XLA emits for
// C[128,192] = transpose(A[40,128]) * transpose(B[192,40]) with a 32x64
// output tile and 4 of the contracted dimension per iteration: the lhs
// contracts its dimension 0 and the rhs its dimension 1, and the tile is the
// smallest that the matrix instructions of a block cover along M and K.

// RUN: xla-fly-opt %s -xtile-lower-to-fly="gfx_version=gfx950" \
// RUN: | FileCheck %s --implicit-check-not='xtile.' \
// RUN:     --implicit-check-not='stablehlo.' --implicit-check-not='tensor<'

// RUN: xla-fly-opt %s -xtile-lower-to-fly="gfx_version=gfx950" \
// RUN:     -xla-simplify-affine \
// RUN: | FileCheck %s --check-prefix=AFFINE \
// RUN:     --implicit-check-not='xla.apply_indexing' \
// RUN:     --implicit-check-not='affine.apply'

// RUN: xla-fly-opt %s -xtile-lower-to-fly="gfx_version=gfx950" \
// RUN:     -xla-simplify-affine \
// RUN: | fly-opt --pass-pipeline='builtin.module(fly-canonicalize,fly-rocdl-expand-ops,fly-layout-lowering,fly-int-swizzle-simplify,canonicalize,fly-convert-atom-call-to-ssa-form,fly-promote-regmem-to-vectorssa,convert-fly-to-rocdl,canonicalize,gpu.module(convert-scf-to-cf,cse,convert-rocdl-math-ops,convert-gpu-to-rocdl{chipset=gfx950 index-bitwidth=0 runtime=HIP use-bare-ptr-memref-call-conv=true},fly-rocdl-cluster-attr),func.func(convert-scf-to-cf),convert-vector-to-llvm,gpu-to-llvm{use-bare-pointers-for-host=true use-bare-pointers-for-kernels=true},reconcile-unrealized-casts,fly-emit-gpu-binary)' \
// RUN: | FileCheck %s --check-prefix=BINARY

// One block per 32x64 tile of C.
// CHECK: gpu.func @triton_fn(%[[A:[a-z0-9_]+]]: !fly.ptr<f32, global>, %[[B:[a-z0-9_]+]]: !fly.ptr<f32, global>, %[[C:[a-z0-9_]+]]: !fly.ptr<f32, global>) kernel
// CHECK-SAME: known_block_size = array<i32: 256, 1, 1>
// CHECK-SAME: known_grid_size = array<i32: 12, 1, 1>

// A tile of A is still (M, K) and a tile of B still (N, K): M is the second
// dimension of the lhs buffer, so it has stride 1 there and K the stride 128;
// N is the first dimension of the rhs buffer, so it has stride 40.
// CHECK: %[[A_FIRST:.*]] = fly.make_view(%[[A]], %{{.*}}) : {{.*}} -> !fly.memref<f32, global, (32,4):(1,128)>
// CHECK: fly.mma.make_fragment(a, %{{.*}}, %[[A_FIRST]])
// CHECK: %[[B_FIRST:.*]] = fly.make_view(%[[B]], %{{.*}}) : {{.*}} -> !fly.memref<f32, global, (64,4):(40,1)>
// CHECK: fly.mma.make_fragment(b, %{{.*}}, %[[B_FIRST]])
// CHECK: %[[C_FIRST:.*]] = fly.make_view(%[[C]], %{{.*}}) : {{.*}} -> !fly.memref<f32, global, (32,64):(192,1)>
// CHECK: %[[C_REGS:.*]] = fly.mma.make_fragment(c, %{{.*}}, %[[C_FIRST]])

// 32*64 elements over 256 threads are 8 per thread.
// CHECK: %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : vector<8xf32>
// CHECK: fly.memref.store_vec(%[[ZERO]], %[[C_REGS]])

// The tiles are loaded through the buffer descriptors of A and B, with the
// same strides.
// CHECK: scf.for
// CHECK: fly.make_view(%{{.*}}, %{{.*}}) : {{.*}} -> !fly.memref<f32, #fly_rocdl.buffer_desc, (32,4):(1,128)>
// CHECK: fly.make_view(%{{.*}}, %{{.*}}) : {{.*}} -> !fly.memref<f32, #fly_rocdl.buffer_desc, (64,4):(40,1)>
// CHECK: fly.gemm
// CHECK: }
// CHECK: %[[C_PTR:.*]] = fly.add_offset(%[[C]], %{{.*}})
// CHECK: fly.make_view(%[[C_PTR]], %{{.*}}) : {{.*}} -> !fly.memref<f32, global, (32,64):(192,1)>
// CHECK: gpu.return

// Block `pid` computes the tile `pid mod 4` along M and `pid / 4` along N.
// AFFINE: gpu.func @triton_fn(%[[A:[a-z0-9_]+]]: !fly.ptr<f32, global>, %[[B:[a-z0-9_]+]]: !fly.ptr<f32, global>, %[[C:[a-z0-9_]+]]: !fly.ptr<f32, global>) kernel
// AFFINE-DAG: %[[C4:.*]] = arith.constant 4 : index
// AFFINE-DAG: %[[C32:.*]] = arith.constant 32 : index
// AFFINE-DAG: %[[C40:.*]] = arith.constant 40 : index
// AFFINE-DAG: %[[C64:.*]] = arith.constant 64 : index
// AFFINE-DAG: %[[C128:.*]] = arith.constant 128 : index
// AFFINE-DAG: %[[C192:.*]] = arith.constant 192 : index
// AFFINE: %[[PID:.*]] = gpu.block_id x
// AFFINE: scf.for %[[K:.*]] = %{{.*}} to %{{.*}} step %{{.*}} {
// The loop loads the tiles of the step after the one that it multiplies.
// AFFINE: %[[STEP:.*]] = arith.addi %[[K]], %{{.*}}
// A[step * 4, (pid mod 4) * 32]
// AFFINE: %[[A_ROW:.*]] = arith.muli %[[STEP]], %[[C4]]
// AFFINE: %[[M_TILE:.*]] = arith.remui %[[PID]], %[[C4]]
// AFFINE: %[[A_COLUMN:.*]] = arith.muli %[[M_TILE]], %[[C32]]
// AFFINE: %[[A_ROW_START:.*]] = arith.muli %[[A_ROW]], %[[C128]]
// AFFINE: %[[A_INDEX:.*]] = arith.addi %[[A_ROW_START]], %[[A_COLUMN]]
// AFFINE: %[[A_INDEX32:.*]] = arith.index_cast %[[A_INDEX]] : index to i32
// AFFINE: fly.atom.set_value(%{{.*}}, "soffset", %[[A_INDEX32]])
// B[(pid / 4) * 64, step * 4]
// AFFINE: %[[N_TILE:.*]] = arith.divui %[[PID]], %[[C4]]
// AFFINE: %[[B_ROW:.*]] = arith.muli %[[N_TILE]], %[[C64]]
// AFFINE: %[[B_COLUMN:.*]] = arith.muli %[[STEP]], %[[C4]]
// AFFINE: %[[B_ROW_START:.*]] = arith.muli %[[B_ROW]], %[[C40]]
// AFFINE: %[[B_INDEX:.*]] = arith.addi %[[B_ROW_START]], %[[B_COLUMN]]
// AFFINE: %[[B_INDEX32:.*]] = arith.index_cast %[[B_INDEX]] : index to i32
// AFFINE: fly.atom.set_value(%{{.*}}, "soffset", %[[B_INDEX32]])
// AFFINE: fly.gemm
// AFFINE: }
// The loop takes the first eight steps of the ten. The last two follow it.
// AFFINE: fly.gemm
// AFFINE: fly.gemm
// C[(pid mod 4) * 32, (pid / 4) * 64]
// AFFINE: %[[C_M_TILE:.*]] = arith.remui %[[PID]], %[[C4]]
// AFFINE: %[[C_ROW:.*]] = arith.muli %[[C_M_TILE]], %[[C32]]
// AFFINE: %[[C_N_TILE:.*]] = arith.divui %[[PID]], %[[C4]]
// AFFINE: %[[C_COLUMN:.*]] = arith.muli %[[C_N_TILE]], %[[C64]]
// AFFINE: %[[C_ROW_START:.*]] = arith.muli %[[C_ROW]], %[[C192]]
// AFFINE: %[[C_INDEX:.*]] = arith.addi %[[C_ROW_START]], %[[C_COLUMN]]
// AFFINE: %[[C_INDEX64:.*]] = arith.index_cast %[[C_INDEX]] : index to i64
// AFFINE: %[[C_OFFSET:.*]] = fly.make_int_tuple(%[[C_INDEX64]])
// AFFINE: fly.add_offset(%[[C]], %[[C_OFFSET]])

// BINARY: gpu.binary @fly_kernels
// BINARY-SAME: chip = "gfx950"
// BINARY-SAME: #gpu.kernel_metadata<"triton_fn"
// BINARY-SAME: bin = "\7FELF
// BINARY-NOT: gpu.module @fly_kernels

#indexing_map = #xla.indexing_map<"(pid, tid)[k_0] -> (k_0 * 4), domain: pid in [0, 11], tid in [0, 0], k_0 in [0, 9]">
#indexing_map1 = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid mod 4) * 32), domain: pid in [0, 11], tid in [0, 0], k_0 in [0, 9]">
#indexing_map2 = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid / 4) * 64), domain: pid in [0, 11], tid in [0, 0], k_0 in [0, 9]">
#indexing_map3 = #xla.indexing_map<"(pid, tid) -> ((pid mod 4) * 32), domain: pid in [0, 11], tid in [0, 0]">
#indexing_map4 = #xla.indexing_map<"(pid, tid) -> ((pid / 4) * 64), domain: pid in [0, 11], tid in [0, 0]">
module {
  xtile.entry_func @triton_fn(%arg0: memref<40x128xf32>, %arg1: memref<192x40xf32>, %arg2: memref<128x192xf32>, %arg3: index {xla.range = [0 : index, 11 : index]}) {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x64xf32>
    %c0 = arith.constant 0 : index
    %c10 = arith.constant 10 : index
    %c1 = arith.constant 1 : index
    %0 = scf.for %arg4 = %c0 to %c10 step %c1 iter_args(%arg5 = %cst) -> (tensor<32x64xf32>) {
      %3 = arith.index_cast %arg4 : index to i32
      %4 = xla.apply_indexing #indexing_map(%arg3, %arg3)[%arg4]
      %5 = xla.apply_indexing #indexing_map1(%arg3, %arg3)[%arg4]
      %6 = xtile.extract %arg0[%4, %5] [4, 32] [1, 1] : memref<40x128xf32> -> tensor<4x32xf32>
      %7 = xla.apply_indexing #indexing_map2(%arg3, %arg3)[%arg4]
      %8 = xla.apply_indexing #indexing_map(%arg3, %arg3)[%arg4]
      %9 = xtile.extract %arg1[%7, %8] [64, 4] [1, 1] : memref<192x40xf32> -> tensor<64x4xf32>
      %cst_0 = arith.constant 0.000000e+00 : f32
      %cst_1 = arith.constant 0.000000e+00 : f32
      %10 = stablehlo.dot_general %6, %9, contracting_dims = [0] x [1], precision = [DEFAULT, DEFAULT], algorithm = <lhs_precision_type = f32, rhs_precision_type = f32, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false> : (tensor<4x32xf32>, tensor<64x4xf32>) -> tensor<32x64xf32>
      %11 = arith.addf %arg5, %10 : tensor<32x64xf32>
      scf.yield %11 : tensor<32x64xf32>
    }
    %1 = xla.apply_indexing #indexing_map3(%arg3, %arg3)
    %2 = xla.apply_indexing #indexing_map4(%arg3, %arg3)
    xtile.insert %0 into %arg2[%1, %2] [32, 64] [1, 1] : tensor<32x64xf32> -> memref<128x192xf32>
    xtile.return
  }
}
