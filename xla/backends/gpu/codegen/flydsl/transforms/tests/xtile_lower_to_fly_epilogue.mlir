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
// C[128,192] = max(A[128,40] * B[40,192], 0) with a 64x64 output tile and 8
// of the contracted dimension per iteration, as --xla_dump_to writes it with
// --xla_dump_emitter_re=flydsl-fusion: the fusion that XLA makes of a product
// and the ReLU after it. The kernel applies the ReLU to the accumulator, in
// its registers, before it stores the tile.
//
// The passes are the ones of CreateXTileToFlyPipeline(): the ReLU arrives as
// a stablehlo operation and reaches the lowering as an arith operation.

// RUN: xla-fly-opt %s -stablehlo-lower-to-arith \
// RUN:     -xtile-lower-to-fly="gfx_version=gfx950" \
// RUN: | FileCheck %s --implicit-check-not='xtile.' \
// RUN:     --implicit-check-not='stablehlo.' --implicit-check-not='tensor<'

// RUN: xla-fly-opt %s -stablehlo-lower-to-arith \
// RUN:     -xtile-lower-to-fly="gfx_version=gfx950" -xla-simplify-affine \
// RUN: | fly-opt --pass-pipeline='builtin.module(fly-canonicalize,fly-rocdl-expand-ops,fly-layout-lowering,fly-int-swizzle-simplify,canonicalize,fly-convert-atom-call-to-ssa-form,fly-promote-regmem-to-vectorssa,convert-fly-to-rocdl,canonicalize,gpu.module(convert-scf-to-cf,cse,convert-rocdl-math-ops,convert-gpu-to-rocdl{chipset=gfx950 index-bitwidth=0 runtime=HIP use-bare-ptr-memref-call-conv=true},fly-rocdl-cluster-attr),func.func(convert-scf-to-cf),convert-vector-to-llvm,gpu-to-llvm{use-bare-pointers-for-host=true use-bare-pointers-for-kernels=true},reconcile-unrealized-casts,fly-emit-gpu-binary)' \
// RUN: | FileCheck %s --check-prefix=BINARY

// Without the pass that runs before it, the lowering refuses the function: it
// takes arith operations.
// RUN: not xla-fly-opt %s -xtile-lower-to-fly="gfx_version=gfx950" 2>&1 \
// RUN: | FileCheck %s --check-prefix=STABLEHLO

// CHECK: gpu.func @fusion(%{{.*}}: !fly.ptr<f32, global>, %{{.*}}: !fly.ptr<f32, global>, %[[C:[a-z0-9_]+]]: !fly.ptr<f32, global>) kernel
// CHECK: %[[C_REGS:.*]] = fly.mma.make_fragment(c,

// The product, as for a function without the ReLU.
// CHECK: scf.for
// CHECK: fly.gemm(%{{.*}}, %[[C_REGS]], %{{.*}}, %{{.*}}, %[[C_REGS]])
// CHECK: }
// CHECK: fly.gemm(%{{.*}}, %[[C_REGS]], %{{.*}}, %{{.*}}, %[[C_REGS]]) traversalLayout =

// The epilogue: the 16 values of the accumulator that a thread holds, the
// zeros that the function compares them with, and the maximum of the two,
// which the registers of the accumulator then hold.
// CHECK: %[[PRODUCT:.*]] = fly.memref.load_vec(%[[C_REGS]])
// CHECK: %[[ZEROS:.*]] = arith.constant dense<0.000000e+00> : vector<16xf32>
// CHECK: %[[RELU:.*]] = arith.maximumf %[[PRODUCT]], %[[ZEROS]] : vector<16xf32>
// CHECK: fly.memref.store_vec(%[[RELU]], %[[C_REGS]])

// The store of the tile, as for a function without the ReLU.
// CHECK: %[[C_TILE:.*]] = fly.make_view(%{{.*}}, %{{.*}}) : {{.*}} -> !fly.memref<f32, global, (64,64):(192,1)>
// CHECK: %[[C_FROM:.*]] = fly.tiled_copy.retile(%{{.*}}, %[[C_REGS]])
// CHECK: %[[C_TO:.*]] = fly.tiled_copy.partition_dst(%{{.*}}, %[[C_TILE]], %{{.*}})
// CHECK: fly.copy(%{{.*}}, %[[C_FROM]], %[[C_TO]])

// With an epilogue the kernel tells the compiler's scheduler where the stores
// go among the matrix instructions of the last multiplication, group by
// group. A thread has two groups here, of four matrix instructions and four
// stores each. The stores of a group lag four matrix instructions behind it,
// which is all of the second group in a kernel this small: eight matrix
// instructions, then the stores of the first group and of the second.
// CHECK: rocdl.sched.group.barrier mfma_wmma, 8, 0
// CHECK: rocdl.sched.group.barrier vmem_write, 4, 0
// CHECK: rocdl.sched.group.barrier vmem_write, 4, 0
// CHECK: gpu.return

// BINARY: gpu.binary @fly_kernels
// BINARY-SAME: chip = "gfx950"
// BINARY-SAME: #gpu.kernel_metadata<"fusion"
// BINARY-SAME: bin = "\7FELF
// BINARY-NOT: gpu.module @fly_kernels

// STABLEHLO: 'stablehlo.maximum' op is not supported here

#indexing_map = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid / 3) * 64), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 4]">
#indexing_map1 = #xla.indexing_map<"(pid, tid)[k_0] -> (k_0 * 8), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 4]">
#indexing_map2 = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid mod 3) * 64), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 4]">
#indexing_map3 = #xla.indexing_map<"(pid, tid) -> ((pid / 3) * 64), domain: pid in [0, 5], tid in [0, 0]">
#indexing_map4 = #xla.indexing_map<"(pid, tid) -> ((pid mod 3) * 64), domain: pid in [0, 5], tid in [0, 0]">
module {
  xtile.entry_func @fusion(%arg0: memref<128x40xf32>, %arg1: memref<40x192xf32>, %arg2: memref<128x192xf32>, %arg3: index {xla.range = [0 : index, 5 : index]}) {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
    %c0 = arith.constant 0 : index
    %c5 = arith.constant 5 : index
    %c1 = arith.constant 1 : index
    %0 = scf.for %arg4 = %c0 to %c5 step %c1 iter_args(%arg5 = %cst) -> (tensor<64x64xf32>) {
      %5 = arith.index_cast %arg4 : index to i32
      %6 = xla.apply_indexing #indexing_map(%arg3, %arg3)[%arg4]
      %7 = xla.apply_indexing #indexing_map1(%arg3, %arg3)[%arg4]
      %8 = xtile.extract %arg0[%6, %7] [64, 8] [1, 1] : memref<128x40xf32> -> tensor<64x8xf32>
      %9 = xla.apply_indexing #indexing_map1(%arg3, %arg3)[%arg4]
      %10 = xla.apply_indexing #indexing_map2(%arg3, %arg3)[%arg4]
      %11 = xtile.extract %arg1[%9, %10] [8, 64] [1, 1] : memref<40x192xf32> -> tensor<8x64xf32>
      %cst_1 = arith.constant 0.000000e+00 : f32
      %cst_2 = arith.constant 0.000000e+00 : f32
      %12 = stablehlo.dot_general %8, %11, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT], algorithm = <lhs_precision_type = f32, rhs_precision_type = f32, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false> : (tensor<64x8xf32>, tensor<8x64xf32>) -> tensor<64x64xf32>
      %13 = arith.addf %arg5, %12 : tensor<64x64xf32>
      scf.yield %13 : tensor<64x64xf32>
    }
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<f32>
    %1 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<64x64xf32>
    %2 = stablehlo.maximum %0, %1 : tensor<64x64xf32>
    %3 = xla.apply_indexing #indexing_map3(%arg3, %arg3)
    %4 = xla.apply_indexing #indexing_map4(%arg3, %arg3)
    xtile.insert %2 into %arg2[%3, %4] [64, 64] [1, 1] : tensor<64x64xf32> -> memref<128x192xf32>
    xtile.return
  }
}
