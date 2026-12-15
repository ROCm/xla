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
// C[128,192] = A[128,40] * B[40,192] + bias[192] with a 64x64 output tile
// and 8 of the contracted dimension per iteration, as --xla_dump_to writes it
// with --xla_dump_emitter_re=flydsl-fusion: the fusion that XLA makes of a
// product and the bias that is added to every row of it. The kernel loads
// the part of the bias that its tile of C has, the way it stores that tile,
// and adds it to the accumulator in its registers.

// RUN: xla-fly-opt %s -stablehlo-lower-to-arith \
// RUN:     -xtile-lower-to-fly="gfx_version=gfx950" \
// RUN: | FileCheck %s --implicit-check-not='xtile.' \
// RUN:     --implicit-check-not='stablehlo.' --implicit-check-not='tensor<'

// RUN: xla-fly-opt %s -stablehlo-lower-to-arith \
// RUN:     -xtile-lower-to-fly="gfx_version=gfx950" -xla-simplify-affine \
// RUN: | fly-opt --pass-pipeline='builtin.module(fly-canonicalize,fly-rocdl-expand-ops,fly-layout-lowering,fly-int-swizzle-simplify,canonicalize,fly-convert-atom-call-to-ssa-form,fly-promote-regmem-to-vectorssa,convert-fly-to-rocdl,canonicalize,gpu.module(convert-scf-to-cf,cse,convert-rocdl-math-ops,convert-gpu-to-rocdl{chipset=gfx950 index-bitwidth=0 runtime=HIP use-bare-ptr-memref-call-conv=true},fly-rocdl-cluster-attr),func.func(convert-scf-to-cf),convert-vector-to-llvm,gpu-to-llvm{use-bare-pointers-for-host=true use-bare-pointers-for-kernels=true},reconcile-unrealized-casts,fly-emit-gpu-binary)' \
// RUN: | FileCheck %s --check-prefix=BINARY

// The kernel takes the bias as its third buffer.
// CHECK: gpu.func @fusion(%{{.*}}: !fly.ptr<f32, global>, %{{.*}}: !fly.ptr<f32, global>, %[[BIAS:[a-z0-9_]+]]: !fly.ptr<f32, global>, %[[C:[a-z0-9_]+]]: !fly.ptr<f32, global>) kernel
// CHECK: %[[PID:.*]] = gpu.block_id x
// CHECK: %[[TID:.*]] = gpu.thread_id x
// CHECK: %[[TID32:.*]] = arith.index_cast %[[TID]] : index to i32
// CHECK: %[[THREAD:.*]] = fly.make_int_tuple(%[[TID32]])
// CHECK: %[[TILED_MMA:.*]] = fly.make_tiled_mma(
// CHECK: %[[STORE_ATOM:.*]] = fly.make_copy_atom {valBits = 32 : i32} : !fly.copy_atom<!fly.universal_copy<32>, 32>
// CHECK: %[[COPY_C:.*]] = fly.make_tiled_copy(%[[STORE_ATOM]], %{{.*}}, %{{.*}}) : ({{.*}}, !fly.tile<[32:1|64:1]>) ->
// CHECK: %[[C_REGS:.*]] = fly.mma.make_fragment(c, %[[TILED_MMA]],

// The product.
// CHECK: scf.for
// CHECK: }
// CHECK: fly.gemm(%{{.*}}, %[[C_REGS]], %{{.*}}, %{{.*}}, %[[C_REGS]])

// The 16 values of the accumulator that a thread holds.
// CHECK: %[[PRODUCT:.*]] = fly.memref.load_vec(%[[C_REGS]])

// The bias of this tile: 64 values from where the tile of C starts along N,
// as a 64x64 matrix whose elements are 0 apart along M and 1 apart along N,
// so that every row of it is the same 64 values.
// CHECK: %[[BIAS_INDEX:.*]] = arith.addi %{{.*}}, %{{.*}} : index
// CHECK: %[[BIAS_INDEX64:.*]] = arith.index_cast %[[BIAS_INDEX]] : index to i64
// CHECK: %[[BIAS_OFFSET:.*]] = fly.make_int_tuple(%[[BIAS_INDEX64]])
// CHECK: %[[BIAS_PTR:.*]] = fly.add_offset(%[[BIAS]], %[[BIAS_OFFSET]])
// CHECK: %[[BIAS_TILE:.*]] = fly.make_view(%[[BIAS_PTR]], %{{.*}}) : {{.*}} -> !fly.memref<f32, global, (64,64):(0,1)>

// A thread loads its share of it with the copy that stores the tile of C,
// into registers that are laid out like the ones of the accumulator.
// CHECK: %[[BIAS_REGS:.*]] = fly.mma.make_fragment(c, %[[TILED_MMA]], %[[BIAS_TILE]])
// CHECK: %[[BIAS_FROM:.*]] = fly.tiled_copy.partition_src(%[[COPY_C]], %[[BIAS_TILE]], %[[THREAD]])
// CHECK: %[[BIAS_TO:.*]] = fly.tiled_copy.retile(%[[COPY_C]], %[[BIAS_REGS]])
// CHECK: fly.copy(%[[STORE_ATOM]], %[[BIAS_FROM]], %[[BIAS_TO]])

// The sum goes to the registers of the accumulator, and from there to C.
// CHECK: %[[BIAS_VALUES:.*]] = fly.memref.load_vec(%[[BIAS_REGS]])
// CHECK: %[[SUM:.*]] = arith.addf %[[PRODUCT]], %[[BIAS_VALUES]] : vector<16xf32>
// CHECK: fly.memref.store_vec(%[[SUM]], %[[C_REGS]])
// CHECK: %[[C_FROM:.*]] = fly.tiled_copy.retile(%[[COPY_C]], %[[C_REGS]])
// CHECK: fly.copy(%[[STORE_ATOM]], %[[C_FROM]], %{{.*}})

// The order of the stores among the last matrix instructions, as for any
// kernel with an epilogue.
// CHECK: rocdl.sched.group.barrier mfma_wmma, 8, 0
// CHECK: rocdl.sched.group.barrier vmem_write, 4, 0
// CHECK: rocdl.sched.group.barrier vmem_write, 4, 0
// CHECK: gpu.return

// BINARY: gpu.binary @fly_kernels
// BINARY-SAME: chip = "gfx950"
// BINARY-SAME: #gpu.kernel_metadata<"fusion"
// BINARY-SAME: bin = "\7FELF
// BINARY-NOT: gpu.module @fly_kernels

#indexing_map = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid / 3) * 64), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 4]">
#indexing_map1 = #xla.indexing_map<"(pid, tid)[k_0] -> (k_0 * 8), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 4]">
#indexing_map2 = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid mod 3) * 64), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 4]">
#indexing_map3 = #xla.indexing_map<"(pid, tid) -> ((pid mod 3) * 64), domain: pid in [0, 5], tid in [0, 0]">
#indexing_map4 = #xla.indexing_map<"(pid, tid) -> ((pid / 3) * 64), domain: pid in [0, 5], tid in [0, 0]">
module {
  xtile.entry_func @fusion(%arg0: memref<128x40xf32>, %arg1: memref<40x192xf32>, %arg2: memref<192xf32>, %arg3: memref<128x192xf32>, %arg4: index {xla.range = [0 : index, 5 : index]}) {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
    %c0 = arith.constant 0 : index
    %c5 = arith.constant 5 : index
    %c1 = arith.constant 1 : index
    %0 = scf.for %arg5 = %c0 to %c5 step %c1 iter_args(%arg6 = %cst) -> (tensor<64x64xf32>) {
      %7 = arith.index_cast %arg5 : index to i32
      %8 = xla.apply_indexing #indexing_map(%arg4, %arg4)[%arg5]
      %9 = xla.apply_indexing #indexing_map1(%arg4, %arg4)[%arg5]
      %10 = xtile.extract %arg0[%8, %9] [64, 8] [1, 1] : memref<128x40xf32> -> tensor<64x8xf32>
      %11 = xla.apply_indexing #indexing_map1(%arg4, %arg4)[%arg5]
      %12 = xla.apply_indexing #indexing_map2(%arg4, %arg4)[%arg5]
      %13 = xtile.extract %arg1[%11, %12] [8, 64] [1, 1] : memref<40x192xf32> -> tensor<8x64xf32>
      %cst_0 = arith.constant 0.000000e+00 : f32
      %cst_1 = arith.constant 0.000000e+00 : f32
      %14 = stablehlo.dot_general %10, %13, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT], algorithm = <lhs_precision_type = f32, rhs_precision_type = f32, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false> : (tensor<64x8xf32>, tensor<8x64xf32>) -> tensor<64x64xf32>
      %15 = arith.addf %arg6, %14 : tensor<64x64xf32>
      scf.yield %15 : tensor<64x64xf32>
    }
    %1 = xla.apply_indexing #indexing_map3(%arg4, %arg4)
    %2 = xtile.extract %arg2[%1] [64] [1] : memref<192xf32> -> tensor<64xf32>
    %3 = stablehlo.broadcast_in_dim %2, dims = [1] : (tensor<64xf32>) -> tensor<64x64xf32>
    %4 = stablehlo.add %0, %3 : tensor<64x64xf32>
    %5 = xla.apply_indexing #indexing_map4(%arg4, %arg4)
    %6 = xla.apply_indexing #indexing_map3(%arg4, %arg4)
    xtile.insert %4 into %arg3[%5, %6] [64, 64] [1, 1] : tensor<64x64xf32> -> memref<128x192xf32>
    xtile.return
  }
}
