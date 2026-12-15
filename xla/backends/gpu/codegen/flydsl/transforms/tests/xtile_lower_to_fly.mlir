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

// The XTile function that XLA emits for C[128,192] = A[128,40] * B[40,192]
// with a 64x64 output tile and 8 of the contracted dimension per iteration,
// as `fusion_to_triton --xla_dump_to` writes it before any Triton pass. It
// becomes a FlyDSL kernel, and that kernel goes through FlyDSL's pass
// pipeline to an AMD GPU binary. Nothing is launched.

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
// RUN: | fly-opt --pass-pipeline='builtin.module(fly-canonicalize,fly-rocdl-expand-ops,fly-layout-lowering,fly-int-swizzle-simplify,canonicalize,fly-convert-atom-call-to-ssa-form,fly-promote-regmem-to-vectorssa,convert-fly-to-rocdl,canonicalize,gpu.module(convert-scf-to-cf,cse,convert-rocdl-math-ops,convert-gpu-to-rocdl{chipset=gfx950 index-bitwidth=0 runtime=HIP use-bare-ptr-memref-call-conv=true},fly-rocdl-cluster-attr))' \
// RUN: | FileCheck %s --check-prefix=ROCDL --implicit-check-not='fly.'

// RUN: xla-fly-opt %s -xtile-lower-to-fly="gfx_version=gfx950" \
// RUN:     -xla-simplify-affine \
// RUN: | fly-opt --pass-pipeline='builtin.module(fly-canonicalize,fly-rocdl-expand-ops,fly-layout-lowering,fly-int-swizzle-simplify,canonicalize,fly-convert-atom-call-to-ssa-form,fly-promote-regmem-to-vectorssa,convert-fly-to-rocdl,canonicalize,gpu.module(convert-scf-to-cf,cse,convert-rocdl-math-ops,convert-gpu-to-rocdl{chipset=gfx950 index-bitwidth=0 runtime=HIP use-bare-ptr-memref-call-conv=true},fly-rocdl-cluster-attr),func.func(convert-scf-to-cf),convert-vector-to-llvm,gpu-to-llvm{use-bare-pointers-for-host=true use-bare-pointers-for-kernels=true},reconcile-unrealized-casts,fly-emit-gpu-binary)' \
// RUN: | FileCheck %s --check-prefix=BINARY

// The kernel takes one pointer per buffer and says how it has to be launched:
// 256 threads per block and one block per tile of C.
// CHECK: module attributes {gpu.container_module}
// CHECK: gpu.module @fly_kernels [#rocdl.target<triple = "amdgpu9.50-amd-amdhsa", chip = "gfx950">]
// CHECK: gpu.func @triton_fn(%[[A:[a-z0-9_]+]]: !fly.ptr<f32, global>, %[[B:[a-z0-9_]+]]: !fly.ptr<f32, global>, %[[C:[a-z0-9_]+]]: !fly.ptr<f32, global>) kernel
// CHECK-SAME: known_block_size = array<i32: 256, 1, 1>
// CHECK-SAME: known_grid_size = array<i32: 6, 1, 1>
// CHECK: %[[PID:.*]] = gpu.block_id x
// CHECK: %[[TID:.*]] = gpu.thread_id x
// CHECK: %[[TID32:.*]] = arith.index_cast %[[TID]] : index to i32
// CHECK: %[[THREAD:.*]] = fly.make_int_tuple(%[[TID32]])

// The matrix instruction, repeated 2 by 2 over the four waves of a block. A
// 64x64 tile takes 2 instructions per wave along N, and a step of 8 takes 2
// along K: a thread holds what it loads for both next to each other.
// CHECK: %[[MMA_ATOM:.*]] = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.mfma<16x16x4, (f32, f32) -> f32>>
// CHECK: %[[TILED_MMA:.*]] = fly.make_tiled_mma(%[[MMA_ATOM]], %{{.*}}, %{{.*}}) : ({{.*}}, !fly.layout<(2,2,1):(1,2,0)>, !fly.tile<[*|(16,2,2):(2,32,1)|(4,2):(2,1)]>) ->

// A and B are read through buffer descriptors, which say how many bytes each
// buffer has: 128 * 40 and 40 * 192 f32. A read past the end reads zero.
// CHECK: %[[A_BYTES:.*]] = arith.constant 20480 : i64
// CHECK: %[[A_DESC:.*]] = fly.make_ptr(%[[A]], %{{.*}}, %[[A_BYTES]], %{{.*}}) : {{.*}} -> !fly.ptr<f32, #fly_rocdl.buffer_desc>
// CHECK: %[[B_BYTES:.*]] = arith.constant 30720 : i64
// CHECK: %[[B_DESC:.*]] = fly.make_ptr(%[[B]], %{{.*}}, %[[B_BYTES]], %{{.*}}) : {{.*}} -> !fly.ptr<f32, #fly_rocdl.buffer_desc>

// Who copies what. A load takes the 2 values that lie next to each other in
// the buffer at once: along K for A, along N for B.
// CHECK: %[[STORE_ATOM:.*]] = fly.make_copy_atom {valBits = 32 : i32} : !fly.copy_atom<!fly.universal_copy<32>, 32>
// CHECK: %[[LOAD_A_ATOM:.*]] = fly.make_copy_atom {valBits = 32 : i32} : !fly.copy_atom<!fly_rocdl.cdna3.buffer_copy<64>, 32>
// CHECK: %[[LOAD_B_ATOM:.*]] = fly.make_copy_atom {valBits = 32 : i32} : !fly.copy_atom<!fly_rocdl.cdna3.buffer_copy<64>, 32>
// CHECK: %[[COPY_A:.*]] = fly.make_tiled_copy(%[[LOAD_A_ATOM]], %{{.*}}, %{{.*}}) : ({{.*}}, !fly.tile<[32:1|8:1]>) ->
// CHECK: %[[COPY_B:.*]] = fly.make_tiled_copy(%[[LOAD_B_ATOM]], %{{.*}}, %{{.*}}) : ({{.*}}, !fly.tile<[64:1|8:1]>) ->
// CHECK: %[[COPY_C:.*]] = fly.make_tiled_copy(%[[STORE_ATOM]], %{{.*}}, %{{.*}}) : ({{.*}}, !fly.tile<[32:1|64:1]>) ->

// The registers of a thread. A tile of A is (M, K), of B (N, K) and of C
// (M, N), whatever the order of the dimensions in the buffers is. A and B
// have two sets: one is multiplied while the other one is loaded.
// CHECK: %[[A_FIRST:.*]] = fly.make_view(%[[A]], %{{.*}}) : {{.*}} -> !fly.memref<f32, global, (64,8):(40,1)>
// CHECK: %[[A_REGS_ODD:.*]] = fly.mma.make_fragment(a, %[[TILED_MMA]], %[[A_FIRST]])
// CHECK: %[[B_FIRST:.*]] = fly.make_view(%[[B]], %{{.*}}) : {{.*}} -> !fly.memref<f32, global, (64,8):(1,192)>
// CHECK: %[[B_REGS_ODD:.*]] = fly.mma.make_fragment(b, %[[TILED_MMA]], %[[B_FIRST]])
// CHECK: %[[A_REGS_EVEN:.*]] = fly.mma.make_fragment(a, %[[TILED_MMA]], %{{.*}})
// CHECK: %[[B_REGS_EVEN:.*]] = fly.mma.make_fragment(b, %[[TILED_MMA]], %{{.*}})
// CHECK: %[[C_FIRST:.*]] = fly.make_view(%[[C]], %{{.*}}) : {{.*}} -> !fly.memref<f32, global, (64,64):(192,1)>
// CHECK: %[[C_REGS:.*]] = fly.mma.make_fragment(c, %[[TILED_MMA]], %[[C_FIRST]])

// The accumulator starts at the constant of the XTile loop: 64*64 elements
// over 256 threads are 16 per thread.
// CHECK: %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : vector<16xf32>
// CHECK: fly.memref.store_vec(%[[ZERO]], %[[C_REGS]])

// The tiles of step 0 are loaded before the loop. Where a tile starts goes
// to the load as an offset into the buffer descriptor.
// CHECK: %[[C0:.*]] = arith.constant 0 : index
// CHECK: %[[A_ROW:.*]] = xla.apply_indexing #{{.*}}(%[[PID]], %[[PID]]){{\[}}%[[C0]]{{\]}}
// CHECK: %[[A_COLUMN:.*]] = xla.apply_indexing #{{.*}}(%[[PID]], %[[PID]]){{\[}}%[[C0]]{{\]}}
// CHECK: %[[A_COLUMNS:.*]] = arith.constant 40 : index
// CHECK: %[[A_ROW_START:.*]] = arith.muli %[[A_ROW]], %[[A_COLUMNS]]
// CHECK: %[[A_INDEX:.*]] = arith.addi %[[A_ROW_START]], %[[A_COLUMN]]
// CHECK: %[[A_INDEX32:.*]] = arith.index_cast %[[A_INDEX]] : index to i32
// CHECK: %[[LOAD_A:.*]] = fly.atom.set_value(%[[LOAD_A_ATOM]], "soffset", %[[A_INDEX32]])
// CHECK: %[[A_TILE:.*]] = fly.make_view(%[[A_DESC]], %{{.*}}) : {{.*}} -> !fly.memref<f32, #fly_rocdl.buffer_desc, (64,8):(40,1)>
// CHECK: %[[A_FROM:.*]] = fly.tiled_copy.partition_src(%[[COPY_A]], %[[A_TILE]], %[[THREAD]])
// CHECK: %[[A_TO:.*]] = fly.tiled_copy.retile(%[[COPY_A]], %[[A_REGS_EVEN]])
// CHECK: fly.copy(%[[LOAD_A]], %[[A_FROM]], %[[A_TO]])
// CHECK: %[[B_ROW:.*]] = xla.apply_indexing #{{.*}}(%[[PID]], %[[PID]]){{\[}}%[[C0]]{{\]}}
// CHECK: %[[B_COLUMN:.*]] = xla.apply_indexing #{{.*}}(%[[PID]], %[[PID]]){{\[}}%[[C0]]{{\]}}
// CHECK: %[[B_COLUMNS:.*]] = arith.constant 192 : index
// CHECK: %[[B_ROW_START:.*]] = arith.muli %[[B_ROW]], %[[B_COLUMNS]]
// CHECK: %[[B_INDEX:.*]] = arith.addi %[[B_ROW_START]], %[[B_COLUMN]]
// CHECK: %[[B_INDEX32:.*]] = arith.index_cast %[[B_INDEX]] : index to i32
// CHECK: %[[LOAD_B:.*]] = fly.atom.set_value(%[[LOAD_B_ATOM]], "soffset", %[[B_INDEX32]])
// CHECK: %[[B_TILE:.*]] = fly.make_view(%[[B_DESC]], %{{.*}}) : {{.*}} -> !fly.memref<f32, #fly_rocdl.buffer_desc, (64,8):(1,192)>
// CHECK: %[[B_FROM:.*]] = fly.tiled_copy.partition_src(%[[COPY_B]], %[[B_TILE]], %[[THREAD]])
// CHECK: %[[B_TO:.*]] = fly.tiled_copy.retile(%[[COPY_B]], %[[B_REGS_EVEN]])
// CHECK: fly.copy(%[[LOAD_B]], %[[B_FROM]], %[[B_TO]])

// The loop over the contracted dimension takes two of the five steps per
// iteration. Each issues the loads of the step after it, into the registers
// that are not being multiplied, and then multiplies its own tiles.
// CHECK: %[[C2:.*]] = arith.constant 2 : index
// CHECK: %[[C4:.*]] = arith.constant 4 : index
// CHECK: scf.for %[[K:.*]] = %[[C0]] to %[[C4]] step %[[C2]] {
// CHECK: %[[K1:.*]] = arith.addi %[[K]], %{{.*}} : index
// CHECK: xla.apply_indexing #{{.*}}(%[[PID]], %[[PID]]){{\[}}%[[K1]]{{\]}}
// CHECK: %[[A_TO_ODD:.*]] = fly.tiled_copy.retile(%[[COPY_A]], %[[A_REGS_ODD]])
// CHECK: fly.copy(%{{.*}}, %{{.*}}, %[[A_TO_ODD]])
// CHECK: %[[B_TO_ODD:.*]] = fly.tiled_copy.retile(%[[COPY_B]], %[[B_REGS_ODD]])
// CHECK: fly.copy(%{{.*}}, %{{.*}}, %[[B_TO_ODD]])
// CHECK: rocdl.sched.barrier
// CHECK: fly.gemm(%[[MMA_ATOM]], %[[C_REGS]], %[[A_REGS_EVEN]], %[[B_REGS_EVEN]], %[[C_REGS]])
// CHECK: rocdl.sched.barrier
// CHECK: %[[K2:.*]] = arith.addi %[[K]], %[[C2]] : index
// CHECK: xla.apply_indexing #{{.*}}(%[[PID]], %[[PID]]){{\[}}%[[K2]]{{\]}}
// CHECK: %[[A_TO_EVEN:.*]] = fly.tiled_copy.retile(%[[COPY_A]], %[[A_REGS_EVEN]])
// CHECK: fly.copy(%{{.*}}, %{{.*}}, %[[A_TO_EVEN]])
// CHECK: %[[B_TO_EVEN:.*]] = fly.tiled_copy.retile(%[[COPY_B]], %[[B_REGS_EVEN]])
// CHECK: fly.copy(%{{.*}}, %{{.*}}, %[[B_TO_EVEN]])
// CHECK: rocdl.sched.barrier
// CHECK: fly.gemm(%[[MMA_ATOM]], %[[C_REGS]], %[[A_REGS_ODD]], %[[B_REGS_ODD]], %[[C_REGS]])
// CHECK: rocdl.sched.barrier
// CHECK: }

// The last step has no step after it to load for. It completes the
// accumulator, and runs its matrix instructions in an order that completes it
// bit by bit, so that the stores of the tile of C can start meanwhile: the two
// places along N that a thread stores together, each twice along K, and then
// the same at the other place along M. The layout maps the position in that
// order to the place, counted M first, then N, then K.
// CHECK: %[[LAST_ORDER:.*]] = fly.static : !fly.layout<(2,2,1,2):(2,4,4,1)>
// CHECK: fly.gemm(%[[MMA_ATOM]], %[[C_REGS]], %[[A_REGS_EVEN]], %[[B_REGS_EVEN]], %[[C_REGS]]) traversalLayout = %[[LAST_ORDER]]
// CHECK-NOT: fly.gemm

// The accumulator goes to the tile of C.
// CHECK: %[[C_ROW:.*]] = xla.apply_indexing #{{.*}}(%[[PID]], %[[PID]])
// CHECK: %[[C_COLUMN:.*]] = xla.apply_indexing #{{.*}}(%[[PID]], %[[PID]])
// CHECK: %[[C_COLUMNS:.*]] = arith.constant 192 : index
// CHECK: %[[C_ROW_START:.*]] = arith.muli %[[C_ROW]], %[[C_COLUMNS]]
// CHECK: %[[C_INDEX:.*]] = arith.addi %[[C_ROW_START]], %[[C_COLUMN]]
// CHECK: %[[C_INDEX64:.*]] = arith.index_cast %[[C_INDEX]] : index to i64
// CHECK: %[[C_OFFSET:.*]] = fly.make_int_tuple(%[[C_INDEX64]]) : (i64) -> !fly.int_tuple<?{i64}>
// CHECK: %[[C_PTR:.*]] = fly.add_offset(%[[C]], %[[C_OFFSET]])
// CHECK: %[[C_TILE:.*]] = fly.make_view(%[[C_PTR]], %{{.*}}) : {{.*}} -> !fly.memref<f32, global, (64,64):(192,1)>
// CHECK: %[[C_FROM:.*]] = fly.tiled_copy.retile(%[[COPY_C]], %[[C_REGS]])
// CHECK: %[[C_TO:.*]] = fly.tiled_copy.partition_dst(%[[COPY_C]], %[[C_TILE]], %[[THREAD]])
// CHECK: fly.copy(%[[STORE_ATOM]], %[[C_FROM]], %[[C_TO]])
// Where the stores go among the last matrix instructions is left to the
// compiler: the kernel has no epilogue.
// CHECK-NOT: rocdl.sched.group.barrier
// CHECK: gpu.return

// After `xla-simplify-affine`, where a tile starts is plain arithmetic on the
// block id and the step. Block `pid` computes the tile `pid mod 2` along M
// and `pid / 2` along N.
// AFFINE: gpu.func @triton_fn(%[[A:[a-z0-9_]+]]: !fly.ptr<f32, global>, %[[B:[a-z0-9_]+]]: !fly.ptr<f32, global>, %[[C:[a-z0-9_]+]]: !fly.ptr<f32, global>) kernel
// AFFINE-DAG: %[[C1:.*]] = arith.constant 1 : index
// AFFINE-DAG: %[[C2:.*]] = arith.constant 2 : index
// AFFINE-DAG: %[[C8:.*]] = arith.constant 8 : index
// AFFINE-DAG: %[[C40:.*]] = arith.constant 40 : index
// AFFINE-DAG: %[[C64:.*]] = arith.constant 64 : index
// AFFINE-DAG: %[[C192:.*]] = arith.constant 192 : index
// AFFINE: %[[PID:.*]] = gpu.block_id x
// AFFINE: scf.for %[[K:.*]] = %{{.*}} to %{{.*}} step %{{.*}} {
// AFFINE: %[[STEP:.*]] = arith.addi %[[K]], %[[C1]]
// A[(pid mod 2) * 64, step * 8]
// AFFINE: %[[M_TILE:.*]] = arith.remui %[[PID]], %[[C2]]
// AFFINE: %[[A_ROW:.*]] = arith.muli %[[M_TILE]], %[[C64]]
// AFFINE: %[[A_COLUMN:.*]] = arith.muli %[[STEP]], %[[C8]]
// AFFINE: %[[A_ROW_START:.*]] = arith.muli %[[A_ROW]], %[[C40]]
// AFFINE: %[[A_INDEX:.*]] = arith.addi %[[A_ROW_START]], %[[A_COLUMN]]
// AFFINE: %[[A_INDEX32:.*]] = arith.index_cast %[[A_INDEX]] : index to i32
// AFFINE: fly.atom.set_value(%{{.*}}, "soffset", %[[A_INDEX32]])
// B[step * 8, (pid / 2) * 64]
// AFFINE: %[[B_ROW:.*]] = arith.muli %[[STEP]], %[[C8]]
// AFFINE: %[[N_TILE:.*]] = arith.divui %[[PID]], %[[C2]]
// AFFINE: %[[B_COLUMN:.*]] = arith.muli %[[N_TILE]], %[[C64]]
// AFFINE: %[[B_ROW_START:.*]] = arith.muli %[[B_ROW]], %[[C192]]
// AFFINE: %[[B_INDEX:.*]] = arith.addi %[[B_ROW_START]], %[[B_COLUMN]]
// AFFINE: %[[B_INDEX32:.*]] = arith.index_cast %[[B_INDEX]] : index to i32
// AFFINE: fly.atom.set_value(%{{.*}}, "soffset", %[[B_INDEX32]])
// AFFINE: fly.gemm
// AFFINE: }
// C[(pid mod 2) * 64, (pid / 2) * 64]
// AFFINE: %[[C_M_TILE:.*]] = arith.remui %[[PID]], %[[C2]]
// AFFINE: %[[C_ROW:.*]] = arith.muli %[[C_M_TILE]], %[[C64]]
// AFFINE: %[[C_N_TILE:.*]] = arith.divui %[[PID]], %[[C2]]
// AFFINE: %[[C_COLUMN:.*]] = arith.muli %[[C_N_TILE]], %[[C64]]
// AFFINE: %[[C_ROW_START:.*]] = arith.muli %[[C_ROW]], %[[C192]]
// AFFINE: %[[C_INDEX:.*]] = arith.addi %[[C_ROW_START]], %[[C_COLUMN]]
// AFFINE: %[[C_INDEX64:.*]] = arith.index_cast %[[C_INDEX]] : index to i64
// AFFINE: %[[C_OFFSET:.*]] = fly.make_int_tuple(%[[C_INDEX64]])
// AFFINE: fly.add_offset(%[[C]], %[[C_OFFSET]])

// After FlyDSL lowered the kernel to the ROCDL dialect: no Fly op is left,
// the launch sizes reached the kernel, and it runs the matrix instruction.
// ROCDL-LABEL: gpu.module @fly_kernels
// ROCDL: llvm.func @triton_fn(%{{.*}}: !llvm.ptr<1>, %{{.*}}: !llvm.ptr<1>, %{{.*}}: !llvm.ptr<1>)
// ROCDL-SAME: rocdl.reqd_work_group_size = array<i32: 256, 1, 1>
// ROCDL: rocdl.workgroup.id.x range <i32, 0, 6>
// ROCDL: rocdl.workitem.id.x range <i32, 0, 256>
// ROCDL: rocdl.mfma.f32.16x16x4f32

// After the whole pipeline: the module became a binary for gfx950 that holds
// an ELF image and lists the kernel.
// BINARY: gpu.binary @fly_kernels
// BINARY-SAME: chip = "gfx950"
// BINARY-SAME: #gpu.kernel_metadata<"triton_fn"
// BINARY-SAME: bin = "\7FELF
// BINARY-NOT: gpu.module @fly_kernels

#indexing_map = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid mod 2) * 64), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 4]">
#indexing_map1 = #xla.indexing_map<"(pid, tid)[k_0] -> (k_0 * 8), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 4]">
#indexing_map2 = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid / 2) * 64), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 4]">
#indexing_map3 = #xla.indexing_map<"(pid, tid) -> ((pid mod 2) * 64), domain: pid in [0, 5], tid in [0, 0]">
#indexing_map4 = #xla.indexing_map<"(pid, tid) -> ((pid / 2) * 64), domain: pid in [0, 5], tid in [0, 0]">
module {
  xtile.entry_func @triton_fn(%arg0: memref<128x40xf32>, %arg1: memref<40x192xf32>, %arg2: memref<128x192xf32>, %arg3: index {xla.range = [0 : index, 5 : index]}) {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
    %c0 = arith.constant 0 : index
    %c5 = arith.constant 5 : index
    %c1 = arith.constant 1 : index
    %0 = scf.for %arg4 = %c0 to %c5 step %c1 iter_args(%arg5 = %cst) -> (tensor<64x64xf32>) {
      %3 = arith.index_cast %arg4 : index to i32
      %4 = xla.apply_indexing #indexing_map(%arg3, %arg3)[%arg4]
      %5 = xla.apply_indexing #indexing_map1(%arg3, %arg3)[%arg4]
      %6 = xtile.extract %arg0[%4, %5] [64, 8] [1, 1] : memref<128x40xf32> -> tensor<64x8xf32>
      %7 = xla.apply_indexing #indexing_map1(%arg3, %arg3)[%arg4]
      %8 = xla.apply_indexing #indexing_map2(%arg3, %arg3)[%arg4]
      %9 = xtile.extract %arg1[%7, %8] [8, 64] [1, 1] : memref<40x192xf32> -> tensor<8x64xf32>
      %cst_0 = arith.constant 0.000000e+00 : f32
      %cst_1 = arith.constant 0.000000e+00 : f32
      %10 = stablehlo.dot_general %6, %9, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT], algorithm = <lhs_precision_type = f32, rhs_precision_type = f32, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false> : (tensor<64x8xf32>, tensor<8x64xf32>) -> tensor<64x64xf32>
      %11 = arith.addf %arg5, %10 : tensor<64x64xf32>
      scf.yield %11 : tensor<64x64xf32>
    }
    %1 = xla.apply_indexing #indexing_map3(%arg3, %arg3)
    %2 = xla.apply_indexing #indexing_map4(%arg3, %arg3)
    xtile.insert %0 into %arg2[%1, %2] [64, 64] [1, 1] : tensor<64x64xf32> -> memref<128x192xf32>
    xtile.return
  }
}
