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
// C[128,192] = (A[128,43] + 2) * -(B[43,192] + 1) with a 64x64 output tile and
// 8 of the contracted dimension per iteration, as --xla_dump_to writes it
// with --xla_dump_emitter_re=flydsl-fusion: the fusion that XLA makes of a
// product and operations on its operands. The function reads a tile, runs the
// operations on it and multiplies the result. The kernel runs them on the
// values that a thread holds of the tile, in the registers of the operand,
// before the matrix instructions.
//
// 43 is five tiles along K and 3 more. Where a tile sticks out along K the
// function puts zeros in place of what its operations make of what sticks
// out, which is not zero here. The kernel does the same.

// RUN: xla-fly-opt %s -stablehlo-lower-to-arith \
// RUN:     -xtile-lower-to-fly="gfx_version=gfx950" \
// RUN: | FileCheck %s --implicit-check-not='xtile.' \
// RUN:     --implicit-check-not='stablehlo.' --implicit-check-not='tensor<'

// RUN: xla-fly-opt %s -stablehlo-lower-to-arith \
// RUN:     -xtile-lower-to-fly="gfx_version=gfx950" -xla-simplify-affine \
// RUN: | fly-opt --pass-pipeline='builtin.module(fly-canonicalize,fly-rocdl-expand-ops,fly-layout-lowering,fly-int-swizzle-simplify,canonicalize,fly-convert-atom-call-to-ssa-form,fly-promote-regmem-to-vectorssa,convert-fly-to-rocdl,canonicalize,gpu.module(convert-scf-to-cf,cse,convert-rocdl-math-ops,convert-gpu-to-rocdl{chipset=gfx950 index-bitwidth=0 runtime=HIP use-bare-ptr-memref-call-conv=true},fly-rocdl-cluster-attr),func.func(convert-scf-to-cf),convert-vector-to-llvm,gpu-to-llvm{use-bare-pointers-for-host=true use-bare-pointers-for-kernels=true},reconcile-unrealized-casts,fly-emit-gpu-binary)' \
// RUN: | FileCheck %s --check-prefix=BINARY

// CHECK: gpu.func @fusion(
// CHECK: %[[A_REGS_EVEN:.*]] = fly.mma.make_fragment(a,
// CHECK: %[[B_REGS_EVEN:.*]] = fly.mma.make_fragment(b,
// CHECK: %[[A_REGS_ODD:.*]] = fly.mma.make_fragment(a,
// CHECK: %[[B_REGS_ODD:.*]] = fly.mma.make_fragment(b,
// CHECK: %[[C_REGS:.*]] = fly.mma.make_fragment(c,

// A step of the loop: the operations on the tiles of this step, on the four
// values that a thread holds of each, then the loads of the step that
// follows, and then the product.
// CHECK: scf.for
// CHECK: %[[A:.*]] = fly.memref.load_vec(%[[A_REGS_ODD]])
// CHECK: %[[TWOS:.*]] = arith.constant dense<2.000000e+00> : vector<4xf32>
// CHECK: %[[A_SHIFTED:.*]] = arith.addf %[[A]], %[[TWOS]] : vector<4xf32>
// CHECK: fly.memref.store_vec(%[[A_SHIFTED]], %[[A_REGS_ODD]])
// CHECK: %[[B:.*]] = fly.memref.load_vec(%[[B_REGS_ODD]])
// CHECK: %[[ONES:.*]] = arith.constant dense<1.000000e+00> : vector<4xf32>
// CHECK: %[[B_SHIFTED:.*]] = arith.addf %[[B]], %[[ONES]] : vector<4xf32>
// CHECK: %[[B_NEGATED:.*]] = arith.negf %[[B_SHIFTED]] : vector<4xf32>
// CHECK: fly.memref.store_vec(%[[B_NEGATED]], %[[B_REGS_ODD]])
// CHECK: fly.copy(
// CHECK: rocdl.sched.barrier
// CHECK: fly.gemm(%{{.*}}, %[[C_REGS]], %[[A_REGS_ODD]], %[[B_REGS_ODD]], %[[C_REGS]])

// The compiler's scheduler is told to issue the instructions of the
// operations, at most twelve (one for A and two for B, on four values each),
// before the eight matrix instructions of the step. It would issue each just
// before the matrix instruction that takes its result, which makes the
// matrix instructions wait. This order has a number of its own, 1.
// CHECK: rocdl.sched.group.barrier valu, 12, 1
// CHECK: rocdl.sched.group.barrier mfma_wmma, 8, 1
// CHECK: rocdl.sched.barrier

// The same with the other set of registers, and for the step after the loop.
// CHECK: fly.memref.store_vec(%{{.*}}, %[[A_REGS_EVEN]])
// CHECK: fly.memref.store_vec(%{{.*}}, %[[B_REGS_EVEN]])
// CHECK: fly.gemm(%{{.*}}, %[[C_REGS]], %[[A_REGS_EVEN]], %[[B_REGS_EVEN]], %[[C_REGS]])
// CHECK: rocdl.sched.group.barrier valu, 12, 1
// CHECK: rocdl.sched.group.barrier mfma_wmma, 8, 1
// CHECK: }
// CHECK: fly.memref.store_vec(%{{.*}}, %[[A_REGS_ODD]])
// CHECK: fly.memref.store_vec(%{{.*}}, %[[B_REGS_ODD]])
// CHECK: fly.gemm(%{{.*}}, %[[C_REGS]], %[[A_REGS_ODD]], %[[B_REGS_ODD]], %[[C_REGS]])
// CHECK: rocdl.sched.group.barrier valu, 12, 1
// CHECK: rocdl.sched.group.barrier mfma_wmma, 8, 1

// The tail: 3 of the 4 places along K of one matrix instruction exist. A
// thread whose place does not exist has not loaded and holds zeros. The
// operations make 2 of them, and -1 for B, and the thread gets its zeros
// back.
// CHECK: %[[A_TAIL:.*]] = fly.mma.make_fragment(a,
// CHECK: %[[A_EXISTS:.*]] = arith.cmpi ult, %{{.*}}, %{{.*}} : i32
// CHECK: %[[A_LOADED:.*]] = fly.memref.load_vec(%[[A_TAIL]])
// CHECK: %[[A_TAIL_SHIFTED:.*]] = arith.addf %[[A_LOADED]], %{{.*}} : vector<2xf32>
// CHECK: %[[A_ZEROS:.*]] = arith.constant dense<0.000000e+00> : vector<2xf32>
// CHECK: %[[A_OPERAND:.*]] = arith.select %[[A_EXISTS]], %[[A_TAIL_SHIFTED]], %[[A_ZEROS]] : vector<2xf32>
// CHECK: fly.memref.store_vec(%[[A_OPERAND]], %[[A_TAIL]])
// CHECK: %[[B_TAIL:.*]] = fly.mma.make_fragment(b,
// CHECK: %[[B_EXISTS:.*]] = arith.cmpi ult, %{{.*}}, %{{.*}} : i32
// CHECK: %[[B_LOADED:.*]] = fly.memref.load_vec(%[[B_TAIL]])
// CHECK: %[[B_TAIL_SHIFTED:.*]] = arith.addf %[[B_LOADED]], %{{.*}} : vector<2xf32>
// CHECK: %[[B_TAIL_NEGATED:.*]] = arith.negf %[[B_TAIL_SHIFTED]] : vector<2xf32>
// CHECK: %[[B_ZEROS:.*]] = arith.constant dense<0.000000e+00> : vector<2xf32>
// CHECK: %[[B_OPERAND:.*]] = arith.select %[[B_EXISTS]], %[[B_TAIL_NEGATED]], %[[B_ZEROS]] : vector<2xf32>
// CHECK: fly.memref.store_vec(%[[B_OPERAND]], %[[B_TAIL]])
// CHECK: fly.gemm(%{{.*}}, %[[C_REGS]], %[[A_TAIL]], %[[B_TAIL]], %[[C_REGS]]) traversalLayout =
// CHECK-NOT: fly.gemm

// A kernel that gives the scheduler an order for its matrix instructions also
// gives it the order of the stores of the tile of C among the last ones, as a
// kernel with an epilogue does: the scheduler would then no longer find one
// itself. This is order 0.
// CHECK: rocdl.sched.group.barrier mfma_wmma, 4, 0
// CHECK: rocdl.sched.group.barrier vmem_write, 4, 0
// CHECK: rocdl.sched.group.barrier vmem_write, 4, 0
// CHECK: gpu.return

// BINARY: gpu.binary @fly_kernels
// BINARY-SAME: chip = "gfx950"
// BINARY-SAME: #gpu.kernel_metadata<"fusion"
// BINARY-SAME: bin = "\7FELF
// BINARY-NOT: gpu.module @fly_kernels

#indexing_map = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid mod 2) * 64), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 5]">
#indexing_map1 = #xla.indexing_map<"(pid, tid)[k_0] -> (k_0 * 8), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 5]">
#indexing_map2 = #xla.indexing_map<"(pid, tid)[k_0] -> ((pid / 2) * 64), domain: pid in [0, 5], tid in [0, 0], k_0 in [0, 5]">
#indexing_map3 = #xla.indexing_map<"(pid, tid) -> ((pid mod 2) * 64), domain: pid in [0, 5], tid in [0, 0]">
#indexing_map4 = #xla.indexing_map<"(pid, tid) -> ((pid / 2) * 64), domain: pid in [0, 5], tid in [0, 0]">
module {
  xtile.entry_func @fusion(%arg0: memref<128x43xf32>, %arg1: memref<43x192xf32>, %arg2: memref<128x192xf32>, %arg3: index {xla.range = [0 : index, 5 : index]}) {
    %cst = arith.constant dense<2.000000e+00> : tensor<f32>
    %cst_0 = arith.constant dense<1.000000e+00> : tensor<f32>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
    %c0 = arith.constant 0 : index
    %c6 = arith.constant 6 : index
    %c1 = arith.constant 1 : index
    %0 = scf.for %arg4 = %c0 to %c6 step %c1 iter_args(%arg5 = %cst_1) -> (tensor<64x64xf32>) {
      %3 = arith.index_cast %arg4 : index to i32
      %4 = xla.apply_indexing #indexing_map(%arg3, %arg3)[%arg4]
      %5 = xla.apply_indexing #indexing_map1(%arg3, %arg3)[%arg4]
      %6 = xtile.extract %arg0[%4, %5] [64, 8] [1, 1] : memref<128x43xf32> -> tensor<64x8xf32>
      %7 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<64x8xf32>
      %8 = stablehlo.add %6, %7 : tensor<64x8xf32>
      %9 = xla.apply_indexing #indexing_map1(%arg3, %arg3)[%arg4]
      %10 = xla.apply_indexing #indexing_map2(%arg3, %arg3)[%arg4]
      %11 = xtile.extract %arg1[%9, %10] [8, 64] [1, 1] : memref<43x192xf32> -> tensor<8x64xf32>
      %12 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<8x64xf32>
      %13 = stablehlo.add %11, %12 : tensor<8x64xf32>
      %14 = stablehlo.negate %13 : tensor<8x64xf32>
      %cst_2 = arith.constant 0.000000e+00 : f32
      %c8_i32 = arith.constant 8 : i32
      %c43_i32 = arith.constant 43 : i32
      %15 = arith.divsi %c43_i32, %c8_i32 : i32
      %16 = arith.cmpi sge, %3, %15 : i32
      %17 = scf.if %16 -> (tensor<64x8xf32>) {
        %23 = arith.muli %3, %c8_i32 : i32
        %24 = stablehlo.iota dim = 0 : tensor<8xi32>
        %from_elements = tensor.from_elements %23 : tensor<i32>
        %25 = stablehlo.broadcast_in_dim %from_elements, dims = [] : (tensor<i32>) -> tensor<8xi32>
        %26 = arith.addi %24, %25 : tensor<8xi32>
        %cst_6 = arith.constant dense<43> : tensor<8xi32>
        %27 = arith.cmpi slt, %26, %cst_6 : tensor<8xi32>
        %28 = stablehlo.broadcast_in_dim %27, dims = [1] : (tensor<8xi1>) -> tensor<64x8xi1>
        %from_elements_7 = tensor.from_elements %cst_2 : tensor<f32>
        %29 = stablehlo.broadcast_in_dim %from_elements_7, dims = [] : (tensor<f32>) -> tensor<64x8xf32>
        %30 = arith.select %28, %8, %29 : tensor<64x8xi1>, tensor<64x8xf32>
        scf.yield %30 : tensor<64x8xf32>
      } else {
        scf.yield %8 : tensor<64x8xf32>
      }
      %cst_3 = arith.constant 0.000000e+00 : f32
      %c8_i32_4 = arith.constant 8 : i32
      %c43_i32_5 = arith.constant 43 : i32
      %18 = arith.divsi %c43_i32_5, %c8_i32_4 : i32
      %19 = arith.cmpi sge, %3, %18 : i32
      %20 = scf.if %19 -> (tensor<8x64xf32>) {
        %23 = arith.muli %3, %c8_i32_4 : i32
        %24 = stablehlo.iota dim = 0 : tensor<8xi32>
        %from_elements = tensor.from_elements %23 : tensor<i32>
        %25 = stablehlo.broadcast_in_dim %from_elements, dims = [] : (tensor<i32>) -> tensor<8xi32>
        %26 = arith.addi %24, %25 : tensor<8xi32>
        %cst_6 = arith.constant dense<43> : tensor<8xi32>
        %27 = arith.cmpi slt, %26, %cst_6 : tensor<8xi32>
        %28 = stablehlo.broadcast_in_dim %27, dims = [0] : (tensor<8xi1>) -> tensor<8x64xi1>
        %from_elements_7 = tensor.from_elements %cst_3 : tensor<f32>
        %29 = stablehlo.broadcast_in_dim %from_elements_7, dims = [] : (tensor<f32>) -> tensor<8x64xf32>
        %30 = arith.select %28, %14, %29 : tensor<8x64xi1>, tensor<8x64xf32>
        scf.yield %30 : tensor<8x64xf32>
      } else {
        scf.yield %14 : tensor<8x64xf32>
      }
      %21 = stablehlo.dot_general %17, %20, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT], algorithm = <lhs_precision_type = f32, rhs_precision_type = f32, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false> : (tensor<64x8xf32>, tensor<8x64xf32>) -> tensor<64x64xf32>
      %22 = arith.addf %arg5, %21 : tensor<64x64xf32>
      scf.yield %22 : tensor<64x64xf32>
    }
    %1 = xla.apply_indexing #indexing_map3(%arg3, %arg3)
    %2 = xla.apply_indexing #indexing_map4(%arg3, %arg3)
    xtile.insert %0 into %arg2[%1, %2] [64, 64] [1, 1] : tensor<64x64xf32> -> memref<128x192xf32>
    xtile.return
  }
}
