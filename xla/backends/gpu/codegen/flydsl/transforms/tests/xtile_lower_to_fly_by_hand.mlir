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

// XTile functions written by hand: the least that the FlyDSL lowering
// supports, and what it accepts that XLA does not emit today. Also what the
// chip option of the pass does.

// RUN: xla-fly-opt %s -xtile-lower-to-fly="gfx_version=gfx950" \
// RUN: | FileCheck %s --implicit-check-not='xtile.' \
// RUN:     --implicit-check-not='stablehlo.' --implicit-check-not='tensor<'

// The other chip that has the matrix instruction.
// RUN: xla-fly-opt %s -xtile-lower-to-fly="gfx_version=gfx942" \
// RUN: | FileCheck %s --check-prefix=GFX942

// RUN: xla-fly-opt %s -xtile-lower-to-fly="gfx_version=gfx942" \
// RUN:     -xla-simplify-affine \
// RUN: | fly-opt --pass-pipeline='builtin.module(fly-canonicalize,fly-rocdl-expand-ops,fly-layout-lowering,fly-int-swizzle-simplify,canonicalize,fly-convert-atom-call-to-ssa-form,fly-promote-regmem-to-vectorssa,convert-fly-to-rocdl,canonicalize,gpu.module(convert-scf-to-cf,cse,convert-rocdl-math-ops,convert-gpu-to-rocdl{chipset=gfx942 index-bitwidth=0 runtime=HIP use-bare-ptr-memref-call-conv=true},fly-rocdl-cluster-attr),func.func(convert-scf-to-cf),convert-vector-to-llvm,gpu-to-llvm{use-bare-pointers-for-host=true use-bare-pointers-for-kernels=true},reconcile-unrealized-casts,fly-emit-gpu-binary)' \
// RUN: | FileCheck %s --check-prefix=BINARY

// A chip without a rule for the matrix instruction, and no chip at all.
// RUN: not xla-fly-opt %s -xtile-lower-to-fly="gfx_version=gfx90a" 2>&1 \
// RUN: | FileCheck %s --check-prefix=NO-RULE
// RUN: not xla-fly-opt %s -xtile-lower-to-fly 2>&1 \
// RUN: | FileCheck %s --check-prefix=NO-CHIP

// Both functions become kernels of one GPU module.
// CHECK: gpu.module @fly_kernels [#rocdl.target<triple = "amdgpu9.50-amd-amdhsa", chip = "gfx950">]
// GFX942: gpu.module @fly_kernels [#rocdl.target<triple = "amdgpu9.42-amd-amdhsa", chip = "gfx942">]
// GFX942: fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.mfma<16x16x4, (f32, f32) -> f32>>
// BINARY: gpu.binary @fly_kernels
// BINARY-SAME: chip = "gfx942"
// The binary lists its kernels by name.
// BINARY-SAME: #gpu.kernel_metadata<"accumulator_from_one"
// BINARY-SAME: #gpu.kernel_metadata<"supported"
// BINARY-SAME: bin = "\7FELF

// NO-RULE: error: 'stablehlo.dot_general' op has no matrix instruction to use: the FlyDSL lowering has no rule for f32 products on gfx90a
// NO-CHIP: error: xtile-lower-to-fly needs the chip to generate the kernel for in its gfx_version option: Cannot derive an AMD GPU target triple from the architecture ''

// One tile at constant offsets, one block, and a product that names no dot
// algorithm.
// CHECK: gpu.func @supported(%[[A:[a-z0-9_]+]]: !fly.ptr<f32, global>, %[[B:[a-z0-9_]+]]: !fly.ptr<f32, global>, %[[C:[a-z0-9_]+]]: !fly.ptr<f32, global>) kernel
// CHECK-SAME: known_block_size = array<i32: 256, 1, 1>
// CHECK-SAME: known_grid_size = array<i32: 1, 1, 1>
// CHECK: %[[C_REGS:.*]] = fly.mma.make_fragment(c,
// CHECK: %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : vector<16xf32>
// CHECK: fly.memref.store_vec(%[[ZERO]], %[[C_REGS]])
// CHECK: scf.for
// CHECK: %[[A_PTR:.*]] = fly.add_offset(%[[A]], %{{.*}})
// CHECK: fly.make_view(%[[A_PTR]], %{{.*}}) : {{.*}} -> !fly.memref<f32, global, (64,8):(40,1)>
// CHECK: %[[B_PTR:.*]] = fly.add_offset(%[[B]], %{{.*}})
// CHECK: fly.make_view(%[[B_PTR]], %{{.*}}) : {{.*}} -> !fly.memref<f32, global, (64,8):(1,192)>
// CHECK: fly.gemm
// CHECK: }
// CHECK: %[[C_PTR:.*]] = fly.add_offset(%[[C]], %{{.*}})
// CHECK: fly.make_view(%[[C_PTR]], %{{.*}}) : {{.*}} -> !fly.memref<f32, global, (64,64):(192,1)>
// CHECK: gpu.return
xtile.entry_func @supported(%a: memref<128x40xf32>, %b: memref<40x192xf32>, %c: memref<128x192xf32>, %pid: index {xla.range = [0 : index, 0 : index]}) {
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

// The accumulator starts at 1 and is the second operand of the sum.
// CHECK: gpu.func @accumulator_from_one(
// CHECK: %[[C_REGS:.*]] = fly.mma.make_fragment(c,
// CHECK: %[[ONE:.*]] = arith.constant dense<1.000000e+00> : vector<16xf32>
// CHECK: fly.memref.store_vec(%[[ONE]], %[[C_REGS]])
// CHECK: fly.gemm
// CHECK: gpu.return
xtile.entry_func @accumulator_from_one(%a: memref<128x40xf32>, %b: memref<40x192xf32>, %c: memref<128x192xf32>, %pid: index {xla.range = [0 : index, 0 : index]}) {
  %one = arith.constant dense<1.000000e+00> : tensor<64x64xf32>
  %c0 = arith.constant 0 : index
  %c5 = arith.constant 5 : index
  %c1 = arith.constant 1 : index
  %acc = scf.for %k = %c0 to %c5 step %c1 iter_args(%sum = %one) -> (tensor<64x64xf32>) {
    %lhs = xtile.extract %a[%c0, %c0] [64, 8] [1, 1] : memref<128x40xf32> -> tensor<64x8xf32>
    %rhs = xtile.extract %b[%c0, %c0] [8, 64] [1, 1] : memref<40x192xf32> -> tensor<8x64xf32>
    %dot = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0] : (tensor<64x8xf32>, tensor<8x64xf32>) -> tensor<64x64xf32>
    %next = arith.addf %dot, %sum : tensor<64x64xf32>
    scf.yield %next : tensor<64x64xf32>
  }
  xtile.insert %acc into %c[%c0, %c0] [64, 64] [1, 1] : tensor<64x64xf32> -> memref<128x192xf32>
  xtile.return
}
