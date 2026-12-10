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

// Build gate for FlyDSL inside XLA: a kernel written in Fly IR goes through
// FlyDSL's whole pass pipeline (the one its Python front end runs) and comes
// out as an AMD GPU binary, with FlyDSL built against the LLVM that XLA pins.
// The kernel keeps an accumulator in registers, runs a matrix-multiply
// instruction (MFMA 16x16x16, f16 inputs, f32 accumulator) in a loop, and
// stores one result to global memory. Nothing is launched.

// RUN: fly-opt %s --pass-pipeline='builtin.module(fly-canonicalize,fly-rocdl-expand-ops,fly-layout-lowering,fly-int-swizzle-simplify,canonicalize,fly-convert-atom-call-to-ssa-form,fly-promote-regmem-to-vectorssa,convert-fly-to-rocdl,canonicalize,gpu.module(convert-scf-to-cf,cse,convert-rocdl-math-ops,convert-gpu-to-rocdl{chipset=gfx950 index-bitwidth=0 runtime=HIP use-bare-ptr-memref-call-conv=true},fly-rocdl-cluster-attr))' | FileCheck %s --check-prefix=ROCDL
// RUN: fly-opt %s --pass-pipeline='builtin.module(fly-canonicalize,fly-rocdl-expand-ops,fly-layout-lowering,fly-int-swizzle-simplify,canonicalize,fly-convert-atom-call-to-ssa-form,fly-promote-regmem-to-vectorssa,convert-fly-to-rocdl,canonicalize,gpu.module(convert-scf-to-cf,cse,convert-rocdl-math-ops,convert-gpu-to-rocdl{chipset=gfx950 index-bitwidth=0 runtime=HIP use-bare-ptr-memref-call-conv=true},fly-rocdl-cluster-attr),func.func(convert-scf-to-cf),convert-vector-to-llvm,gpu-to-llvm{use-bare-pointers-for-host=true use-bare-pointers-for-kernels=true},reconcile-unrealized-casts,fly-emit-gpu-binary)' | FileCheck %s --check-prefix=BINARY

// After lowering to the ROCDL dialect: no Fly op is left and the MFMA
// instruction is there.
// ROCDL-LABEL: gpu.module @kernels
// ROCDL: llvm.func @mfma_accumulate
// ROCDL-NOT: fly.
// ROCDL: rocdl.mfma.f32.16x16x16f16
// ROCDL-NOT: fly.

// After the whole pipeline: the module became a binary for gfx950 that holds
// an ELF image and lists the kernel.
// BINARY: gpu.binary @kernels
// BINARY-SAME: #rocdl.target<chip = "gfx950">
// BINARY-SAME: #gpu.kernel_metadata<"mfma_accumulate"
// BINARY-SAME: bin = "\7FELF
// BINARY-NOT: gpu.module @kernels

module attributes {gpu.container_module} {
  gpu.module @kernels [#rocdl.target<chip = "gfx950">] {
    gpu.func @mfma_accumulate(%out: !fly.ptr<f32, global>) kernel {
      %c0 = arith.constant 0 : index
      %c2 = arith.constant 2 : index
      %c1 = arith.constant 1 : index
      %a_init = arith.constant dense<1.000000e+00> : vector<4xf16>
      %b_init = arith.constant dense<2.000000e+00> : vector<4xf16>
      %zero = arith.constant dense<0.000000e+00> : vector<4xf32>

      %shape4 = fly.make_int_tuple() : () -> !fly.int_tuple<4>
      %stride1 = fly.make_int_tuple() : () -> !fly.int_tuple<1>
      %vec4 = fly.make_layout(%shape4, %stride1) : (!fly.int_tuple<4>, !fly.int_tuple<1>) -> !fly.layout<4:1>
      %acc_shape = fly.make_int_tuple() : () -> !fly.int_tuple<(4,1)>
      %acc_stride = fly.make_int_tuple() : () -> !fly.int_tuple<(1,0)>
      %acc_layout = fly.make_layout(%acc_shape, %acc_stride) : (!fly.int_tuple<(4,1)>, !fly.int_tuple<(1,0)>) -> !fly.layout<(4,1):(1,0)>

      %a_ptr = fly.make_ptr() {dictAttrs = {allocSize = 4 : i64}} : () -> !fly.ptr<f16, register>
      %b_ptr = fly.make_ptr() {dictAttrs = {allocSize = 4 : i64}} : () -> !fly.ptr<f16, register>
      %acc_ptr = fly.make_ptr() {dictAttrs = {allocSize = 4 : i64}} : () -> !fly.ptr<f32, register>

      fly.ptr.store(%a_init, %a_ptr) : (vector<4xf16>, !fly.ptr<f16, register>) -> ()
      fly.ptr.store(%b_init, %b_ptr) : (vector<4xf16>, !fly.ptr<f16, register>) -> ()
      fly.ptr.store(%zero, %acc_ptr) : (vector<4xf32>, !fly.ptr<f32, register>) -> ()

      %a_view = fly.make_view(%a_ptr, %vec4) : (!fly.ptr<f16, register>, !fly.layout<4:1>) -> !fly.memref<f16, register, 4:1>
      %b_view = fly.make_view(%b_ptr, %vec4) : (!fly.ptr<f16, register>, !fly.layout<4:1>) -> !fly.memref<f16, register, 4:1>
      %acc_view = fly.make_view(%acc_ptr, %acc_layout) : (!fly.ptr<f32, register>, !fly.layout<(4,1):(1,0)>) -> !fly.memref<f32, register, (4,1):(1,0)>
      %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.mfma<16x16x16, (f16, f16) -> f32>>

      scf.for %iv = %c0 to %c2 step %c1 {
        fly.mma_atom_call(%atom, %acc_view, %a_view, %b_view, %acc_view) : (!fly.mma_atom<!fly_rocdl.cdna3.mfma<16x16x16, (f16, f16) -> f32>>, !fly.memref<f32, register, (4,1):(1,0)>, !fly.memref<f16, register, 4:1>, !fly.memref<f16, register, 4:1>, !fly.memref<f32, register, (4,1):(1,0)>) -> ()
      }

      %final = fly.ptr.load(%acc_ptr) : (!fly.ptr<f32, register>) -> vector<4xf32>
      %elem0 = vector.extract %final[%c0] : f32 from vector<4xf32>
      fly.ptr.store(%elem0, %out) : (f32, !fly.ptr<f32, global>) -> ()
      gpu.return
    }
  }
}
