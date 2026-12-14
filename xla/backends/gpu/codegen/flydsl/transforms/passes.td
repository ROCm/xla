/* Copyright 2026 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef XLA_BACKENDS_GPU_CODEGEN_FLYDSL_TRANSFORMS_PASSES_TD_
#define XLA_BACKENDS_GPU_CODEGEN_FLYDSL_TRANSFORMS_PASSES_TD_

include "mlir/Pass/PassBase.td"

def XTileLowerToFlyPass : Pass<"xtile-lower-to-fly", "mlir::ModuleOp"> {
  let summary = "Lowers an XTile matrix product to a FlyDSL kernel.";
  let description = [{
    Replaces each `xtile.entry_func` with a `gpu.func` kernel written in Fly
    IR, inside one `gpu.module` that targets the chip of the pass option.

    XTile describes a kernel as operations on whole tiles. Fly IR describes
    what each thread does, and derives it from a matrix instruction and from
    how many of them a block runs side by side. This pass picks both with one
    fixed rule and lets FlyDSL's layout ops (tiled MMA, tiled copy, gemm) work
    out which thread holds which element.

    Only one shape of function is lowered: the product of two f32 matrices
    that XTile emits for a dot, i.e. an accumulator that starts at a constant
    and a single loop that adds `dot_general(extract, extract)` to it, followed
    by one `insert`. Every tile has to lie inside its buffer for every block
    and iteration, which the offset ranges must prove. Anything else is an
    error that names the operation, and the module is left as it was.

    The kernel takes one pointer per buffer of the entry function, in the same
    order. One block computes one tile, so the kernel records the launch it
    needs as `known_block_size` (threads) and `known_grid_size` (blocks).

    Index computations are copied as they are, including `xla.apply_indexing`;
    run `xla-simplify-affine` afterwards to lower those.
  }];
  let dependentDialects = [
    "::mlir::arith::ArithDialect",
    "::mlir::fly::FlyDialect",
    "::mlir::fly_rocdl::FlyROCDLDialect",
    "::mlir::gpu::GPUDialect",
    "::mlir::ROCDL::ROCDLDialect",
    "::mlir::scf::SCFDialect",
  ];
  let options = [
    Option<"gfx_version_", "gfx_version", "std::string", "\"\"",
           "The AMD GPU chip to generate the kernel for, e.g. gfx950.">,
    Option<"load_path_", "load_path", "std::string", "\"direct\"",
           "How a tile of an operand whose K is contiguous in memory gets to "
           "the registers of the matrix instructions: direct (each thread "
           "loads what its instructions want), shared_memory (each wave "
           "fetches in the order of memory and passes the tile through shared "
           "memory), or shared_memory_interleaved (the same, with the memory "
           "instructions issued among the matrix instructions).">,
  ];
}

#endif  // XLA_BACKENDS_GPU_CODEGEN_FLYDSL_TRANSFORMS_PASSES_TD_
