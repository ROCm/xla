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

// Runs XLA's passes that produce Fly IR on a textual module, for tests. It
// knows the dialects of an XTile module and of Fly IR, but none of FlyDSL's
// own passes; pipe its output to FlyDSL's `fly-opt` for those.

#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "xla/backends/gpu/codegen/flydsl/compilation_pipeline.h"
#include "xla/backends/gpu/codegen/flydsl/transforms/passes.h"
#include "xla/backends/gpu/codegen/flydsl/xtile_to_fly.h"
#include "xla/codegen/emitters/transforms/passes.h"
#include "xla/codegen/xtile/ir/transforms/passes.h"

int main(int argc, char** argv) {
  mlir::DialectRegistry registry;
  xla::gpu::RegisterFlyDslDialects(registry);
  xla::gpu::RegisterXTileDialects(registry);
  xla::gpu::registerFlyDslTransformsPasses();
  xla::emitters::registerSimplifyAffinePass();
  // Runs before the lowering to Fly IR, see CreateXTileToFlyPipeline().
  xla::xtile::registerStablehloLowerToArithPass();

  return mlir::asMainReturnCode(mlir::MlirOptMain(
      argc, argv, "XLA's optimizer driver for Fly IR lowerings\n", registry));
}
