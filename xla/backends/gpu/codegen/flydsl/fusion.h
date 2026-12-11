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

#ifndef XLA_BACKENDS_GPU_CODEGEN_FLYDSL_FUSION_H_
#define XLA_BACKENDS_GPU_CODEGEN_FLYDSL_FUSION_H_

#include "xla/backends/gpu/codegen/fusion_emitter.h"
#include "xla/backends/gpu/thunk_emitter/thunk_emitter_context.h"
#include "xla/hlo/ir/hlo_instructions.h"

namespace xla::gpu {

// Emits fusions with FusionBackendConfig.kind == kFlyDslFusionKind: FlyDSL
// compiles the fusion to a kernel, and one thunk launches it.
//
// The tiling comes from the fusion's `block_level_fusion_config`, the field
// that a Triton fusion carries it in, so that the same fusion can be given to
// either emitter by changing its kind.
class FlyDslFusion : public FusionInterface {
 public:
  FlyDslFusion() = default;

  AsyncThunkSequence Emit(ThunkEmitterContext& thunk_emitter_context,
                          const HloFusionInstruction& fusion) const final;
};

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_CODEGEN_FLYDSL_FUSION_H_
