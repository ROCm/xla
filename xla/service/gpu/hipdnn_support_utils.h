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

#ifndef XLA_SERVICE_GPU_HIPDNN_SUPPORT_UTILS_H_
#define XLA_SERVICE_GPU_HIPDNN_SUPPORT_UTILS_H_

#include <optional>
#include <vector>

#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/stream_executor/device_description.h"
#include "xla/xla.pb.h"

// What the compiler has to know about hipDNN, the graph-based DNN library of
// ROCm. hipDNN takes the place that the graph API of cuDNN has on CUDA
// devices: the same passes produce the same cuDNN fusions and custom calls,
// which are then compiled with hipDNN. Nothing here needs hipDNN to be built.

namespace xla {
namespace gpu {

// Returns whether hipDNN is used on a device with the given compute
// capability: the device is a ROCm device, the debug options ask for hipDNN
// (xla_gpu_enable_hipdnn) and they allow binary libraries.
//
// This is the one switch for hipDNN. It is read while compiling alone: an
// executable carries what was decided with it.
bool IsHipDnnEnabled(const DebugOptions& debug_options,
                     const se::GpuComputeCapability& gpu_version);

// Returns whether the convolutions that have a kind are compiled as cuDNN
// fusions (kCuDnnFusionKind) on a device with the given compute capability:
// if the debug options ask for it (xla_gpu_experimental_enable_conv_fusion),
// or if hipDNN is used, which runs convolutions in no other form.
bool IsConvFusionEnabled(const DebugOptions& debug_options,
                         const se::GpuComputeCapability& gpu_version);

// Returns whether hipDNN supports `conv`, a convolution that has not been
// assigned a kind, as a forward or a backward convolution.
//
// This is what decides which library runs a convolution on a ROCm device
// where hipDNN is used: hipDNN if it returns true, MIOpen otherwise.
bool IsConvSupportedByHipDnn(const HloInstruction& conv);

// The instructions that hipDNN runs in one graph with a forward convolution:
//
//   conv -> [bias_add] -> activation
struct HipDnnConvEpilogue {
  // add(conv, bias_broadcast) or add(bias_broadcast, conv). Null if the
  // activation is applied to the convolution itself: `bias_broadcast` and
  // `bias` are null then as well.
  HloInstruction* bias_add = nullptr;
  // The broadcast of `bias` along the feature dimension of the result of the
  // convolution.
  HloInstruction* bias_broadcast = nullptr;
  // An instruction of rank one, with one element for each output feature. It
  // may be any instruction: a fusion gets it as a parameter.
  HloInstruction* bias = nullptr;
  // Never null. One of
  //   maximum(x, zeros) or maximum(zeros, x), where `zeros` is the broadcast
  //     of a scalar constant zero;
  //   clamp(lower, x, upper), where each bound is a scalar constant or the
  //     broadcast of one;
  // and x is `bias_add` if it is set and the convolution otherwise.
  HloInstruction* activation = nullptr;

  struct ClampBounds {
    float lower;
    float upper;
  };
  // The bounds of a clamp: finite, with lower <= upper. Not set if the
  // activation is a maximum.
  std::optional<ClampBounds> clamp_bounds;

  // Returns the instructions that a fusion of the convolution with the
  // epilogue has in addition to the convolution, each after its operands: the
  // broadcast of the bias and the addition of it, the constants of the
  // activation with their broadcasts, and the activation. `bias` is not among
  // them.
  std::vector<HloInstruction*> FusedInstructions() const;
};

// Returns what hipDNN runs in one graph with the convolution `conv`, which
// has a kind, if there is something. hipDNN runs exactly
// `conv_fprop -> [bias] -> ReLU`, where the ReLU may clip. It has no engine
// for a bias without an activation, for another activation, or for what
// follows a backward convolution, and it declines a graph in which an
// operation reads a constant. The match is therefore strict:
//   - `conv` has the kind FPROP, and one type for its operands and its
//     result, which is F16, BF16 or F32;
//   - `conv`, and `bias_add` if there is one, are used by the next instruction
//     of the epilogue alone and are not the root of their computation;
//   - the bounds of a clamp are finite and ordered: where they are not
//     ordered, hipDNN returns `lower` for an input below `lower`, and HLO
//     returns `upper` for every input;
//   - nothing else is part of the epilogue. In particular a second
//     activation, such as the minimum of a ReLU6 that is written as two
//     instructions, stays outside.
// The users of `activation` are not restricted.
std::optional<HipDnnConvEpilogue> MatchHipDnnConvEpilogue(
    const HloInstruction& conv);

// Returns the first instruction of `module` that is compiled into a graph of
// the DNN library and run from it, or null if there is none: a cuDNN fusion,
// or a cuDNN custom call for fused attention or for a block scaled dot. On a
// ROCm device these are the instructions that need hipDNN.
const HloInstruction* FindDnnGraphInstruction(const HloModule& module);

}  // namespace gpu
}  // namespace xla

#endif  // XLA_SERVICE_GPU_HIPDNN_SUPPORT_UTILS_H_
