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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_HIPDNN_FUSION_UTILS_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_HIPDNN_FUSION_UTILS_H_

#include <optional>

#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/stream_executor/device_description.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {

// The rules that decide which convolutions XLA hands to hipDNN, the graph
// library of ROCm, and in which form. hipDNN runs convolutions that are
// rewritten as fusions of kind `__cudnn$fusion`, the way cuDNN does on CUDA.
// Every other convolution on ROCm is a MIOpen custom call.
//
// This file does not depend on hipDNN: the passes that use it run in every
// build of XLA.

// Returns true if convolutions are to be compiled to hipDNN graphs: the target
// is a ROCm device and --xla_gpu_enable_hipdnn is set.
bool IsHipDnnConvFusionEnabled(const DebugOptions& debug_options,
                               const se::GpuComputeCapability& gpu_version);

// Returns true if hipDNN can run the convolution `conv` as a forward,
// backward-input or backward-filter convolution:
//   - `conv` has two operands and neither they nor the result are empty;
//   - the operands and the result have the same element type, which is F16,
//     BF16 or F32;
//   - there are one to three spatial dimensions;
//   - the window is not reversed.
// Strides, window (rhs) dilation and feature or batch groups are not
// restricted.
//
// hipDNN also requires the padding of the convolution it runs to be symmetric
// and non-negative, and has no base (lhs) dilation. That is not checked here,
// because it holds for the window `RestoreWindow` returns once
// ConvPaddingLegalization has run on a convolution with a kind.
bool IsConvSupportedByHipDnn(const HloInstruction& conv);

// The instructions that hipDNN can run in one graph with a forward convolution:
//
//   conv -> [bias_add] -> activation
struct HipDnnConvEpilogue {
  // add(conv, bias_broadcast) or add(bias_broadcast, conv). Null if the
  // activation is applied to the convolution itself, in which case
  // `bias_broadcast` and `bias` are null too.
  HloInstruction* bias_add = nullptr;
  // The broadcast of `bias` along the feature dimension of the convolution
  // result.
  HloInstruction* bias_broadcast = nullptr;
  // A rank-1 instruction with one element per output feature. It may be any
  // instruction: a hipDNN fusion gets it as a parameter.
  HloInstruction* bias = nullptr;
  // Never null. One of
  //   maximum(x, zeros) or maximum(zeros, x), where `zeros` is the broadcast
  //     of a scalar constant +0;
  //   clamp(lower, x, upper), where each bound is a scalar constant or the
  //     broadcast of one;
  // and x is `bias_add` if it is set and the convolution otherwise.
  HloInstruction* activation = nullptr;

  struct ClampBounds {
    float lower;
    float upper;
  };
  // The bounds of a clamp activation: finite, with lower <= upper. Not set if
  // the activation is a maximum.
  std::optional<ClampBounds> clamp_bounds;
};

// Returns the epilogue hipDNN can fuse with the convolution `conv`, if there is
// one. hipDNN fuses exactly `conv_fprop -> [bias] -> ReLU`, where the ReLU may
// clip. It has no engine for a bias without an activation, for an activation
// that is neither of the two above, or for an epilogue of a backward
// convolution, and it declines any graph in which an operation consumes a
// scalar constant. The match is therefore strict:
//   - `conv` has the kind FPROP and is supported by hipDNN;
//   - `conv`, and `bias_add` if there is one, are used by nothing but the next
//     instruction of the epilogue and are not the root of their computation;
//   - the bounds of a clamp are ordered: where they are not, hipDNN returns
//     `lower` for an input below `lower`, while XLA returns `upper` for every
//     input. They are also finite, because it is not known how hipDNN clips to
//     an infinite bound;
//   - nothing else is part of the epilogue. In particular a second activation,
//     such as the minimum of a ReLU6 that is written as two instructions,
//     stays outside.
// The users of `activation` are not restricted.
std::optional<HipDnnConvEpilogue> MatchHipDnnConvEpilogue(
    const HloInstruction& conv);

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_HIPDNN_FUSION_UTILS_H_
