/* Copyright 2017 The OpenXLA Authors.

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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_LAYOUT_ASSIGNMENT_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_LAYOUT_ASSIGNMENT_H_

#include <cstdint>
#include <initializer_list>
#include <memory>

#include "absl/status/status.h"
#include "absl/types/span.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/transforms/layout_assignment.h"
#include "xla/layout.h"
#include "xla/service/computation_layout.h"
#include "xla/stream_executor/device_description.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {

// GPU-specific layout assignment pass which preassigns layouts to satisfy
// layout constraints for operands and results of library calls.
class GpuLayoutAssignment : public LayoutAssignment {
 public:
  GpuLayoutAssignment(ComputationLayout* entry_computation_layout,
                      const se::GpuComputeCapability& gpu_version,
                      const se::DeviceDescription& device_description)
      : LayoutAssignment(entry_computation_layout),
        gpu_version_(gpu_version),
        device_description_(device_description) {}
  ~GpuLayoutAssignment() override = default;

 protected:
  absl::Status AddBackendConstraints(LayoutConstraints* constraints) override;

 private:
  absl::Status AddBackendConstraintsToDnnConvCustomCall(
      HloCustomCallInstruction* instr, LayoutConstraints* constraints);

  absl::Status AddBackendConstraintsToConvolution(
      HloConvolutionInstruction* conv, LayoutConstraints* constraints);

  // Whether `conv`, a convolution that hipDNN may run on a ROCm device and
  // whose restored dimension numbers are `dnums`, keeps the channels-last
  // layout its tensors have in the program instead of being moved to the
  // channels-first layout convolutions otherwise get on ROCm.
  //
  // hipDNN's engines run the convolutions of dense networks faster
  // channels-last than channels-first (most of all with 16-bit floats and
  // with strides), and nothing has to be transposed around them. Grouped and
  // depthwise convolutions are the exception: they are slower channels-last.
  // A program normally uses one layout throughout, and a layout change
  // between two convolutions costs more than either layout gains, so the
  // decision is made for the module: its channels-last convolutions stay
  // channels-last if none of its convolutions is grouped.
  //
  // This is one of the choices a compilation only makes where it measures
  // what it commits to (IsHipDnnMeasurementEnabled): the convolution engines
  // do not fuse an epilogue well channels-last, which a measurement notices
  // and a compilation without one cannot.
  bool HipDnnKeepsChannelsLast(const HloConvolutionInstruction& conv,
                               const ConvolutionDimensionNumbers& dnums);

  // Whether `module` has a convolution with more than one feature or batch
  // group, as an instruction or as a DNN-library custom call.
  bool ModuleHasGroupedConvolution(const HloModule& module);

  // dim_groups are ordered from major to minor dimensions.
  absl::Status SetOperandMajorToMinorLayout(
      const HloInstruction* instruction, int64_t operand,
      std::initializer_list<absl::Span<const int64_t>> dim_groups,
      bool mandatory = true);

  absl::Status SetDotOperandLayout(
      const HloInstruction* instruction, int64_t operand,
      absl::Span<const int64_t> batch_dims,
      absl::Span<const int64_t> contracting_dims,
      absl::Span<const int64_t> non_contracting_dims, bool mandatory = true);

  absl::Status SetDotOperandLayoutToMinorContracting(
      const HloInstruction* instruction, int64_t operand,
      absl::Span<const int64_t> batch_dims,
      absl::Span<const int64_t> contracting_dims,
      absl::Span<const int64_t> noncontracting_dims);

  absl::Status SetDotLayout(const HloInstruction* instruction,
                            LayoutConstraints* constraints);

  bool PropagateReductionLayoutToOperand(const HloInstruction* user) override;

  std::unique_ptr<Layout> ChooseOperandLayoutFromOutputLayout(
      const Layout& output_layout, const HloInstruction* instruction,
      int64_t operand_no) override;

  std::unique_ptr<Layout> ChooseOutputLayoutFromOperandLayout(
      const Layout& operand_layout, const HloInstruction* user,
      int64_t operand_no) override;

  absl::Status AddDotBackendConstraints(LayoutConstraints* constraints,
                                        HloDotInstruction* instruction);

  absl::Status AddScaledDotBackendConstraints(
      LayoutConstraints* constraints, HloScaledDotInstruction* instruction);

  const se::GpuComputeCapability gpu_version_;
  const se::DeviceDescription& device_description_;
  // The module ModuleHasGroupedConvolution() last looked at, and its answer.
  const HloModule* grouped_convolution_module_ = nullptr;
  bool has_grouped_convolution_ = false;
};

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_LAYOUT_ASSIGNMENT_H_
