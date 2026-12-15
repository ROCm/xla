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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_FAKE_HIPDNN_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_FAKE_HIPDNN_H_

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/rocm/hipdnn_graph_spec.pb.h"
#include "xla/stream_executor/rocm/rocm_hipdnn.h"
#include "xla/stream_executor/stream.h"

namespace xla {
namespace gpu {

// A hipDNN for tests of the compiler passes that ask hipDNN for plans. It
// needs no device and no hipDNN: a test decides which graphs "have an engine",
// and reads back what the passes asked for.
class FakeHipDnn : public se::gpu::HipDnn {
 public:
  using Planner = std::function<absl::StatusOr<se::gpu::HipDnnPlanInfo>(
      const se::gpu::HipDnnGraphSpec&, const se::gpu::HipDnnPlanRequest&)>;

  static constexpr int64_t kEngineId = 4242;
  static constexpr int64_t kDeterministicEngineId = 4343;

  // Plans every graph with one engine, or with another one when determinism
  // is required, and a workspace of `workspace_size` bytes.
  explicit FakeHipDnn(int64_t workspace_size = 0)
      : planner_([workspace_size](const se::gpu::HipDnnGraphSpec&,
                                  const se::gpu::HipDnnPlanRequest& request)
                     -> absl::StatusOr<se::gpu::HipDnnPlanInfo> {
          if (request.require_determinism) {
            return se::gpu::HipDnnPlanInfo{kDeterministicEngineId,
                                           "FAKE_ENGINE_DETERMINISTIC",
                                           workspace_size};
          }
          return se::gpu::HipDnnPlanInfo{kEngineId, "FAKE_ENGINE",
                                         workspace_size};
        }) {}

  explicit FakeHipDnn(Planner planner) : planner_(std::move(planner)) {}

  // What Info() reports. Tests change it to stand for another hipDNN stack.
  se::gpu::HipDnnInfo info{"0.6.0", "0.5.0", {"libfake_plugin.so"}};
  // If not OK, hipDNN "cannot be loaded": every call returns this.
  absl::Status unavailable;

  // What MeasureCopy() reports for every size, in milliseconds, or why the
  // device cannot be measured.
  absl::StatusOr<double> copy_ms = 0.0;

  // The graphs the passes asked plans for and compiled, in order, and the
  // sizes of the copies they asked the time of.
  std::vector<se::gpu::HipDnnGraphSpec> probed;
  std::vector<se::gpu::HipDnnPlanRequest> probe_requests;
  std::vector<se::gpu::HipDnnGraphSpec> compiled;
  std::vector<se::gpu::HipDnnPlanRequest> compile_requests;
  std::vector<int64_t> copies_measured;
  // The measurement cache MeasureCopy() was last called with.
  se::gpu::HipDnnMeasurementCache copy_cache;
  // Whether the graphs have been measured before, as far as a request that
  // only asks for what is remembered is concerned: then the planner answers
  // it, otherwise nothing is remembered. Such requests are not in `probed`
  // but here.
  bool remembers = false;
  std::vector<se::gpu::HipDnnGraphSpec> remembered_probes;

  absl::StatusOr<se::gpu::HipDnnInfo> Info() override {
    if (!unavailable.ok()) {
      return unavailable;
    }
    return info;
  }

  absl::StatusOr<se::gpu::HipDnnPlanInfo> Probe(
      const se::gpu::HipDnnGraphSpec& spec,
      const se::gpu::HipDnnPlanRequest& request) override {
    if (!unavailable.ok()) {
      return unavailable;
    }
    if (request.remembered_only) {
      remembered_probes.push_back(spec);
      if (!remembers) {
        return absl::NotFoundError("The graph has not been measured.");
      }
      return planner_(spec, request);
    }
    probed.push_back(spec);
    probe_requests.push_back(request);
    return planner_(spec, request);
  }

  absl::StatusOr<double> MeasureCopy(
      int64_t byte_size, se::DeviceAddressAllocator*,
      const se::gpu::HipDnnMeasurementCache& cache) override {
    if (!unavailable.ok()) {
      return unavailable;
    }
    copies_measured.push_back(byte_size);
    copy_cache = cache;
    return copy_ms;
  }

  absl::StatusOr<std::string> Compile(
      const se::gpu::HipDnnGraphSpec& spec,
      const se::gpu::HipDnnPlanRequest& request) override {
    if (!unavailable.ok()) {
      return unavailable;
    }
    compiled.push_back(spec);
    compile_requests.push_back(request);
    absl::StatusOr<se::gpu::HipDnnPlanInfo> plan = planner_(spec, request);
    if (!plan.ok()) {
      return plan.status();
    }
    se::gpu::HipDnnCompiledGraph compiled_graph;
    *compiled_graph.mutable_spec() = spec;
    compiled_graph.set_engine_id(plan->engine_id);
    compiled_graph.set_engine_name(plan->engine_name);
    compiled_graph.set_workspace_size(plan->workspace_size);
    compiled_graph.set_require_determinism(request.require_determinism);
    compiled_graph.set_compiled_with(info.Identity());
    return compiled_graph.SerializeAsString();
  }

  absl::StatusOr<std::unique_ptr<se::dnn::DnnGraph>> Load(
      se::Stream&, absl::string_view) override {
    return absl::UnimplementedError("FakeHipDnn does not execute graphs.");
  }

  absl::StatusOr<std::unique_ptr<const se::dnn::NormRunner>> NormRunner(
      const se::gpu::HipDnnGraphSpec&, int64_t, int64_t) override {
    return absl::UnimplementedError("FakeHipDnn does not execute graphs.");
  }

  se::gpu::HipDnnStats stats() const override {
    se::gpu::HipDnnStats stats;
    stats.plans_built = probed.size() + compiled.size();
    return stats;
  }

 private:
  Planner planner_;
};

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_FAKE_HIPDNN_H_
