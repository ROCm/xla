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

#include "xla/stream_executor/rocm/hip_dnn.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/casts.h"
#include "absl/base/optimization.h"
#include "absl/base/thread_annotations.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/escaping.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "third_party/cudnn_frontend/include/cudnn_frontend.h"
#include "rocm/include/hip/hip_runtime.h"
#include "xla/stream_executor/activate_context.h"
#include "xla/stream_executor/cuda/cudnn_frontend_helpers.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/engine_options.h"
#include "xla/stream_executor/gpu/cudnn_graph.h"
#include "xla/stream_executor/platform/initialize.h"
#include "xla/stream_executor/plugin_registry.h"
#include "xla/stream_executor/rocm/hip_dnn_graph.pb.h"
#include "xla/stream_executor/rocm/hipdnn_api_wrappers.h"
#include "xla/stream_executor/rocm/rocm_dnn.h"
#include "xla/stream_executor/rocm/rocm_platform_id.h"
#include "xla/stream_executor/rocm/rocm_status.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/platform/errors.h"

namespace stream_executor {
namespace gpu {

namespace {

// File name of the hipDNN engine plugin that provides the MIOpen engines,
// which run the convolutions.
constexpr absl::string_view kMIOpenEnginePlugin = "libmiopen_plugin.so";

// The version of HipDnnGraphProto that is written, and the only one that is
// read.
constexpr int32_t kSerializedGraphFormatVersion = 1;

// Destroys the private stream of a compilation handle.
void DestroyCompilationStream(hipStream_t stream) {
  const hipError_t result = hipStreamDestroy(stream);
  if (result != hipSuccess) {
    LOG(ERROR) << "Failed to destroy the hipDNN compilation stream: "
               << ToString(result);
  }
}

// RAII wrapper for all calls to hipDNN with a hipDNN handle argument.
//
// See HipDnnAccess::GetHandle() and HipDnnAccess::GetCompilationHandle() for
// details.
class HipDnnHandle {
 public:
  // Takes ownership of the lock to access hipDNN using handle.
  HipDnnHandle(StreamExecutor* executor, std::unique_ptr<absl::MutexLock> lock,
               cudnnHandle_t handle)
      : context_(executor->Activate()),
        lock_(std::move(lock)),
        handle_(handle) {}

  HipDnnHandle(HipDnnHandle&& other) noexcept = default;
  HipDnnHandle& operator=(HipDnnHandle&&) = delete;
  HipDnnHandle(const HipDnnHandle&) = delete;
  HipDnnHandle& operator=(const HipDnnHandle&) = delete;

  // Returns hipDNN handle. To be passed directly to hipDNN APIs, don't keep
  // a copy.
  cudnnHandle_t handle() const { return handle_; }

 private:
  std::unique_ptr<ActivateContext> context_;
  std::unique_ptr<absl::MutexLock> lock_;
  cudnnHandle_t handle_;  // Not owned.
};

}  // namespace

// Wraps the hipDNN handles of a device and provides access to them through
// HipDnnHandle instances, which also lock a mutex, acquire the ROCm context,
// and set the stream that hipDNN should use to enqueue any work.
//
// hipDNN: unlike CudnnAccess, this creates its handles at the first call that
// asks for one, not when the DNN support is created. XLA is built with hipDNN
// wherever the ROCm toolkit has it, but uses it only on request, and a process
// that does not use hipDNN must not load it.
//
// Note: HipDnnSupport::hipdnn_ should be the only instantiation of this class.
class HipDnnAccess {
 public:
  HipDnnAccess() = default;

  ~HipDnnAccess() {
    const cudnnHandle_t handle = handle_;
    const cudnnHandle_t compilation_handle = compilation_handle_;
    const absl::Status status =
        rocm::CatchHipDnnExceptions([&]() -> absl::Status {
          if (handle) {
            cudnnDestroy(handle);
          }
          if (compilation_handle) {
            cudnnDestroy(compilation_handle);
          }
          return absl::OkStatus();
        });
    if (!status.ok()) {
      LOG(ERROR) << "Failed to destroy the hipDNN handles: " << status;
    }
    if (private_stream_) {
      DestroyCompilationStream(private_stream_);
    }
  }

  // Creates the handles for the device of `executor` at the first call,
  // loading hipDNN if it is not loaded. Every later call returns the outcome
  // of the first: hipDNN does not try to load its backend library twice.
  //
  // The outcome is an error if hipDNN cannot be loaded, if it cannot create a
  // handle on the device, or if it did not load the MIOpen engines, without
  // which it runs no convolution.
  absl::Status Initialize(StreamExecutor* executor) {
    absl::MutexLock lock(init_mutex_);
    if (!init_status_.has_value()) {
      init_status_ = CreateHandles(executor);
      if (!init_status_->ok()) {
        LOG(ERROR) << *init_status_;
      }
    }
    return *init_status_;
  }

  // Creates a HipDnnHandle instance for stream.
  //
  // hipDNN API calls using the same handle instance need to be serialized
  // across threads. This is guaranteed by HipDnnHandle instances locking the
  // mutex owned by this class.
  //
  // hipDNN enqueues the work of a graph on the HIP stream that the handle is
  // bound to. The HipDnnHandle instance acquires the executor's ROCm context
  // and sets hipDNN to use the provided stream.
  //
  // The stream argument may be null, which translates to the null stream.
  // The null stream synchronizes with all other streams and it is therefore a
  // bad idea (performance wise) to call any hipDNN APIs that enqueue work in
  // the stream.
  //
  // hipDNN: this is the only handle that a graph may be executed through. The
  // first execution of a plan ties the plan to the handle it is given, and
  // executing the plan through another handle fails from then on. Binding the
  // handle to another stream does not undo that.
  absl::StatusOr<HipDnnHandle> GetHandle(StreamExecutor* executor,
                                         Stream* stream) {
    ABSL_RETURN_IF_ERROR(Initialize(executor));
    auto lock = std::make_unique<absl::MutexLock>(&mutex_);
    mutex_.AssertHeld();
    hipStream_t hip_stream =
        stream ? static_cast<hipStream_t>(
                     stream->platform_specific_handle().stream)
               : nullptr;
    HipDnnHandle hipdnn(executor, std::move(lock), handle_);
    if (!current_stream_ || hip_stream != *current_stream_) {
      ABSL_RETURN_IF_ERROR(rocm::CatchHipDnnExceptions([&] {
        return rocm::ToStatus(cudnnSetStream(hipdnn.handle(), hip_stream),
                              "Failed to set hipDNN stream.");
      }));
      current_stream_ = hip_stream;
    }
    return hipdnn;
  }

  // Creates a HipDnnHandle instance for the compilation handle, which is used
  // to build and deserialize hipDNN graphs and execution plans.
  //
  // The handle is bound to a private stream for all compilation related
  // tasks, as the cuDNN compilation handle is.
  //
  // hipDNN: some of the frontend calls that build a plan take no handle,
  // because a graph stays with the handle that its operation graph was built
  // with or that it was deserialized with. Those calls need this handle to be
  // held all the same: it keeps the threads that compile from using the handle
  // at the same time, and it activates the ROCm context.
  absl::StatusOr<HipDnnHandle> GetCompilationHandle(StreamExecutor* executor) {
    ABSL_RETURN_IF_ERROR(Initialize(executor));
    auto lock = std::make_unique<absl::MutexLock>(compilation_mutex_);
    compilation_mutex_.AssertHeld();
    HipDnnHandle hipdnn(executor, std::move(lock), compilation_handle_);
    if (private_stream_ == nullptr) {
      hipStream_t stream;
      ABSL_RETURN_IF_ERROR(
          ToStatus(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking),
                   "Failed to create the hipDNN compilation stream"));
      const absl::Status status = rocm::CatchHipDnnExceptions([&] {
        return rocm::ToStatus(cudnnSetStream(hipdnn.handle(), stream),
                              "Failed to set hipDNN compilation stream.");
      });
      if (!status.ok()) {
        DestroyCompilationStream(stream);
        return status;
      }
      private_stream_ = stream;
    }
    return hipdnn;
  }

  void NotifyStreamDestroyed(Stream* stream) {
    hipStream_t hip_stream =
        static_cast<hipStream_t>(stream->platform_specific_handle().stream);
    absl::MutexLock lock(mutex_);
    if (current_stream_ && hip_stream == *current_stream_) {
      current_stream_.reset();
    }
  }

 private:
  // The counterpart of the handle creation in CudnnSupport::Init().
  absl::Status CreateHandles(StreamExecutor* executor)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(init_mutex_) {
    if (executor == nullptr) {
      return absl::InternalError("No stream executor provided.");
    }
    // hipDNN: there is no version check as for cuDNN here. The frontend checks
    // the version of the backend library when it loads it.
    ABSL_RETURN_IF_ERROR(rocm::LoadHipDnn());
    std::unique_ptr<ActivateContext> context = executor->Activate();

    cudnnHandle_t handle = nullptr;
    cudnnHandle_t compilation_handle = nullptr;
    auto destroy_handles = [&] {
      if (handle) {
        cudnnDestroy(handle);
      }
      if (compilation_handle) {
        cudnnDestroy(compilation_handle);
      }
    };
    const absl::Status status =
        rocm::CatchHipDnnExceptions([&]() -> absl::Status {
          ABSL_RETURN_IF_ERROR(rocm::ToStatus(cudnnCreate(&handle)));
          ABSL_RETURN_IF_ERROR(
              rocm::ToStatus(cudnnCreate(&compilation_handle)));

          // hipDNN: a handle does not mean that there is an engine. hipDNN
          // loads its engines as plugins when it creates a handle, and skips a
          // plugin that is missing or that it cannot load without an error.
          // Without the MIOpen engines it supports no convolution, and says so
          // for each graph in the words that it has for a graph that its
          // engines decline.
          ABSL_ASSIGN_OR_RETURN(const std::vector<std::string> plugins,
                                rocm::GetLoadedHipDnnEnginePlugins(handle));
          if (!absl::c_linear_search(plugins, kMIOpenEnginePlugin)) {
            return absl::FailedPreconditionError(absl::StrCat(
                "it did not load its MIOpen engine plugin (",
                kMIOpenEnginePlugin, "), without which it runs no ",
                "convolution. The engine plugins it loaded: [",
                absl::StrJoin(plugins, ", "), "]."));
          }
          VLOG(1) << "hipDNN engine plugins: " << absl::StrJoin(plugins, ", ");
          return absl::OkStatus();
        });
    if (!status.ok()) {
      rocm::CatchHipDnnExceptions([&]() -> absl::Status {
        destroy_handles();
        return absl::OkStatus();
      }).IgnoreError();
      return absl::FailedPreconditionError(absl::StrCat(
          "hipDNN is not usable on device ", executor->device_ordinal(), ": ",
          status.message(), "\n", rocm::HipDnnInstallationHint()));
    }

    {
      absl::MutexLock lock(mutex_);
      handle_ = handle;
    }
    {
      absl::MutexLock lock(compilation_mutex_);
      compilation_handle_ = compilation_handle;
    }
    return absl::OkStatus();
  }

  // Guards the creation of the handles.
  absl::Mutex init_mutex_;

  // The outcome of the creation of the handles, once it was attempted.
  std::optional<absl::Status> init_status_ ABSL_GUARDED_BY(init_mutex_);

  // Guards current_stream_ and the enqueueing of hipDNN operations via the
  // handle_ below.
  absl::Mutex mutex_;

  // If set, indicates the stream currently active on handle_, to avoid the
  // overhead of re-setting the same stream unnecessarily.
  std::optional<hipStream_t> current_stream_ ABSL_GUARDED_BY(mutex_);

  // hipDNN library handle.
  cudnnHandle_t handle_ ABSL_GUARDED_BY(mutex_) = nullptr;  // Owned.

  // Guards the use of compilation_handle_ below. Separate from mutex_ so that
  // compilation doesn't block execution.
  absl::Mutex compilation_mutex_;

  // Shared compilation handle for all threads calling GetCompilationHandle().
  cudnnHandle_t compilation_handle_ ABSL_GUARDED_BY(compilation_mutex_) =
      nullptr;  // Owned.

  // Private stream bound to compilation_handle_, see GetCompilationHandle().
  hipStream_t private_stream_ ABSL_GUARDED_BY(compilation_mutex_) =
      nullptr;  // Owned.
};

HipDnnSupport::HipDnnSupport(StreamExecutor* parent)
    : MIOpenSupport(parent),
      parent_(parent),
      hipdnn_(std::make_unique<HipDnnAccess>()) {}

HipDnnSupport::~HipDnnSupport() = default;

void HipDnnSupport::NotifyStreamDestroyed(Stream* stream) /* override */ {
  MIOpenSupport::NotifyStreamDestroyed(stream);
  hipdnn_->NotifyStreamDestroyed(stream);
}

absl::Status HipDnnSupport::CheckAvailable() const {
  return hipdnn_->Initialize(parent_);
}

absl::Status CheckHipDnnAvailable(dnn::DnnSupport* dnn_support) {
  if (dnn_support == nullptr) {
    return absl::UnimplementedError("hipDNN cannot be used without a device.");
  }
  return absl::down_cast<HipDnnSupport*>(dnn_support)->CheckAvailable();
}

// What hipDNN needs with a graph in addition to the frontend graph.
struct CudnnGraph::BackendState {
  // The execution plan of a graph.
  struct ExecutionPlan {
    // The name of the plan, which is the name of its engine.
    std::string name;
    // The size in bytes of the workspace that the plan needed when it was
    // compiled.
    int64_t workspace_size = 0;
  };

  // The DNN support of the device that the operation graph of the graph was
  // built on, by Prepare() or by HipDnnSupport::DeserializeGraph(). Null
  // before. From then on the graph is on the compilation handle of that DNN
  // support, and may be used and destroyed only while that handle is held.
  const HipDnnSupport* support = nullptr;

  // Whether the plans of the graph are to be deterministic.
  bool require_determinism = false;

  // The plan that Build() built. For a deserialized graph, the plan that was
  // built when the graph was compiled: the plan that was built in its place
  // has the same name, and needs no more workspace.
  std::optional<ExecutionPlan> plan;
};

namespace {

// Selects the plan of the engine `plan.name` among the plans of `graph`, which
// came back from deserialization without one, and builds it so that it needs
// no more than the workspace it was compiled with.
//
// hipDNN: that a deserialized graph has no plan is the rule. hipDNN serializes
// a plan only for an engine that supports it, and the engines that XLA's
// graphs run on do not.
absl::Status RebuildExecutionPlan(
    cudnn_frontend::graph::Graph& graph, cudnnHandle_t handle,
    const CudnnGraph::BackendState::ExecutionPlan& plan,
    bool require_determinism) {
  namespace fe = cudnn_frontend;

  // The plans are enumerated as they were when the graph was compiled, and
  // the one that was built then is selected by its name: the order of the
  // plans is a ranking, which can differ from the ranking at that time.
  RETURN_IF_CUDNN_FRONTEND_ERROR(
      graph.create_execution_plans({fe::HeurMode_t::A}));
  if (require_determinism) {
    graph.deselect_numeric_notes({fe::NumericalNote_t::NONDETERMINISTIC});
  }
  RETURN_IF_CUDNN_FRONTEND_ERROR(graph.check_support(handle));
  std::optional<int64_t> plan_id;
  std::vector<std::string> plan_names;
  for (int64_t i = 0; i < graph.get_execution_plan_count(); ++i) {
    std::string name;
    RETURN_IF_CUDNN_FRONTEND_ERROR(graph.get_plan_name_at_index(i, name));
    if (name == plan.name && !plan_id.has_value()) {
      plan_id = i;
    }
    plan_names.push_back(std::move(name));
  }
  if (!plan_id.has_value()) {
    return absl::FailedPreconditionError(absl::StrCat(
        "hipDNN has no execution plan '", plan.name,
        "' for a deserialized graph, which is the plan that the graph was "
        "compiled with. The plans it has: [",
        absl::StrJoin(plan_names, ", "),
        "]. The graph has to be compiled again."));
  }
  RETURN_IF_CUDNN_FRONTEND_ERROR(graph.build_plan_at_index(handle, *plan_id));

  // The plan that is built now can need another workspace than the plan that
  // was compiled: for a convolution, MIOpen derives the size from the state of
  // its find database. It has to fit the workspace that was allocated when the
  // graph was compiled, because the engines take the workspace they are given
  // to be large enough.
  int64_t workspace_size = 0;
  RETURN_IF_CUDNN_FRONTEND_ERROR(graph.get_workspace_size(workspace_size));
  if (workspace_size <= plan.workspace_size) {
    return absl::OkStatus();
  }

  // Build the plan again with the workspace of its engine limited. (The
  // filter that the API has for this, deselect_workspace_greater_than(), does
  // not serve: hipDNN applies it to an estimate that exceeds what the plans
  // need.) The engines that have a workspace have a knob for its size.
  VLOG(1) << "The hipDNN execution plan '" << plan.name
          << "' of a deserialized graph needs a workspace of " << workspace_size
          << " bytes, more than the " << plan.workspace_size
          << " bytes it was compiled with; building it with a limit.";
  int64_t engine_count = 0;
  RETURN_IF_CUDNN_FRONTEND_ERROR(graph.get_engine_count(engine_count));
  for (int64_t engine = 0; engine < engine_count; ++engine) {
    std::vector<fe::Knob> knobs;
    if (graph.get_knobs_for_engine(engine, knobs).is_bad()) {
      continue;
    }
    const auto knob = absl::c_find_if(knobs, [](const fe::Knob& knob) {
      return knob.type == fe::KnobType_t::WORKSPACE;
    });
    if (knob == knobs.end() || knob->minValue > plan.workspace_size) {
      continue;
    }
    // The engine refuses a value outside of the range of the knob, or off its
    // stride.
    int64_t limit = std::min<int64_t>(plan.workspace_size, knob->maxValue);
    if (knob->stride > 1) {
      limit -= (limit - knob->minValue) % knob->stride;
    }
    if (graph
            .create_execution_plan(engine, {{fe::KnobType_t::WORKSPACE, limit}})
            .is_bad()) {
      continue;
    }
    std::string name;
    if (graph.get_plan_name_at_index(0, name).is_bad() || name != plan.name) {
      continue;
    }
    RETURN_IF_CUDNN_FRONTEND_ERROR(graph.check_support(handle));
    RETURN_IF_CUDNN_FRONTEND_ERROR(graph.build_plans(handle));
    RETURN_IF_CUDNN_FRONTEND_ERROR(graph.get_workspace_size(workspace_size));
    if (workspace_size <= plan.workspace_size) {
      return absl::OkStatus();
    }
    break;
  }
  return absl::FailedPreconditionError(absl::StrFormat(
      "The hipDNN execution plan '%s' of a deserialized graph needs a "
      "workspace of %d bytes, more than the %d bytes that the graph was "
      "compiled with, and could not be built with less. The workspace of a "
      "plan depends on the state of MIOpen's find database, which differs "
      "from the state it had then: the graph has to be compiled again.",
      plan.name, workspace_size, plan.workspace_size));
}

}  // namespace

absl::StatusOr<std::unique_ptr<dnn::DnnGraph>> HipDnnSupport::DeserializeGraph(
    Stream& stream, absl::string_view serialized_data,
    const std::optional<dnn::DnnGraphTargetDevice>& target_device) const {
  // hipDNN: `serialized_data` is not what hipDNN serialized but a
  // HipDnnGraphProto around it, see CudnnGraph::Serialize(). `target_device`
  // has no use: hipDNN has no device properties to compile a graph for.
  HipDnnGraphProto proto;
  if (!proto.ParseFromString(serialized_data)) {
    return absl::InvalidArgumentError(
        "Malformed serialized hipDNN graph: it is not a HipDnnGraphProto.");
  }
  if (proto.format_version() != kSerializedGraphFormatVersion) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Unsupported serialized hipDNN graph: its format has version ",
        proto.format_version(), ", this build of XLA reads version ",
        kSerializedGraphFormatVersion, "."));
  }
  // Every field is written, the last one included: a serialized graph that
  // was cut short is not taken for a whole one.
  if (!proto.has_graph() || proto.graph().empty() || !proto.has_plan_name() ||
      proto.plan_name().empty() || !proto.has_workspace_size() ||
      proto.workspace_size() < 0 || !proto.has_require_determinism()) {
    return absl::InvalidArgumentError(
        "Malformed serialized hipDNN graph: it has no graph, no execution "
        "plan, no valid workspace size, or no determinism.");
  }
  auto backend_state = std::make_unique<CudnnGraph::BackendState>();
  backend_state->support = this;
  backend_state->require_determinism = proto.require_determinism();
  backend_state->plan = CudnnGraph::BackendState::ExecutionPlan{
      proto.plan_name(), proto.workspace_size()};

  // Deserializing a graph builds its plan. Use the compilation handle, with
  // its private stream, to avoid race conditions, as for cuDNN.
  ABSL_ASSIGN_OR_RETURN(HipDnnHandle hipdnn,
                        hipdnn_->GetCompilationHandle(stream.parent()));
  return rocm::CatchHipDnnExceptions(
      [&]() -> absl::StatusOr<std::unique_ptr<dnn::DnnGraph>> {
        // If the graph cannot be completed, it is destroyed here, while the
        // handle that it is on is held. See ~CudnnGraph().
        cudnn_frontend::graph::Graph graph;
        const std::vector<uint8_t> serialized_bytes(proto.graph().begin(),
                                                    proto.graph().end());
        RETURN_IF_CUDNN_FRONTEND_ERROR(
            graph.deserialize(hipdnn.handle(), serialized_bytes));
        if (graph.get_execution_plan_count() == 0) {
          ABSL_RETURN_IF_ERROR(
              RebuildExecutionPlan(graph, hipdnn.handle(), *backend_state->plan,
                                   backend_state->require_determinism));
        } else {
          // The engine of the plan serialized it with the graph.
          int64_t workspace_size = 0;
          RETURN_IF_CUDNN_FRONTEND_ERROR(
              graph.get_workspace_size(workspace_size));
          if (workspace_size > backend_state->plan->workspace_size) {
            return absl::FailedPreconditionError(absl::StrFormat(
                "The execution plan of a deserialized hipDNN graph needs a "
                "workspace of %d bytes, more than the %d bytes that the "
                "graph was compiled with.",
                workspace_size, backend_state->plan->workspace_size));
          }
        }
        return std::make_unique<CudnnGraph>(std::move(graph),
                                            std::move(backend_state));
      });
}

bool SupportsDevicelessCudnnCompilation() {
  // hipDNN: there is no deviceless mode. hipDNN selects engines for, and
  // builds plans on, the device of a handle.
  return false;
}

absl::Status WithCudnnFrontend(absl::FunctionRef<absl::Status()> fn) {
  // hipDNN: the frontend loads the backend library at its first call, which
  // can be one that describes a graph.
  ABSL_RETURN_IF_ERROR(rocm::LoadHipDnn());
  return rocm::CatchHipDnnExceptions(fn);
}

CudnnGraph::CudnnGraph(cudnn_frontend::graph::Graph&& graph)
    : CudnnGraph(std::move(graph), std::make_unique<BackendState>()) {}

CudnnGraph::CudnnGraph(cudnn_frontend::graph::Graph&& graph,
                       std::unique_ptr<BackendState> backend_state)
    : graph_(std::move(graph)), backend_state_(std::move(backend_state)) {}

CudnnGraph::CudnnGraph(CudnnGraph&& other) noexcept
    : graph_(std::move(other.graph_)),
      force_tensor_ir_(other.force_tensor_ir_),
      dropout_rng_seed_(other.dropout_rng_seed_),
      current_dropout_rng_offset_(std::move(other.current_dropout_rng_offset_)),
      dropout_rng_offset_increment_(other.dropout_rng_offset_increment_),
      // hipDNN: `other` is left without the state, and so without a graph
      // that its destructor would have to destroy.
      backend_state_(std::move(other.backend_state_)) {}

CudnnGraph::~CudnnGraph() {
  if (backend_state_ == nullptr || backend_state_->support == nullptr) {
    // The graph was moved from, or was never built on a device: nothing of it
    // is on a hipDNN handle.
    return;
  }
  // hipDNN: the operation graph and the plans of the graph are on the
  // compilation handle of the DNN support, which no two threads may use at the
  // same time, and destroying them is a use of it. The handle is held until
  // `graph` is destroyed, which is what destroys them: graph_ is left empty.
  const HipDnnSupport& support = *backend_state_->support;
  absl::StatusOr<HipDnnHandle> hipdnn =
      support.hipdnn_->GetCompilationHandle(support.parent_);
  if (!hipdnn.ok()) {
    LOG(ERROR) << "Destroying a hipDNN graph without the compilation handle of "
                  "its device: "
               << hipdnn.status();
  }
  const absl::Status status = rocm::CatchHipDnnExceptions([&] {
    cudnn_frontend::graph::Graph graph(std::move(graph_));
    return absl::OkStatus();
  });
  if (!status.ok()) {
    LOG(ERROR) << "Failed to destroy a hipDNN graph: " << status;
  }
}

absl::Status CudnnGraph::Prepare(dnn::DnnSupport* dnn_support,
                                 const DeviceDescription& gpu_device_info,
                                 const EngineOptions& engine_options) {
  if (dnn_support == nullptr) {
    // hipDNN: there is no deviceless mode. hipDNN selects engines for, and
    // builds plans on, the device of a handle.
    return absl::UnimplementedError(
        "hipDNN graphs cannot be prepared without a device.");
  }
  if (engine_options.require_command_buffer) {
    // hipDNN: a graph cannot be recorded into a command buffer, see
    // SupportsExplicitCommandBufferConstruction().
    return absl::UnimplementedError(
        "hipDNN graphs cannot be recorded into command buffers.");
  }
  const HipDnnSupport& hipdnn_support =
      *absl::down_cast<HipDnnSupport*>(dnn_support);
  ABSL_ASSIGN_OR_RETURN(
      HipDnnHandle hipdnn,
      hipdnn_support.hipdnn_->GetCompilationHandle(hipdnn_support.parent_));
  // From here on the graph is on the compilation handle, see ~CudnnGraph().
  backend_state_->support = &hipdnn_support;
  backend_state_->require_determinism = engine_options.require_determinism;
  backend_state_->plan.reset();
  absl::Status status = rocm::CatchHipDnnExceptions([&]() -> absl::Status {
    RETURN_IF_CUDNN_FRONTEND_ERROR(graph_.validate());
    RETURN_IF_CUDNN_FRONTEND_ERROR(
        graph_.build_operation_graph(hipdnn.handle()));
    RETURN_IF_CUDNN_FRONTEND_ERROR(
        graph_.create_execution_plans({cudnn_frontend::HeurMode_t::A}));
    // hipDNN: of the engine options, only determinism has a meaning. The
    // version of the streaming multiprocessor is not set, there is none. No
    // engine down-converts its inputs, as TF32 does, and none is a TensorIR
    // engine.
    if (engine_options.require_determinism) {
      graph_.deselect_numeric_notes(
          {cudnn_frontend::NumericalNote_t::NONDETERMINISTIC});
    }
    RETURN_CUDNN_FRONTEND_STATUS(graph_.check_support(hipdnn.handle()));
  });
  if (!status.ok()) {
    // hipDNN: a graph that no engine takes is reported in few words. Why each
    // engine declines it is in the log of hipDNN.
    tsl::errors::AppendToMessage(
        &status,
        "\nRun with HIPDNN_LOG_LEVEL=info to have hipDNN log what its engines "
        "decline a graph for.");
  }
  return status;
}

absl::Status CudnnGraph::Build(dnn::DnnSupport* dnn_support,
                               const DeviceDescription& gpu_device_info,
                               const std::optional<int64_t> plan_id) {
  if (dnn_support == nullptr) {
    return absl::UnimplementedError(
        "hipDNN execution plans cannot be built without a device.");
  }
  const HipDnnSupport& hipdnn_support =
      *absl::down_cast<HipDnnSupport*>(dnn_support);
  ABSL_ASSIGN_OR_RETURN(
      HipDnnHandle hipdnn,
      hipdnn_support.hipdnn_->GetCompilationHandle(hipdnn_support.parent_));
  return rocm::CatchHipDnnExceptions([&]() -> absl::Status {
    backend_state_->plan.reset();
    if (plan_id.has_value()) {
      RETURN_IF_CUDNN_FRONTEND_ERROR(
          graph_.build_plan_at_index(hipdnn.handle(), *plan_id));
    } else {
      RETURN_IF_CUDNN_FRONTEND_ERROR(graph_.build_plans(hipdnn.handle()));
    }
    // hipDNN: record the name and the workspace size of the plan, which is
    // what it takes to build the plan again, see Serialize().
    BackendState::ExecutionPlan plan;
    RETURN_IF_CUDNN_FRONTEND_ERROR(graph_.get_plan_name(plan.name));
    RETURN_IF_CUDNN_FRONTEND_ERROR(
        graph_.get_workspace_size(plan.workspace_size));
    backend_state_->plan = std::move(plan);
    return absl::OkStatus();
  });
}

CudnnGraph::VariantPack CudnnGraph::PackOperands(
    absl::Span<DeviceAddressBase> operands, DeviceAddressBase& workspace,
    std::optional<int64_t> local_device_ordinal) const {
  CudnnGraph::VariantPack tensor_to_ptr_map;
  absl::Span<DeviceAddressBase> operands_without_workspace = operands;
  // hipDNN: whether the last operand is the workspace goes by the workspace
  // size of the plan that was compiled, which the operands were laid out for,
  // not by graph_.get_workspace_size(): the plan that
  // HipDnnSupport::DeserializeGraph() built can need less than that, down to
  // nothing.
  const int64_t workspace_size = WorkspaceSize();
  if (workspace_size > 0) {
    workspace = operands.back();
    CHECK_GE(workspace.size(), workspace_size);
  }
  if (workspace_size > 0 || operands.back().size() == 0) {
    operands_without_workspace = operands.first(operands.size() - 1);
  }
  auto next_uid = [uid = 0]() mutable -> int { return CuDnnTensorUID(uid++); };
  for (DeviceAddressBase operand : operands_without_workspace) {
    tensor_to_ptr_map[next_uid()] = operand.opaque();
  }

  if (dropout_rng_offset_increment_ > 0) {
    CHECK(local_device_ordinal.has_value());
    UpdateDropoutState(*local_device_ordinal);
    tensor_to_ptr_map[next_uid()] = (void*)&dropout_rng_seed_;
    tensor_to_ptr_map[next_uid()] =
        (void*)&current_dropout_rng_offset_[*local_device_ordinal];
  }

  return tensor_to_ptr_map;
}

absl::Status CudnnGraph::Execute(Stream& stream,
                                 absl::Span<DeviceAddressBase> operands,
                                 int64_t local_device_ordinal) const {
  if (backend_state_ == nullptr || !backend_state_->plan.has_value()) {
    return absl::FailedPreconditionError(
        "A hipDNN graph without an execution plan cannot be executed.");
  }
  DeviceAddressBase workspace;
  VariantPack tensor_to_ptr_map =
      PackOperands(operands, workspace, local_device_ordinal);

  const HipDnnSupport& dnn_support =
      *absl::down_cast<HipDnnSupport*>(stream.parent()->AsDnn());
  // hipDNN: the plan of a graph holds what its engine set up on the device
  // that it was built on, and is run there alone. Each device that runs an
  // executable deserializes a graph of its own.
  const StreamExecutor* plan_executor = backend_state_->support != nullptr
                                            ? backend_state_->support->parent_
                                            : nullptr;
  if (plan_executor != stream.parent()) {
    return absl::FailedPreconditionError(absl::StrCat(
        "A hipDNN graph can only be executed on the device that its "
        "execution plan was built on, which is device ",
        plan_executor != nullptr ? absl::StrCat(plan_executor->device_ordinal())
                                 : "none",
        ", not on device ", stream.parent()->device_ordinal(), "."));
  }
  ABSL_ASSIGN_OR_RETURN(HipDnnHandle hipdnn, dnn_support.hipdnn_->GetHandle(
                                                 stream.parent(), &stream));

  return rocm::CatchHipDnnExceptions([&]() -> absl::Status {
    RETURN_CUDNN_FRONTEND_STATUS(
        graph_.execute(hipdnn.handle(), tensor_to_ptr_map, workspace.opaque()));
  });
}

absl::StatusOr<bool> CudnnGraph::SupportsExplicitCommandBufferConstruction()
    const {
  // hipDNN: the frontend has no call that adds a graph to a HIP graph.
  return false;
}

absl::Status CudnnGraph::PopulateOrUpdateRawCommandBuffer(
    Stream& stream, absl::Span<DeviceAddressBase> operands,
    RawCommandBufferHandle hip_graph, bool do_update) {
  return absl::UnimplementedError(
      "hipDNN graphs cannot be recorded into command buffers.");
}

absl::StatusOr<std::string> CudnnGraph::Serialize() const {
  if (backend_state_ == nullptr || backend_state_->support == nullptr ||
      !backend_state_->plan.has_value()) {
    return absl::FailedPreconditionError(
        "A hipDNN graph without an execution plan cannot be serialized.");
  }
  // hipDNN: serializing a graph asks the engine of its plan what it supports,
  // which is a use of the handle that the plan was built with, like building
  // it. See ~CudnnGraph().
  const HipDnnSupport& support = *backend_state_->support;
  ABSL_ASSIGN_OR_RETURN(HipDnnHandle hipdnn,
                        support.hipdnn_->GetCompilationHandle(support.parent_));
  return rocm::CatchHipDnnExceptions([&]() -> absl::StatusOr<std::string> {
    std::vector<uint8_t> serialized_graph;
    RETURN_IF_CUDNN_FRONTEND_ERROR(graph_.serialize(serialized_graph));
    // hipDNN: the engines that XLA's graphs run on do not serialize the plan
    // with the graph. The graph is serialized with what it takes to build the
    // plan again, see HipDnnSupport::DeserializeGraph().
    HipDnnGraphProto proto;
    proto.set_format_version(kSerializedGraphFormatVersion);
    proto.set_graph(serialized_graph.data(), serialized_graph.size());
    proto.set_plan_name(backend_state_->plan->name);
    proto.set_workspace_size(backend_state_->plan->workspace_size);
    proto.set_require_determinism(backend_state_->require_determinism);
    std::string serialized;
    if (!proto.SerializeToString(&serialized)) {
      return absl::InternalError("Failed to serialize a hipDNN graph.");
    }
    return serialized;
  });
}

int64_t CudnnGraph::WorkspaceSize() const {
  if (backend_state_ == nullptr || !backend_state_->plan.has_value()) {
    return 0;
  }
  return backend_state_->plan->workspace_size;
}

absl::StatusOr<std::vector<cudnn_frontend::BehaviorNote_t>>
CudnnGraph::PlanBehaviorNotes(int64_t plan_id) const {
  if (backend_state_ == nullptr || backend_state_->support == nullptr) {
    return absl::FailedPreconditionError(
        "A hipDNN graph has execution plans only once it is prepared.");
  }
  // hipDNN: the notes of a plan are asked of its engine, on the handle of the
  // graph.
  const HipDnnSupport& support = *backend_state_->support;
  ABSL_ASSIGN_OR_RETURN(HipDnnHandle hipdnn,
                        support.hipdnn_->GetCompilationHandle(support.parent_));
  return rocm::CatchHipDnnExceptions(
      [&]() -> absl::StatusOr<std::vector<cudnn_frontend::BehaviorNote_t>> {
        std::vector<cudnn_frontend::BehaviorNote_t> notes;
        RETURN_IF_CUDNN_FRONTEND_ERROR(
            graph_.get_behavior_notes_for_plan_at_index(plan_id, notes));
        return notes;
      });
}

std::string CudnnGraph::DebugJson() {
  absl::StatusOr<std::string> json =
      rocm::CatchHipDnnExceptions([&]() -> absl::StatusOr<std::string> {
        // hipDNN: the graph is printed in the form that hipDNN lowers it to,
        // which serializing brings about for a graph that is not built.
        std::vector<uint8_t> serialized_graph;
        RETURN_IF_CUDNN_FRONTEND_ERROR(graph_.serialize(serialized_graph));
        return graph_.print();
      });
  if (!json.ok()) {
    return absl::StrCat("{\"error\": \"",
                        absl::CEscape(json.status().message()), "\"}");
  }
  return *json;
}

// hipDNN: the graphs below need operations that hipDNN does not have.

absl::StatusOr<CudnnGraph> GetCudnnFlashAttentionF8OperationGraph(
    dnn::DnnSupport* dnn_support, const DeviceDescription& gpu_device_info,
    const dnn::MatmulTensorDescriptor& q_descriptor,
    const dnn::MatmulTensorDescriptor& k_descriptor,
    const dnn::MatmulTensorDescriptor& v_descriptor,
    const dnn::TensorDescriptor& o_descriptor,
    const std::optional<dnn::TensorDescriptor>& stats_descriptor, double scale,
    dnn::FMHAMaskKind mask_type) {
  return absl::UnimplementedError(
      "hipDNN does not support scaled dot-product attention on FP8.");
}

absl::StatusOr<CudnnGraph> GetCudnnFlashAttentionBackwardF8OperationGraph(
    dnn::DnnSupport* dnn_support, const DeviceDescription& gpu_device_info,
    const dnn::MatmulTensorDescriptor& q_desc,
    const dnn::MatmulTensorDescriptor& k_desc,
    const dnn::MatmulTensorDescriptor& p_desc,
    const dnn::MatmulTensorDescriptor& v_desc,
    const dnn::MatmulTensorDescriptor& do_desc,
    const dnn::TensorDescriptor& dq_desc, const dnn::TensorDescriptor& dk_desc,
    const dnn::TensorDescriptor& dv_desc, double scale,
    dnn::FMHAMaskKind mask_type) {
  return absl::UnimplementedError(
      "hipDNN does not support scaled dot-product attention on FP8.");
}

absl::StatusOr<CudnnGraph> GetCudnnBlockScaledDotOperationGraph(
    dnn::DnnSupport* dnn_support, const DeviceDescription& gpu_device_info,
    const dnn::TensorDescriptor& lhs_data,
    const dnn::TensorDescriptor& lhs_scale,
    const dnn::TensorDescriptor& rhs_data,
    const dnn::TensorDescriptor& rhs_scale, dnn::DataType result_type,
    int block_size, bool has_global_scale) {
  return absl::UnimplementedError(
      "hipDNN does not support block scaled dot products.");
}

}  // namespace gpu

void initialize_hipdnn() {
  // hipDNN: HipDnnSupport is MIOpen's DNN support with graph support added,
  // so it has to end up as the DNN factory in place of the one for
  // MIOpenSupport, which initialize_miopen() registers. Which of the two runs
  // first is not defined. initialize_miopen() leaves a factory that it finds
  // alone, and this replaces one that it finds, so either order ends with this
  // factory. Like that one, it gives the device no DNN support if MIOpen
  // cannot be initialized.
  PluginRegistry::Instance()
      ->RegisterOrReplaceFactory<PluginRegistry::DnnFactory>(
          rocm::kROCmPlatformId, "hipDNN",
          [](StreamExecutor* parent) -> dnn::DnnSupport* {
            gpu::HipDnnSupport* dnn = new gpu::HipDnnSupport(parent);
            if (!dnn->Init().ok()) {
              // Note: Init() will log a more specific error.
              delete dnn;
              return nullptr;
            }
            return dnn;
          });
}

}  // namespace stream_executor

STREAM_EXECUTOR_REGISTER_MODULE_INITIALIZER(register_hipdnn, {
  stream_executor::initialize_hipdnn();
});
