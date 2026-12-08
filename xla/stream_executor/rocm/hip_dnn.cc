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

#include <complex>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/call_once.h"
#include "absl/base/casts.h"
#include "absl/base/thread_annotations.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "hipdnn_frontend.hpp"
#include "rocm/include/hip/hip_runtime.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/activate_context.h"
#include "xla/stream_executor/cuda/cudnn_frontend_helpers.h"
#include "xla/stream_executor/data_type.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/engine_options.h"
#include "xla/stream_executor/platform/initialize.h"
#include "xla/stream_executor/plugin_registry.h"
#include "xla/stream_executor/rocm/hip_dnn_graph.pb.h"
#include "xla/stream_executor/rocm/hipdnn_frontend_helpers.h"
#include "xla/stream_executor/rocm/rocm_dnn.h"
#include "xla/stream_executor/rocm/rocm_platform_id.h"
#include "xla/stream_executor/rocm/rocm_status.h"
#include "xla/stream_executor/scratch_allocator.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/protobuf/dnn.pb.h"
#include "tsl/platform/ml_dtypes.h"

namespace stream_executor {
namespace gpu {

namespace {

namespace fe = hipdnn_frontend;

// File name of hipDNN's backend library.
constexpr absl::string_view kBackendLibrary = "libhipdnn_backend.so";

// File name of the hipDNN engine plugin that provides the MIOpen engines.
constexpr absl::string_view kMIOpenEnginePlugin = "libmiopen_plugin.so";

// The knob of the MIOpen engines that limits the workspace of a plan.
constexpr char kWorkspaceSizeLimitKnob[] = "global.workspace_size_limit";

// Returns the directory of the shared library that is mapped into this
// process and whose file name starts with `library_name`, or an empty string
// if there is none.
//
// The directory comes from the kernel's list of mapped files, which has the
// absolute path of each. The dynamic loader may know the library only by a
// path that was relative to the working directory when it was loaded.
std::string LoadedLibraryDirectory(absl::string_view library_name) {
  std::ifstream maps("/proc/self/maps");
  for (std::string line; std::getline(maps, line);) {
    // The pathname of a mapped file is the last field of its line.
    const size_t path_begin = line.find('/');
    if (path_begin == std::string::npos) {
      continue;
    }
    const absl::string_view path = absl::string_view(line).substr(path_begin);
    const size_t name_begin = path.rfind('/') + 1;
    if (absl::StartsWith(path.substr(name_begin), library_name)) {
      return std::string(path.substr(0, name_begin - 1));
    }
  }
  return "";
}

// Loads hipDNN's backend library from the directory of the HIP runtime or,
// if it is not there, from the directory of MIOpen.
//
// hipDNN's frontend loads the backend library itself, at its first call, from
// the first of these places that has it: the directory named by
// HIPDNN_BACKEND_LIBRARY_PATH, the directory of the calling module, the
// directory of the HIP runtime, and what the dynamic loader finds by the
// library's name. It can tell the directory of the HIP runtime only if the
// dynamic loader knows the runtime by an absolute path. Binaries that Bazel
// builds find the ROCm libraries through run paths that are relative to the
// working directory, and a shared object that Bazel builds for a library has no
// run path at all for the search by name, so there the frontend does not find
// the backend. It does once the backend is loaded: the search by name then
// ends at the loaded library, in every shared object that has a copy of the
// header-only frontend. This function must therefore run before the first
// call into the frontend, and changes nothing where the frontend finds the
// backend by itself.
//
// The backend library is next to the HIP runtime in a ROCm SDK. The ROCm
// Python packages install the two into different directories, and there the
// frontend's own search does not get to the backend either. MIOpen, which
// every ROCm build of XLA links, is next to the backend in both.
//
// The library stays loaded, as it does when the frontend loads it. A failure
// is not an error here: the frontend's own search still follows, and if that
// fails too, hipDNN's error lists every place it looked in.
void LoadBackendLibrary() {
  static absl::once_flag once;
  absl::call_once(once, [] {
    std::string previous_directory;
    for (absl::string_view library : {"libamdhip64.so", "libMIOpen.so"}) {
      const std::string directory = LoadedLibraryDirectory(library);
      if (directory.empty() || directory == previous_directory) {
        continue;
      }
      previous_directory = directory;
      const std::string path = absl::StrCat(directory, "/", kBackendLibrary);
      void* handle = nullptr;
      absl::Status status =
          tsl::Env::Default()->LoadDynamicLibrary(path.c_str(), &handle);
      if (status.ok()) {
        VLOG(1) << "Loaded the hipDNN backend library " << path;
        return;
      }
      VLOG(1) << "Could not load the hipDNN backend library from the "
                 "directory of "
              << library << ": " << status;
    }
  });
}

// What to tell a user who asked for hipDNN on a system where it cannot be
// used.
std::string InstallationHint() {
  return absl::StrCat(
      "hipDNN is part of the ROCm SDK. Its backend library (", kBackendLibrary,
      ") is loaded at run time, from the directory of the HIP runtime or of "
      "MIOpen unless HIPDNN_BACKEND_LIBRARY_PATH names another, and loads its "
      "engine "
      "plugins from hipdnn_plugins/engines next to itself unless "
      "HIPDNN_PLUGIN_DIR names another directory. Run with "
      "HIPDNN_LOG_LEVEL=info to have hipDNN log what it loads.");
}

// Returns true if `graph` consists of a single convolution.
bool IsPlainConvolution(const fe::graph::Graph& graph) {
  int64_t node_count = 0;
  int64_t convolution_count = 0;
  graph.visit([&](const fe::graph::INode& node) {
    // The visit starts at the graph itself.
    if (&node == &graph) {
      return;
    }
    ++node_count;
    switch (node.getNodeType()) {
      case fe::graph::NodeType::CONVOLUTION_FPROP:
      case fe::graph::NodeType::CONVOLUTION_DGRAD:
      case fe::graph::NodeType::CONVOLUTION_WGRAD:
        ++convolution_count;
        break;
      default:
        break;
    }
  });
  return node_count == 1 && convolution_count == 1;
}

// The types that dnn::ToDataType (data_type.h) gives a dnn::DataType for. A
// type that is added there has to be added here.
template <typename... ElementTypes>
struct ElementTypeList {};
using DnnElementTypes =
    ElementTypeList<tsl::float4_e2m1fn, tsl::float8_e3m4, tsl::float8_e4m3,
                    tsl::float8_e4m3fn, tsl::float8_e4m3fnuz, tsl::float8_e5m2,
                    tsl::float8_e5m2fnuz, tsl::float8_e8m0fnu, float, double,
                    Eigen::half, Eigen::bfloat16, int8_t, int32_t, int64_t,
                    std::complex<float>, std::complex<double>>;

// Calls dnn.PrepareForCtcLoss<ElementType>() for the ElementType out of
// `ElementTypes` whose data type is `element_type`.
template <typename... ElementTypes>
absl::Status PrepareForCtcLossOfType(
    ElementTypeList<ElementTypes...>, dnn::DnnSupport& dnn, Stream* stream,
    dnn::DataType element_type, const dnn::RnnStateTensorDescriptor& probs_desc,
    const dnn::RnnStateTensorDescriptor& grads_desc,
    absl::Span<const int> labels_data,
    absl::Span<const int> labels_lengths_data,
    absl::Span<const int> input_lengths_data,
    const EngineOptions& engine_options, ScratchAllocator* scratch_allocator,
    DeviceAddress<uint8_t>* scratch_memory, int* ctc_loss_algo_id) {
  absl::Status status = absl::InvalidArgumentError(
      absl::StrCat("No element type is known for the data type ",
                   dnn::DataType_Name(element_type), " of a CTC loss."));
  auto call_if_element_type = [&](dnn::DataType data_type, auto probs_data) {
    if (data_type == element_type) {
      status = dnn.PrepareForCtcLoss(
          stream, probs_desc, probs_data, grads_desc, labels_data,
          labels_lengths_data, input_lengths_data, engine_options,
          scratch_allocator, scratch_memory, ctc_loss_algo_id);
    }
  };
  (call_if_element_type(dnn::ToDataType<ElementTypes>::value,
                        DeviceAddress<ElementTypes>()),
   ...);
  return status;
}

// Destroys the private stream of a compilation handle.
void DestroyCompilationStream(hipStream_t stream) {
  hipError_t result = hipStreamDestroy(stream);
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
  // Takes ownership of the executor context and of the lock to access hipDNN
  // using handle.
  HipDnnHandle(StreamExecutor* executor, std::unique_ptr<absl::MutexLock> lock,
               hipdnnHandle_t handle)
      : context_(executor->Activate()),
        lock_(std::move(lock)),
        handle_(handle) {}

  // Returns hipDNN handle. To be passed directly to hipDNN APIs, don't keep
  // a copy.
  hipdnnHandle_t handle() const { return handle_; }

 private:
  std::unique_ptr<ActivateContext> context_;
  std::unique_ptr<absl::MutexLock> lock_;
  hipdnnHandle_t handle_;  // Not owned.
};

}  // namespace

// Wraps the hipDNN handles of a device and provides access to them through
// HipDnnHandle instances, which also lock a mutex, acquire the ROCm context,
// and set the stream that hipDNN should use to enqueue any work.
//
// hipDNN: unlike CudnnAccess, this creates its handles at the first call that
// asks for one, not when it is constructed. XLA is built with hipDNN wherever
// the ROCm SDK has it, but uses it only on request, and a process that does
// not use hipDNN must not load it.
//
// Note: HipDnnSupport::hipdnn_ should be the only instantiation of this class.
class HipDnnAccess {
 public:
  HipDnnAccess() = default;

  ~HipDnnAccess() {
    handle_.reset();
    compilation_handle_.reset();
    if (private_stream_) {
      DestroyCompilationStream(private_stream_);
    }
  }

  // Creates the handles for the device of `executor` at the first call,
  // loading hipDNN if it is not loaded. Every later call returns the outcome
  // of the first: hipDNN does not try to load its backend library twice.
  //
  // The outcome is an error if hipDNN cannot be loaded, if it cannot create a
  // handle on the device, or if it did not load the MIOpen engines, which all
  // the graphs that XLA builds need.
  absl::Status Initialize(StreamExecutor* executor) {
    absl::MutexLock lock(init_mutex_);
    if (!initialized_) {
      init_status_ = CreateHandles(executor);
      initialized_ = true;
    }
    return init_status_;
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
  // first execution of a convolution plan ties the plan to the handle it is
  // given, and executing the plan through any other handle fails from then
  // on. Binding the handle to another stream does not undo that.
  absl::StatusOr<HipDnnHandle> GetHandle(StreamExecutor* executor,
                                         Stream* stream) {
    ABSL_RETURN_IF_ERROR(Initialize(executor));
    auto lock = std::make_unique<absl::MutexLock>(&mutex_);
    mutex_.AssertHeld();
    hipStream_t hip_stream =
        stream ? static_cast<hipStream_t>(
                     stream->platform_specific_handle().stream)
               : nullptr;
    const fe::HipdnnHandlePtr& handle = handle_;
    HipDnnHandle hipdnn(executor, std::move(lock), *handle);
    if (!current_stream_ || hip_stream != *current_stream_) {
      RETURN_IF_HIPDNN_FRONTEND_ERROR(
          fe::setHipdnnHandleStream(handle, hip_stream));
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
  // hipDNN: the calls that build a plan take no handle, because a graph stays
  // with the handle that its operation graph was built with or that it was
  // deserialized with. Those calls need this handle to be held all the same:
  // it keeps the threads that compile from using the handle at the same time,
  // and it activates the ROCm context.
  absl::StatusOr<HipDnnHandle> GetCompilationHandle(StreamExecutor* executor) {
    ABSL_RETURN_IF_ERROR(Initialize(executor));
    auto lock = std::make_unique<absl::MutexLock>(compilation_mutex_);
    compilation_mutex_.AssertHeld();
    const fe::HipdnnHandlePtr& compilation_handle = compilation_handle_;
    HipDnnHandle hipdnn(executor, std::move(lock), *compilation_handle);
    if (private_stream_ == nullptr) {
      hipStream_t stream;
      ABSL_RETURN_IF_ERROR(
          ToStatus(hipStreamCreateWithFlags(&stream, hipStreamDefault),
                   "Failed to create the hipDNN compilation stream"));
      absl::Status status = HIPDNN_FRONTEND_STATUS(
          fe::setHipdnnHandleStream(compilation_handle, stream));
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
    LoadBackendLibrary();
    std::unique_ptr<ActivateContext> context = executor->Activate();

    // hipDNN: there is no version check as for cuDNN. The frontend checks the
    // version of the backend library when it loads it, and reports a library
    // it cannot work with as a failure to create a handle.
    fe::HipdnnHandlePtr handle;
    fe::HipdnnHandlePtr compilation_handle;
    absl::Status status =
        HIPDNN_FRONTEND_STATUS(fe::createHipdnnHandle(handle));
    if (status.ok()) {
      status =
          HIPDNN_FRONTEND_STATUS(fe::createHipdnnHandle(compilation_handle));
    }
    if (!status.ok()) {
      return absl::FailedPreconditionError(
          absl::StrCat("hipDNN is not usable: it could not create a handle: ",
                       status.message(), "\n", InstallationHint()));
    }

    // hipDNN: a handle does not mean that there is an engine. hipDNN loads
    // its engines as plugins when it creates a handle, and skips a plugin
    // that is missing or that cannot be loaded without an error. Without the
    // MIOpen engines it supports no convolution, and says so for each graph
    // in the words that it has for a graph that its engines decline.
    std::vector<std::filesystem::path> plugins;
    RETURN_IF_HIPDNN_FRONTEND_ERROR(
        fe::getLoadedEnginePluginPaths(*handle, plugins));
    std::vector<absl::string_view> plugin_names;
    for (const std::filesystem::path& plugin : plugins) {
      absl::string_view name = plugin.native();
      if (const size_t slash = name.rfind('/');
          slash != absl::string_view::npos) {
        name.remove_prefix(slash + 1);
      }
      plugin_names.push_back(name);
    }
    if (!absl::c_contains(plugin_names, kMIOpenEnginePlugin)) {
      return absl::FailedPreconditionError(absl::StrCat(
          "hipDNN is not usable for convolutions: it did not load its MIOpen "
          "engine plugin (",
          kMIOpenEnginePlugin, "). The engine plugins it loaded: [",
          absl::StrJoin(plugin_names, ", "), "].\n", InstallationHint()));
    }

    const char* version = nullptr;
    RETURN_IF_HIPDNN_FRONTEND_ERROR(
        version = fe::detail::hipdnnBackend()->versionString());
    LOG(INFO) << "Loaded hipDNN version " << (version ? version : "");

    {
      absl::MutexLock lock(mutex_);
      handle_ = std::move(handle);
    }
    {
      absl::MutexLock lock(compilation_mutex_);
      compilation_handle_ = std::move(compilation_handle);
    }
    return absl::OkStatus();
  }

  // Guards the creation of the handles.
  absl::Mutex init_mutex_;
  bool initialized_ ABSL_GUARDED_BY(init_mutex_) = false;
  absl::Status init_status_ ABSL_GUARDED_BY(init_mutex_);

  // Guards current_stream_ and the enqueueing of hipDNN operations via the
  // handle_ below.
  absl::Mutex mutex_;

  // If set, indicates the stream currently active on handle_, to avoid the
  // overhead of re-setting the same stream unnecessarily.
  std::optional<hipStream_t> current_stream_ ABSL_GUARDED_BY(mutex_);

  // hipDNN library handle.
  fe::HipdnnHandlePtr handle_ ABSL_GUARDED_BY(mutex_);  // Owned.

  // Guards the use of compilation_handle_ below. Separate from mutex_ so that
  // compilation doesn't block execution.
  absl::Mutex compilation_mutex_;

  // Shared compilation handle for all threads calling GetCompilationHandle().
  fe::HipdnnHandlePtr compilation_handle_
      ABSL_GUARDED_BY(compilation_mutex_);  // Owned.

  // Private stream bound to compilation_handle_, see GetCompilationHandle().
  hipStream_t private_stream_ ABSL_GUARDED_BY(compilation_mutex_) =
      nullptr;  // Owned.
};

// hipDNN: the MIOpenSupport is owned through a pointer to DnnSupport, and so
// not with std::make_unique. A std::unique_ptr<MIOpenSupport> would destroy it
// through the destructor of MIOpenSupport, which no code outside rocm_dnn.cc
// can use, see the comment of this class.
HipDnnSupport::HipDnnSupport(StreamExecutor* parent)
    : HipDnnSupport(
          parent, std::unique_ptr<dnn::DnnSupport>(new MIOpenSupport(parent))) {
}

HipDnnSupport::HipDnnSupport(StreamExecutor* parent,
                             std::unique_ptr<dnn::DnnSupport> miopen)
    : parent_(parent),
      miopen_(std::move(miopen)),
      hipdnn_(std::make_unique<HipDnnAccess>()) {}

HipDnnSupport::~HipDnnSupport() = default;

void HipDnnSupport::NotifyStreamDestroyed(Stream* stream) /* override */ {
  miopen_->NotifyStreamDestroyed(stream);
  hipdnn_->NotifyStreamDestroyed(stream);
}

absl::Status HipDnnSupport::DoPrepareForCtcLoss(
    Stream* stream, dnn::DataType element_type,
    const dnn::RnnStateTensorDescriptor& probs_desc,
    const dnn::RnnStateTensorDescriptor& grads_desc,
    absl::Span<const int> labels_data,
    absl::Span<const int> labels_lengths_data,
    absl::Span<const int> input_lengths_data,
    const EngineOptions& engine_options, ScratchAllocator* scratch_allocator,
    DeviceAddress<uint8_t>* scratch_memory, int* ctc_loss_algo_id) {
  // hipDNN: this function is private in DnnSupport, so the one of MIOpen can
  // only be called the way that every caller gets to it: through
  // DnnSupport::PrepareForCtcLoss<ElementType>(), which passes the data type
  // of ElementType on as `element_type` and does not use its `probs_data`.
  // Call that for the ElementType that `element_type` is the data type of.
  return PrepareForCtcLossOfType(
      DnnElementTypes(), *miopen_, stream, element_type, probs_desc, grads_desc,
      labels_data, labels_lengths_data, input_lengths_data, engine_options,
      scratch_allocator, scratch_memory, ctc_loss_algo_id);
}

absl::StatusOr<std::unique_ptr<dnn::DnnGraph>> HipDnnSupport::DeserializeGraph(
    Stream& stream, absl::string_view serialized_data,
    const std::optional<dnn::DnnGraphTargetDevice>& target_device) const {
  // hipDNN: `serialized_data` is not what hipDNN serialized but a
  // HipDnnGraphProto around it, see HipDnnGraph::Serialize(). `target_device`
  // has no use: hipDNN has no device properties to compile a graph for.
  HipDnnGraphProto proto;
  if (!proto.ParseFromString(serialized_data)) {
    return absl::InvalidArgumentError(
        "Malformed serialized hipDNN graph: it is not a HipDnnGraphProto.");
  }
  if (!proto.has_graph() || proto.graph().empty() || !proto.has_engine_id() ||
      !proto.has_workspace_size() || proto.workspace_size() < 0) {
    return absl::InvalidArgumentError(
        "Malformed serialized hipDNN graph: it has no graph, no engine id, or "
        "no valid workspace size.");
  }
  const HipDnnGraph::ExecutionPlan compiled_plan{proto.engine_id(),
                                                 proto.workspace_size()};

  ABSL_ASSIGN_OR_RETURN(HipDnnHandle hipdnn,
                        hipdnn_->GetCompilationHandle(stream.parent()));
  // hipDNN: constructing a graph calls into the frontend as well.
  std::optional<fe::graph::Graph> graph;
  RETURN_IF_HIPDNN_FRONTEND_ERROR(graph.emplace());
  std::vector<uint8_t> serialized_bytes(proto.graph().begin(),
                                        proto.graph().end());
  RETURN_IF_HIPDNN_FRONTEND_ERROR(
      graph->deserialize(hipdnn.handle(), serialized_bytes));

  int64_t plan_count = 0;
  RETURN_IF_HIPDNN_FRONTEND_ERROR(plan_count =
                                      graph->get_execution_plan_count());
  if (plan_count == 0) {
    // hipDNN: the graph came back without its execution plan. That is the
    // rule: hipDNN serializes a plan only for an engine that supports it, and
    // the MIOpen engines do not. Build the plan again, on the engine that it
    // was compiled on.
    //
    // The plan that is built now can need another workspace than the plan
    // that was compiled: for a convolution, MIOpen derives the size from the
    // state of its find database. It has to fit the workspace that was
    // allocated when the graph was compiled, because the MIOpen engines take
    // the workspace they are given to be large enough. For a plain
    // convolution the engines have a knob that limits the workspace of the
    // plan. For other graphs they have none, and the workspace of those plans
    // does not vary.
    std::vector<fe::KnobSetting> settings;
    bool is_plain_convolution = false;
    RETURN_IF_HIPDNN_FRONTEND_ERROR(is_plain_convolution =
                                        IsPlainConvolution(*graph));
    if (is_plain_convolution) {
      RETURN_IF_HIPDNN_FRONTEND_ERROR(settings.emplace_back(
          kWorkspaceSizeLimitKnob, int64_t{compiled_plan.workspace_size}));
    }
    absl::Status created = HIPDNN_FRONTEND_STATUS(
        graph->create_execution_plan_ext(compiled_plan.engine_id, settings));
    if (!created.ok() && !settings.empty()) {
      // The engine refuses a limit that is outside the range of the workspace
      // sizes it can plan for. Build the plan without one: the check below
      // decides whether it fits.
      VLOG(1) << "Building a hipDNN execution plan without a workspace limit "
                 "of "
              << compiled_plan.workspace_size << " bytes: " << created;
      created = HIPDNN_FRONTEND_STATUS(
          graph->create_execution_plan_ext(compiled_plan.engine_id, {}));
    }
    ABSL_RETURN_IF_ERROR(created);
    RETURN_IF_HIPDNN_FRONTEND_ERROR(graph->check_support());
    RETURN_IF_HIPDNN_FRONTEND_ERROR(graph->build_plans());

    int64_t engine_id = 0;
    RETURN_IF_HIPDNN_FRONTEND_ERROR(
        graph->get_execution_plan_engine_id(engine_id));
    if (engine_id != compiled_plan.engine_id) {
      return absl::InternalError(absl::StrFormat(
          "hipDNN built the execution plan of a deserialized graph on engine "
          "0x%016X instead of engine 0x%016X, which the graph was compiled "
          "on.",
          static_cast<uint64_t>(engine_id),
          static_cast<uint64_t>(compiled_plan.engine_id)));
    }
  }

  // hipDNN: the knob above is a request. This check is what keeps a plan from
  // using more workspace than the graph was compiled with. (The filter that
  // hipDNN has for this, deselect_workspace_greater_than(), does not serve: it
  // goes by an estimate, which is larger than what some plans need.)
  int64_t workspace_size = 0;
  RETURN_IF_HIPDNN_FRONTEND_ERROR(graph->get_workspace_size(workspace_size));
  if (workspace_size > compiled_plan.workspace_size) {
    return absl::FailedPreconditionError(absl::StrFormat(
        "The hipDNN execution plan of a deserialized graph needs a workspace "
        "of %d bytes, more than the %d bytes that the graph was compiled "
        "with. The workspace of a plan depends on the state of MIOpen's find "
        "database, which differs from the state it had then: the graph has "
        "to be compiled again.",
        workspace_size, compiled_plan.workspace_size));
  }

  auto hipdnn_graph = std::make_unique<HipDnnGraph>(std::move(*graph));
  hipdnn_graph->execution_plan_ = compiled_plan;
  hipdnn_graph->hipdnn_support_ = this;
  return hipdnn_graph;
}

HipDnnGraph::HipDnnGraph(HipDnnGraph&& other) noexcept
    : graph_(std::move(other.graph_)),
      execution_plan_(other.execution_plan_),
      hipdnn_support_(std::exchange(other.hipdnn_support_, nullptr)) {}

HipDnnGraph& HipDnnGraph::operator=(HipDnnGraph&& other) noexcept {
  if (this != &other) {
    DestroyGraph();
    graph_ = std::move(other.graph_);
    execution_plan_ = other.execution_plan_;
    hipdnn_support_ = std::exchange(other.hipdnn_support_, nullptr);
  }
  return *this;
}

HipDnnGraph::~HipDnnGraph() { DestroyGraph(); }

void HipDnnGraph::DestroyGraph() {
  if (hipdnn_support_ == nullptr) {
    // No plan of the graph was created with a handle.
    return;
  }
  // hipDNN: see the declaration of the destructor. The compilation handle is
  // the one that the plans of the graph were built with, in Prepare() or in
  // HipDnnSupport::DeserializeGraph(). It is held until `graph` is destroyed,
  // which is what destroys the plans: graph_ is left empty.
  absl::StatusOr<HipDnnHandle> hipdnn =
      hipdnn_support_->hipdnn_->GetCompilationHandle(hipdnn_support_->parent_);
  if (!hipdnn.ok()) {
    LOG(ERROR) << "Destroying a hipDNN graph without the compilation handle of "
                  "its device: "
               << hipdnn.status();
  }
  hipdnn_frontend::graph::Graph graph(std::move(graph_));
  hipdnn_support_ = nullptr;
}

absl::Status HipDnnGraph::Prepare(dnn::DnnSupport* dnn_support,
                                  const DeviceDescription& gpu_device_info,
                                  const EngineOptions& engine_options) {
  // hipDNN: of the engine options, only determinism has a meaning. No hipDNN
  // engine down-converts its inputs, as TF32 does, and none is a TensorIR
  // engine.
  auto create_and_filter_plans = [&]() -> absl::Status {
    RETURN_IF_HIPDNN_FRONTEND_ERROR(
        graph_.create_execution_plans({fe::HeurMode_t::A}));
    if (engine_options.require_determinism) {
      RETURN_IF_HIPDNN_FRONTEND_ERROR(graph_.deselect_numeric_notes(
          {fe::NumericalNote_t::NONDETERMINISTIC}));
    }
    return absl::OkStatus();
  };

  // hipDNN: a graph cannot be recorded into a command buffer, see
  // SupportsExplicitCommandBufferConstruction().
  if (engine_options.require_command_buffer) {
    return absl::UnimplementedError(
        "hipDNN graphs cannot be recorded into command buffers.");
  }

  if (dnn_support) {
    const HipDnnSupport& hipdnn_support =
        *absl::down_cast<HipDnnSupport*>(dnn_support);
    ABSL_ASSIGN_OR_RETURN(
        auto hipdnn,
        hipdnn_support.hipdnn_->GetCompilationHandle(hipdnn_support.parent_));
    // hipDNN: from here on the graph has plans that belong to the compilation
    // handle, see ~HipDnnGraph().
    hipdnn_support_ = &hipdnn_support;
    RETURN_IF_HIPDNN_FRONTEND_ERROR(graph_.validate());
    RETURN_IF_HIPDNN_FRONTEND_ERROR(
        graph_.build_operation_graph(hipdnn.handle()));
    ABSL_RETURN_IF_ERROR(create_and_filter_plans());
    RETURN_HIPDNN_FRONTEND_STATUS(graph_.check_support());
  } else {
    // hipDNN: there is no deviceless mode. hipDNN selects engines for, and
    // builds plans on, the device of a handle.
    return absl::UnimplementedError(
        "hipDNN graphs cannot be prepared without a device.");
  }
}

absl::Status HipDnnGraph::Build(dnn::DnnSupport* dnn_support,
                                const DeviceDescription& gpu_device_info,
                                const std::optional<int64_t> plan_id) {
  if (dnn_support) {
    const HipDnnSupport& hipdnn_support =
        *absl::down_cast<HipDnnSupport*>(dnn_support);
    ABSL_ASSIGN_OR_RETURN(
        auto hipdnn,
        hipdnn_support.hipdnn_->GetCompilationHandle(hipdnn_support.parent_));
    if (plan_id.has_value()) {
      RETURN_IF_HIPDNN_FRONTEND_ERROR(graph_.build_plan_at_index(*plan_id));
    } else {
      RETURN_IF_HIPDNN_FRONTEND_ERROR(graph_.build_plans());
    }
    // hipDNN: record the engine and the workspace size of the plan, which is
    // what it takes to build the plan again, see Serialize().
    ExecutionPlan execution_plan;
    RETURN_IF_HIPDNN_FRONTEND_ERROR(
        graph_.get_execution_plan_engine_id(execution_plan.engine_id));
    RETURN_IF_HIPDNN_FRONTEND_ERROR(
        graph_.get_workspace_size(execution_plan.workspace_size));
    execution_plan_ = execution_plan;
    return absl::OkStatus();
  } else {
    return absl::UnimplementedError(
        "hipDNN execution plans cannot be built without a device.");
  }
}

HipDnnGraph::VariantPack HipDnnGraph::PackOperands(
    absl::Span<DeviceAddressBase> operands,
    DeviceAddressBase& workspace) const {
  HipDnnGraph::VariantPack tensor_to_ptr_map;
  absl::Span<DeviceAddressBase> operands_without_workspace = operands;
  // hipDNN: whether the last operand is the workspace goes by the workspace
  // size of the plan that was compiled, which the operands were laid out for,
  // not by graph_.get_workspace_size(): the plan that DeserializeGraph()
  // built can need less than that, down to nothing.
  const int64_t workspace_size = execution_plan_->workspace_size;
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

  return tensor_to_ptr_map;
}

absl::Status HipDnnGraph::Execute(Stream& stream,
                                  absl::Span<DeviceAddressBase> operands,
                                  int64_t local_device_ordinal) const {
  TF_RET_CHECK(execution_plan_.has_value())
      << "Build() has to succeed before Execute()";
  DeviceAddressBase workspace;
  VariantPack tensor_to_ptr_map = PackOperands(operands, workspace);

  const HipDnnSupport& dnn_support =
      *absl::down_cast<HipDnnSupport*>(stream.parent()->AsDnn());
  ABSL_ASSIGN_OR_RETURN(HipDnnHandle hipdnn, dnn_support.hipdnn_->GetHandle(
                                                 stream.parent(), &stream));

  RETURN_HIPDNN_FRONTEND_STATUS(
      graph_.execute(hipdnn.handle(), tensor_to_ptr_map, workspace.opaque()));
}

absl::StatusOr<int64_t> HipDnnGraph::WorkspaceSize() const {
  TF_RET_CHECK(execution_plan_.has_value())
      << "Build() has to succeed before WorkspaceSize()";
  return execution_plan_->workspace_size;
}

absl::StatusOr<std::string> HipDnnGraph::Serialize() const {
  TF_RET_CHECK(execution_plan_.has_value() && hipdnn_support_ != nullptr)
      << "Build() has to succeed before Serialize()";
  // hipDNN: serializing a graph asks the engine of its plan what it supports,
  // which is a use of the handle that the plan was built with, like building
  // it. See ~HipDnnGraph().
  ABSL_ASSIGN_OR_RETURN(
      HipDnnHandle hipdnn,
      hipdnn_support_->hipdnn_->GetCompilationHandle(hipdnn_support_->parent_));
  std::vector<uint8_t> serialized_graph;
  RETURN_IF_HIPDNN_FRONTEND_ERROR(graph_.serialize(serialized_graph));
  HipDnnGraphProto proto;
  proto.set_graph(serialized_graph.data(), serialized_graph.size());
  proto.set_engine_id(execution_plan_->engine_id);
  proto.set_workspace_size(execution_plan_->workspace_size);
  std::string serialized;
  if (!proto.SerializeToString(&serialized)) {
    return absl::InternalError("Failed to serialize a hipDNN graph.");
  }
  return serialized;
}

absl::StatusOr<bool> HipDnnGraph::SupportsExplicitCommandBufferConstruction()
    const {
  // hipDNN: the frontend has no call that adds a graph to a HIP graph, and
  // the MIOpen engines do not carry the note that hipDNN has for an engine
  // whose work can be captured (SUPPORTS_GRAPH_CAPTURE).
  return false;
}

absl::Status HipDnnGraph::PopulateOrUpdateRawCommandBuffer(
    Stream& stream, absl::Span<DeviceAddressBase> operands,
    RawCommandBufferHandle hip_graph, bool do_update) {
  return absl::UnimplementedError(
      "hipDNN graphs cannot be recorded into command buffers.");
}

absl::Status CheckHipDnnAvailable(dnn::DnnSupport* dnn_support) {
  if (dnn_support == nullptr) {
    return absl::UnimplementedError("hipDNN cannot be used without a device.");
  }
  const HipDnnSupport& hipdnn_support =
      *absl::down_cast<HipDnnSupport*>(dnn_support);
  return hipdnn_support.hipdnn_->Initialize(hipdnn_support.parent_);
}

absl::StatusOr<std::string> GetLoadedHipDnnVersion() {
  LoadBackendLibrary();
  // hipDNN: there is no public call for the version of the backend library.
  // This one is internal to the frontend. It returns an empty string if the
  // frontend could not load the library.
  const char* version = nullptr;
  RETURN_IF_HIPDNN_FRONTEND_ERROR(
      version = fe::detail::hipdnnBackend()->versionString());
  if (version == nullptr || version[0] == '\0') {
    return absl::NotFoundError(
        absl::StrCat("hipDNN could not load its backend library, or cannot "
                     "work with the one it loaded.\n",
                     InstallationHint()));
  }
  return std::string(version);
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
