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

#include "xla/stream_executor/rocm/hipdnn_api_wrappers.h"

#include <cstddef>
#include <cstdlib>
#include <filesystem>  // NOLINT: the type of the paths in hipDNN's API.
#include <fstream>
#include <string>
#include <vector>

#include "absl/base/no_destructor.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "third_party/cudnn_frontend/include/cudnn_frontend.h"
#include "hipdnn_frontend/BackendLibraryPath.hpp"
#include "hipdnn_frontend/PluginPaths.hpp"
#include "hipdnn_frontend/version_number.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/tsl/platform/env.h"

namespace stream_executor {
namespace rocm {

namespace {

// File name of hipDNN's backend library.
constexpr absl::string_view kBackendLibrary = "libhipdnn_backend.so";

// The environment variable by which a user tells hipDNN's frontend where the
// backend library is.
constexpr char kBackendLibraryPathEnv[] = "HIPDNN_BACKEND_LIBRARY_PATH";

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

// What is known of hipDNN once it was loaded, or once that was attempted.
struct LoadedHipDnn {
  // Why hipDNN cannot be used, if it cannot.
  absl::Status status;
  // The version that the backend library states.
  std::string version;
};

// Returns the directory to load the backend library of hipDNN from, or an
// empty string to leave the search to the dynamic loader.
//
// That is the directory that a user names in the environment, which is what
// hipDNN's frontend goes by too, and otherwise the directory of the loaded
// MIOpen library. The backend library is next to MIOpen in every layout of a
// ROCm installation: its engines for convolutions are a plugin on top of
// MIOpen and come with it. It is not always next to the HIP runtime, where the
// frontend looks by itself: the ROCm Python packages install the two into
// different directories.
//
// Sets `from_environment` to whether the directory is the user's.
std::string BackendLibraryDirectory(bool* from_environment) {
  const char* directory = std::getenv(kBackendLibraryPathEnv);
  // The frontend takes absolute directories alone, and ignores other values.
  *from_environment = directory != nullptr && directory[0] == '/';
  if (*from_environment) {
    return directory;
  }
  return LoadedLibraryDirectory("libMIOpen.so");
}

LoadedHipDnn LoadHipDnnOnce() {
  LoadedHipDnn hipdnn;
  bool from_environment = false;
  const std::string directory = BackendLibraryDirectory(&from_environment);
  const std::string path = directory.empty()
                               ? std::string(kBackendLibrary)
                               : absl::StrCat(directory, "/", kBackendLibrary);

  // hipDNN's frontend loads the backend library itself, at its first call,
  // and each shared object that has the header-only frontend in it does so
  // on its own: by the directory that it is told, next to itself and to the
  // HIP runtime, and by the name of the library. Load the library here, ahead
  // of all of them. A library that is loaded is what a search by name ends
  // at, so every such shared object gets this one, whatever else it tries
  // first: XLA can be one shared object, as in a Python package, or one per
  // library, as in its tests.
  //
  // The library stays loaded, as it does when the frontend loads it.
  void* library = nullptr;
  absl::Status loaded =
      tsl::Env::Default()->LoadDynamicLibrary(path.c_str(), &library);
  if (!loaded.ok()) {
    hipdnn.status = absl::FailedPreconditionError(absl::StrCat(
        "hipDNN is not usable: its backend library could not be loaded: ",
        loaded.message(), "\n", HipDnnInstallationHint()));
    return hipdnn;
  }

  // The frontend of this shared object is told the directory as well, for it
  // to look nowhere else first. What a user asks for through the environment
  // already has that effect.
  if (!directory.empty() && !from_environment) {
    const absl::Status pointed = CatchHipDnnExceptions([&]() -> absl::Status {
      if (!hipdnn_frontend::setBackendLibraryPath_ext(directory)) {
        VLOG(1) << "The hipDNN frontend had searched for its backend library "
                   "before it was pointed at "
                << directory;
      }
      return absl::OkStatus();
    });
    if (!pointed.ok()) {
      hipdnn.status = pointed;
      return hipdnn;
    }
  }

  // The frontend works with the backend libraries of its own major version,
  // and puts a backend in the place of another one that fails every call.
  // Check here, where the versions are known, for an error that names them.
  void* version_symbol = nullptr;
  loaded = tsl::Env::Default()->GetSymbolFromLibrary(
      library, "hipdnnVersionString_ext", &version_symbol);
  if (!loaded.ok()) {
    hipdnn.status = absl::FailedPreconditionError(absl::StrCat(
        "hipDNN is not usable: ", path,
        " is not a hipDNN backend library that tells its version: ",
        loaded.message(), "\n", HipDnnInstallationHint()));
    return hipdnn;
  }
  using VersionFunction = const char* (*)();
  const char* version = reinterpret_cast<VersionFunction>(version_symbol)();
  hipdnn.version = version != nullptr ? version : "";
  const std::vector<absl::string_view> parts =
      absl::StrSplit(hipdnn.version, '.');
  int major = -1;
  if (parts.empty() || !absl::SimpleAtoi(parts[0], &major) ||
      major != HIPDNN_FRONTEND_VERSION_MAJOR) {
    hipdnn.status = absl::FailedPreconditionError(absl::StrCat(
        "hipDNN is not usable: the backend library ", path, " has version '",
        hipdnn.version, "', and XLA is built with the hipDNN frontend of ",
        "version ", GetHipDnnFrontendVersion().ToString(),
        ". The two need the same major version.\n", HipDnnInstallationHint()));
    return hipdnn;
  }

  LOG(INFO) << "Loaded hipDNN version " << hipdnn.version << " (frontend "
            << GetHipDnnFrontendVersion().ToString() << ") from " << path;
  return hipdnn;
}

const LoadedHipDnn& GetLoadedHipDnn() {
  static const absl::NoDestructor<LoadedHipDnn> hipdnn(LoadHipDnnOnce());
  return *hipdnn;
}

}  // namespace

absl::Status LoadHipDnn() { return GetLoadedHipDnn().status; }

absl::StatusOr<std::string> GetLoadedHipDnnVersionString() {
  const LoadedHipDnn& hipdnn = GetLoadedHipDnn();
  ABSL_RETURN_IF_ERROR(hipdnn.status);
  return hipdnn.version;
}

absl::StatusOr<SemanticVersion> GetLoadedHipDnnVersion() {
  ABSL_ASSIGN_OR_RETURN(const std::string version,
                        GetLoadedHipDnnVersionString());
  // The version is "MAJOR.MINOR.PATCH.TWEAK", where TWEAK is a commit.
  const std::vector<absl::string_view> parts =
      absl::StrSplit(version, absl::MaxSplits('.', 3));
  if (parts.size() < 3) {
    return absl::InternalError(
        absl::StrCat("Unexpected hipDNN version: '", version, "'"));
  }
  return SemanticVersion::ParseFromString(
      absl::StrCat(parts[0], ".", parts[1], ".", parts[2]));
}

SemanticVersion GetHipDnnFrontendVersion() {
  return SemanticVersion(HIPDNN_FRONTEND_VERSION_MAJOR,
                         HIPDNN_FRONTEND_VERSION_MINOR,
                         HIPDNN_FRONTEND_VERSION_PATCH);
}

absl::StatusOr<std::vector<std::string>> GetLoadedHipDnnEnginePlugins(
    cudnnHandle_t handle) {
  return CatchHipDnnExceptions(
      [&]() -> absl::StatusOr<std::vector<std::string>> {
        std::vector<std::filesystem::path> paths;
        const hipdnn_frontend::Error error =
            hipdnn_frontend::getLoadedEnginePluginPaths(handle, paths);
        if (error.is_bad()) {
          return absl::InternalError(
              absl::StrCat("hipDNN could not list its engine plugins: ",
                           error.get_message()));
        }
        std::vector<std::string> names;
        names.reserve(paths.size());
        for (const std::filesystem::path& path : paths) {
          names.push_back(path.filename().native());
        }
        return names;
      });
}

std::string HipDnnInstallationHint() {
  return absl::StrCat(
      "hipDNN is part of the ROCm SDK. Its backend library (", kBackendLibrary,
      ") is loaded at run time, from the directory of MIOpen unless ",
      kBackendLibraryPathEnv,
      " names another, and loads its engine plugins from "
      "hipdnn_plugins/engines next to itself unless HIPDNN_PLUGIN_DIR names "
      "another directory. Run with HIPDNN_LOG_LEVEL=info to have hipDNN log "
      "what it loads, or without --xla_gpu_enable_hipdnn to use MIOpen "
      "instead.");
}

absl::Status ToStatus(cudnnStatus_t status, absl::string_view detail) {
  if (status == CUDNN_STATUS_SUCCESS) {
    return absl::OkStatus();
  }
  return CatchHipDnnExceptions([&]() -> absl::Status {
    const char* error = cudnnGetErrorString(status);
    return absl::InternalError(
        absl::StrCat("hipDNN error: ", error != nullptr ? error : "<unknown>",
                     " (status ", static_cast<int>(status), ")",
                     detail.empty() ? "" : absl::StrCat(": ", detail)));
  });
}

}  // namespace rocm
}  // namespace stream_executor
