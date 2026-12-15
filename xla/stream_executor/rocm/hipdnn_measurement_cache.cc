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

#include "xla/stream_executor/rocm/hipdnn_measurement_cache.h"

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>

#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/strings/ascii.h"
#include "absl/strings/escaping.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/time/clock.h"
#include "google/protobuf/text_format.h"
#include "tsl/platform/path.h"
#include "tsl/platform/protobuf.h"  // IWYU pragma: keep
#include "xla/stream_executor/rocm/hipdnn_graph_spec.pb.h"
#include "xla/tsl/lib/strings/proto_serialization.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/sha256.h"

namespace stream_executor {
namespace gpu {
namespace {

// Part of what the name of every file is a hash of. Bump it when what an
// entry means changes: the entries that exist are then not found any more.
constexpr int kFormatVersion = 1;

constexpr char kSubdirectory[] = "hipdnn";

// Hex digits of a file name: 160 bits of a SHA-256. What an entry is about is
// compared when it is loaded, so this only has to keep names apart.
constexpr int kHashLength = 40;

std::string Hash(absl::string_view text) {
  const std::array<uint8_t, tsl::SHA256::kDigestSize> hash =
      tsl::SHA256::Hash(text);
  return absl::BytesToHexString(
             absl::string_view(reinterpret_cast<const char*>(hash.data()),
                               hash.size()))
      .substr(0, kHashLength);
}

// The fields of an entry that say what was measured.
HipDnnMeasuredGraph Subject(const HipDnnMeasuredGraph& measured) {
  HipDnnMeasuredGraph subject;
  *subject.mutable_spec() = measured.spec();
  subject.set_require_determinism(measured.require_determinism());
  subject.set_measured_with(measured.measured_with());
  subject.set_device(measured.device());
  return subject;
}

std::string Serialized(const HipDnnMeasuredGraph& subject) {
  std::string serialized;
  // Cannot fail for a message of this size; an empty string then stands for
  // every graph, and the comparison on load keeps them apart.
  tsl::SerializeToStringDeterministic(subject, &serialized);
  return serialized;
}

// A graph name as part of a file name.
std::string FileNamePart(absl::string_view name) {
  std::string part(name.substr(0, 40));
  for (char& c : part) {
    if (!absl::ascii_isalnum(static_cast<unsigned char>(c)) && c != '-') {
      c = '_';
    }
  }
  return part.empty() ? "graph" : part;
}

template <typename Entry>
std::optional<Entry> Load(const std::string& path) {
  tsl::Env* env = tsl::Env::Default();
  if (!env->FileExists(path).ok()) {
    return std::nullopt;
  }
  std::string text;
  if (const absl::Status status = tsl::ReadFileToString(env, path, &text);
      !status.ok()) {
    LOG(WARNING) << "Cannot read the hipDNN measurement " << path << ": "
                 << status;
    return std::nullopt;
  }
  Entry entry;
  if (!tsl::protobuf::TextFormat::ParseFromString(text, &entry)) {
    LOG(WARNING) << "The hipDNN measurement " << path
                 << " is not readable and is ignored.";
    return std::nullopt;
  }
  return entry;
}

template <typename Entry>
void Store(const std::string& path, const Entry& entry) {
  static std::atomic<int64_t> files_written{0};
  tsl::Env* env = tsl::Env::Default();
  std::string text;
  if (!tsl::protobuf::TextFormat::PrintToString(entry, &text)) {
    LOG(WARNING) << "Cannot print the hipDNN measurement for " << path;
    return;
  }
  // Written under another name and renamed: a process that looks for the
  // entry meanwhile finds all of it or nothing.
  const std::string temporary_path = absl::StrCat(
      path, ".tmp_", env->GetProcessId(), "_", absl::GetCurrentTimeNanos(), "_",
      files_written.fetch_add(1));
  absl::Status status =
      env->RecursivelyCreateDir(std::string(tsl::io::Dirname(path)));
  if (status.ok()) {
    status = tsl::WriteStringToFile(env, temporary_path, text);
  }
  if (status.ok()) {
    status = env->RenameFile(temporary_path, path);
  }
  if (!status.ok()) {
    env->DeleteFile(temporary_path).IgnoreError();
    // One line for a directory that cannot be written to, not one per graph.
    LOG_FIRST_N(WARNING, 1)
        << "Cannot keep the hipDNN measurement " << path << ": " << status
        << ". Later processes will measure again.";
    VLOG(1) << "hipDNN measurement not kept: " << path << ": " << status;
    return;
  }
  VLOG(1) << "hipDNN measurement kept: " << path;
}

}  // namespace

std::string HipDnnMeasuredGraphPath(absl::string_view directory,
                                    const HipDnnMeasuredGraph& measured) {
  const std::string hash = Hash(absl::StrCat("graph ", kFormatVersion, "\n",
                                             Serialized(Subject(measured))));
  return tsl::io::JoinPath(directory, kSubdirectory,
                           absl::StrCat(FileNamePart(measured.spec().name()),
                                        "_", hash, ".textproto"));
}

std::string HipDnnMeasuredCopyPath(absl::string_view directory,
                                   const HipDnnMeasuredCopy& measured) {
  const std::string hash =
      Hash(absl::StrCat("copy ", kFormatVersion, "\n", measured.device()));
  return tsl::io::JoinPath(
      directory, kSubdirectory,
      absl::StrCat("copy_", measured.byte_size(), "_", hash, ".textproto"));
}

std::optional<HipDnnMeasuredGraph> LoadHipDnnMeasuredGraph(
    absl::string_view directory, const HipDnnMeasuredGraph& measured) {
  const std::string path = HipDnnMeasuredGraphPath(directory, measured);
  std::optional<HipDnnMeasuredGraph> entry = Load<HipDnnMeasuredGraph>(path);
  if (!entry.has_value()) {
    return std::nullopt;
  }
  if (Serialized(Subject(*entry)) != Serialized(Subject(measured))) {
    VLOG(1) << "The hipDNN measurement " << path
            << " is about another graph and is ignored.";
    return std::nullopt;
  }
  if (!std::isfinite(entry->execution_ms()) || entry->execution_ms() <= 0) {
    VLOG(1) << "The hipDNN measurement " << path
            << " has no execution time and is ignored.";
    return std::nullopt;
  }
  return entry;
}

void StoreHipDnnMeasuredGraph(absl::string_view directory,
                              const HipDnnMeasuredGraph& measured) {
  Store(HipDnnMeasuredGraphPath(directory, measured), measured);
}

std::optional<HipDnnMeasuredCopy> LoadHipDnnMeasuredCopy(
    absl::string_view directory, const HipDnnMeasuredCopy& measured) {
  const std::string path = HipDnnMeasuredCopyPath(directory, measured);
  std::optional<HipDnnMeasuredCopy> entry = Load<HipDnnMeasuredCopy>(path);
  if (!entry.has_value()) {
    return std::nullopt;
  }
  if (entry->device() != measured.device() ||
      entry->byte_size() != measured.byte_size() ||
      !std::isfinite(entry->copy_ms()) || entry->copy_ms() <= 0) {
    VLOG(1) << "The hipDNN measurement " << path
            << " is about another copy and is ignored.";
    return std::nullopt;
  }
  return entry;
}

void StoreHipDnnMeasuredCopy(absl::string_view directory,
                             const HipDnnMeasuredCopy& measured) {
  Store(HipDnnMeasuredCopyPath(directory, measured), measured);
}

}  // namespace gpu
}  // namespace stream_executor
