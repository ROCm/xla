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

#include "xla/backends/core/autotuner/autotuner.h"

#include <algorithm>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/log/vlog_is_on.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/blocking_counter.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "google/protobuf/text_format.h"
#include "xla/autotune_results.pb.h"
#include "xla/autotuning.pb.h"
#include "xla/backends/core/autotuner/autotune_fingerprint.h"
#include "xla/backends/core/autotuner/autotuner_cache_interface.h"
#include "xla/backends/core/autotuner/autotuning.pb.h"
#include "xla/backends/core/autotuner/backends.pb.h"
#include "xla/backends/core/autotuner/codegen_backend.h"
#include "xla/backends/core/autotuner/codegen_orchestrator.h"
#include "xla/backends/core/autotuner/config_runner.h"
#include "xla/backends/core/autotuner/config_selector.h"
#include "xla/backends/core/autotuner/hlo_extractor.h"
#include "xla/backends/core/autotuner/profiler.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/status_macros.h"
#include "xla/tsl/concurrency/executor.h"
#include "xla/tsl/concurrency/future.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/tsl/util/sorted_range.h"
#include "tsl/platform/protobuf.h"

namespace xla {
namespace {

// Moves the successfully compiled candidates into `candidates` and turns the
// rest into `kCompilationFailed` profiles.
void SplitCompiledCandidates(
    std::vector<CodegenOrchestrator::MaybeExecutableCandidate> maybe_candidates,
    std::vector<ConfigRunner::ExecutableCandidate>& candidates,
    std::vector<ConfigRunner::ConfigProfile>& compilation_failures) {
  for (auto& maybe_candidate : maybe_candidates) {
    if (maybe_candidate.executable.ok()) {
      candidates.push_back({std::move(maybe_candidate.config),
                            std::move(maybe_candidate.executable.value())});
    } else {
      compilation_failures.push_back(
          {std::move(maybe_candidate.config),
           ConfigRunner::Failure{
               ConfigRunner::FailureKind::kCompilationFailed,
               maybe_candidate.executable.status().ToString()}});
    }
  }
}

void PopulateMetadata(autotuner::AllRawConfigProfiles& profiles,
                      const AutotuneCacheContext& cache_context) {
  profiles.set_device(cache_context.device());
  profiles.set_explicit_version(cache_context.explicit_version());
  profiles.set_codegen_version(cache_context.codegen_version());
  for (const auto& [backend, version] :
       tsl::SortedRange(cache_context.per_backend_versions())) {
    (*profiles
          .mutable_per_backend_versions())[autotuner::Backend_Name(backend)] =
        version;
  }
}

}  // namespace

absl::StatusOr<std::unique_ptr<Autotuner>> Autotuner::Create(
    absl_nonnull std::unique_ptr<CodegenOrchestrator> orchestrator,
    std::vector<absl_nonnull std::unique_ptr<Profiler>> profilers,
    Options options, tsl::thread::ThreadPool* thread_pool) {
  std::vector<absl_nonnull std::unique_ptr<ConfigRunner>> config_runners;
  TF_RET_CHECK(!profilers.empty())
      << "At least one profiler is required to create an Autotuner.";
  TF_RET_CHECK(orchestrator != nullptr)
      << "CodegenOrchestrator is required to create an Autotuner.";
  config_runners.reserve(profilers.size());
  for (auto& profiler : profilers) {
    ABSL_ASSIGN_OR_RETURN(
        config_runners.emplace_back(),
        ConfigRunner::Create(std::move(profiler),
                             options.correctness_check_options));
  }

  CodegenOrchestrator* orchestrator_ptr = orchestrator.get();
  return absl::WrapUnique(new Autotuner(
      std::move(orchestrator), *orchestrator_ptr, std::move(config_runners),
      std::move(options), thread_pool));
}

absl::StatusOr<std::unique_ptr<Autotuner>> Autotuner::Create(
    CodegenOrchestrator& orchestrator,
    std::vector<absl_nonnull std::unique_ptr<Profiler>> profilers,
    Options options, tsl::thread::ThreadPool* thread_pool) {
  std::vector<absl_nonnull std::unique_ptr<ConfigRunner>> config_runners;
  TF_RET_CHECK(!profilers.empty())
      << "At least one profiler is required to create an Autotuner.";
  config_runners.reserve(profilers.size());
  for (auto& profiler : profilers) {
    ABSL_ASSIGN_OR_RETURN(
        config_runners.emplace_back(),
        ConfigRunner::Create(std::move(profiler),
                             options.correctness_check_options));
  }

  return absl::WrapUnique(new Autotuner(nullptr, orchestrator,
                                        std::move(config_runners),
                                        std::move(options), thread_pool));
}

Autotuner::Autotuner(
    std::unique_ptr<CodegenOrchestrator> owned_orchestrator,
    CodegenOrchestrator& orchestrator,
    std::vector<absl_nonnull std::unique_ptr<ConfigRunner>> runners,
    Options options, tsl::thread::ThreadPool* thread_pool)
    : options_(std::move(options)),
      owned_orchestrator_(std::move(owned_orchestrator)),
      orchestrator_(&orchestrator),
      runners_(std::move(runners)),
      thread_pool_(thread_pool) {}

absl::StatusOr<std::vector<Autotuner::TuningResult>> Autotuner::TuneConfigs(
    const HloModule& module, const InstructionFilterFn& should_autotune) const {
  std::vector<EquivalentInstructions> instruction_groups =
      ExtractEquivalentInstructions(module, should_autotune);
  if (instruction_groups.empty()) {
    VLOG(1) << "No instructions to autotune.";
    return std::vector<TuningResult>{};
  }

  VLOG(1) << "Autotuning " << instruction_groups.size()
          << " unique HLO instruction groups.";

  std::vector<const HloInstruction*> leaders;
  leaders.reserve(instruction_groups.size());
  for (int i = 0; i < instruction_groups.size(); ++i) {
    const EquivalentInstructions& group = instruction_groups[i];
    TF_RET_CHECK(!group.empty()) << "Instruction group cannot be empty.";
    leaders.push_back(group.front());
  }

  std::vector<TuningResult> tuning_results;
  absl::Status combined_status = absl::OkStatus();

  // Tuning one group at a time only pays off while there are idle runners;
  // otherwise the groups themselves already keep every runner busy.
  if (options_.configs_per_shard_shortlist > 0 && thread_pool_ != nullptr &&
      leaders.size() < runners_.size()) {
    for (int i = 0; i < leaders.size(); ++i) {
      absl::StatusOr<Config> config_or = GetTunedConfigSharded(leaders[i]);
      if (config_or.ok()) {
        tuning_results.push_back(
            TuningResult{leaders[i], std::move(*config_or)});
        continue;
      }
      LOG(ERROR) << "Autotuning failed for instruction group " << i << ": "
                 << config_or.status();
      combined_status.Update(config_or.status());
    }
    ABSL_RETURN_IF_ERROR(combined_status);
    return tuning_results;
  }

  std::vector<tsl::Future<Config>> future_configs;
  future_configs.reserve(leaders.size());
  for (const HloInstruction* leader : leaders) {
    future_configs.push_back(GetTunedConfig(leader));
  }

  // Await and verify all configuration selections.
  for (int i = 0; i < future_configs.size(); ++i) {
    absl::StatusOr<Config> config_or = std::move(future_configs[i]).Await();
    if (config_or.ok()) {
      tuning_results.push_back(TuningResult{leaders[i], std::move(*config_or)});
      continue;
    }

    LOG(ERROR) << "Autotuning failed for instruction group " << i << ": "
               << config_or.status();
    combined_status.Update(config_or.status());
  }
  ABSL_RETURN_IF_ERROR(combined_status);
  return tuning_results;
}

int Autotuner::GetNextRunnerIndex() const {
  absl::MutexLock lock(runner_mu_);
  int index = next_runner_index_;
  next_runner_index_ = (next_runner_index_ + 1) % runners_.size();
  return index;
}

tsl::Future<Autotuner::Config> Autotuner::GetTunedConfig(
    const HloInstruction* absl_nonnull instr) const {
  return GetTunedConfig(instr, GetNextRunnerIndex());
}

tsl::Future<Autotuner::Config> Autotuner::GetTunedConfig(
    const HloInstruction* absl_nonnull instr, int runner_index) const {
  ABSL_ASSIGN_OR_RETURN(
      std::vector<CodegenOrchestrator::Config> supported_configs,
      orchestrator_->GetSupportedConfigs(*instr));
  if (supported_configs.empty()) {
    return absl::NotFoundError(absl::StrCat(
        "No supported configs found for HLO: ", instr->ToString()));
  }

  if (supported_configs.size() == 1) {
    VLOG(1) << "Found only one supported config: "
            << supported_configs[0].ToString();
    return std::move(supported_configs[0]);
  }

  tsl::Future<std::vector<CodegenOrchestrator::MaybeExecutableCandidate>>
      maybe_candidates = orchestrator_->CompileAll(
          *instr, std::move(supported_configs), thread_pool_);

  return std::move(maybe_candidates)
      .Map([instr, runner_index,
            this](std::vector<CodegenOrchestrator::MaybeExecutableCandidate>
                      maybe_candidates) mutable -> absl::StatusOr<Config> {
        std::vector<ConfigRunner::ExecutableCandidate> candidates;
        std::vector<ConfigRunner::ConfigProfile> compilation_failures;
        SplitCompiledCandidates(std::move(maybe_candidates), candidates,
                                compilation_failures);
        return SelectBestConfig(*instr, std::move(candidates),
                                std::move(compilation_failures), runner_index);
      });
}

absl::StatusOr<Autotuner::Config> Autotuner::SelectBestConfig(
    const HloInstruction& instr,
    std::vector<ConfigRunner::ExecutableCandidate> candidates,
    std::vector<ConfigRunner::ConfigProfile> compilation_failures,
    int runner_index) const {
  if (candidates.empty()) {
    LogConfigProfiles(instr, {}, compilation_failures);
    return absl::InternalError("No candidates could be compiled.");
  }

  if (candidates.size() == 1) {
    LogConfigProfiles(instr, {}, compilation_failures);
    VLOG(1) << "Using the only compilable config: "
            << candidates[0].config.ToString();
    return std::move(candidates[0].config);
  }

  VLOG(1) << "Using runner " << runner_index;

  ABSL_ASSIGN_OR_RETURN(
      std::vector<ConfigRunner::ConfigProfile> profiles,
      runners_[runner_index]->ProfileAll(std::move(candidates), &instr,
                                         options_.excluded_backends));

  LogConfigProfiles(instr, profiles, compilation_failures);

  TF_RET_CHECK(!profiles.empty())
      << "No configs could be profiled." << instr.ToString();

  ABSL_ASSIGN_OR_RETURN(
      ConfigRunner::ConfigProfile best_profile,
      PickBestConfig(profiles, options_.scratch_bytes_window_size_us,
                     options_.excluded_backends, options_.preferred_backend));

  return std::move(best_profile.config);
}

absl::StatusOr<Autotuner::Config> Autotuner::GetTunedConfigSharded(
    const HloInstruction* absl_nonnull instr) const {
  ABSL_ASSIGN_OR_RETURN(
      std::vector<CodegenOrchestrator::Config> supported_configs,
      orchestrator_->GetSupportedConfigs(*instr));
  if (supported_configs.empty()) {
    return absl::NotFoundError(absl::StrCat(
        "No supported configs found for HLO: ", instr->ToString()));
  }

  if (supported_configs.size() == 1) {
    VLOG(1) << "Found only one supported config: "
            << supported_configs[0].ToString();
    return std::move(supported_configs[0]);
  }

  ABSL_ASSIGN_OR_RETURN(
      std::vector<CodegenOrchestrator::MaybeExecutableCandidate>
          maybe_candidates,
      orchestrator_
          ->CompileAll(*instr, std::move(supported_configs), thread_pool_)
          .Await());

  std::vector<ConfigRunner::ExecutableCandidate> candidates;
  std::vector<ConfigRunner::ConfigProfile> compilation_failures;
  SplitCompiledCandidates(std::move(maybe_candidates), candidates,
                          compilation_failures);

  const int num_shards = runners_.size();
  const int shortlist_size = options_.configs_per_shard_shortlist;
  const int num_candidates = candidates.size();
  // Sharding only pays off while a shard keeps more configs than it hands to
  // the second round.
  if (num_candidates <= num_shards * shortlist_size) {
    return SelectBestConfig(*instr, std::move(candidates),
                            std::move(compilation_failures),
                            /*runner_index=*/0);
  }

  // Deal the candidates out round-robin, so that `i % num_shards` recovers the
  // shard a candidate was profiled on.
  std::vector<std::vector<ConfigRunner::ExecutableCandidate>> shards(
      num_shards);
  for (int i = 0; i < num_candidates; ++i) {
    shards[i % num_shards].push_back(std::move(candidates[i]));
  }

  VLOG(1) << "Profiling " << num_candidates << " configs across " << num_shards
          << " runners.";

  std::vector<absl::StatusOr<std::vector<ConfigRunner::ConfigProfile>>>
      shard_profiles(num_shards);
  absl::BlockingCounter counter(num_shards);
  tsl::Executor* executor = thread_pool_->AsExecutor();
  for (int shard = 0; shard < num_shards; ++shard) {
    executor->Execute([&, shard]() {
      shard_profiles[shard] = runners_[shard]->ProfileAll(
          std::move(shards[shard]), instr, options_.excluded_backends);
      counter.DecrementCount();
    });
  }
  counter.Wait();

  std::vector<ConfigRunner::ConfigProfile> profiles(num_candidates);
  for (int shard = 0; shard < num_shards; ++shard) {
    ABSL_RETURN_IF_ERROR(shard_profiles[shard].status());
    std::vector<ConfigRunner::ConfigProfile>& shard_profile =
        *shard_profiles[shard];
    for (int j = 0; j < static_cast<int>(shard_profile.size()); ++j) {
      profiles[j * num_shards + shard] = std::move(shard_profile[j]);
    }
  }

  // Keep the fastest configs of every shard rather than a global top-N: a
  // global list would favour whichever device happens to clock highest.
  std::vector<std::vector<int>> eligible_per_shard(num_shards);
  for (int i : EligibleProfileIndices(profiles, options_.excluded_backends,
                                      options_.preferred_backend)) {
    eligible_per_shard[i % num_shards].push_back(i);
  }
  std::vector<int> shortlist;
  for (std::vector<int>& indices : eligible_per_shard) {
    int keep = std::min<int>(indices.size(), shortlist_size);
    absl::c_partial_sort(indices, indices.begin() + keep, [&](int a, int b) {
      return profiles[a].duration < profiles[b].duration;
    });
    indices.resize(keep);
    shortlist.insert(shortlist.end(), indices.begin(), indices.end());
  }

  if (shortlist.empty()) {
    LogConfigProfiles(*instr, profiles, compilation_failures);
    // Nothing is eligible; let PickBestConfig report the combined failures.
    ABSL_ASSIGN_OR_RETURN(
        ConfigRunner::ConfigProfile best_profile,
        PickBestConfig(profiles, options_.scratch_bytes_window_size_us,
                       options_.excluded_backends, options_.preferred_backend));
    return std::move(best_profile.config);
  }

  // The first round consumed the executables, so recompile the shortlist.
  std::vector<CodegenOrchestrator::Config> shortlist_configs;
  shortlist_configs.reserve(shortlist.size());
  for (int i : shortlist) {
    shortlist_configs.push_back(CodegenOrchestrator::Config{
        profiles[i].config.codegen_backend,
        std::make_unique<BackendConfig>(*profiles[i].config.backend_config)});
  }

  VLOG(1) << "Re-profiling the " << shortlist_configs.size()
          << " fastest configs on runner 0.";

  ABSL_ASSIGN_OR_RETURN(
      std::vector<CodegenOrchestrator::MaybeExecutableCandidate>
          shortlist_candidates,
      orchestrator_
          ->CompileAll(*instr, std::move(shortlist_configs), thread_pool_)
          .Await());

  std::vector<ConfigRunner::ExecutableCandidate> final_candidates;
  std::vector<int> final_to_merged;
  for (int j = 0; j < static_cast<int>(shortlist_candidates.size()); ++j) {
    CodegenOrchestrator::MaybeExecutableCandidate& candidate =
        shortlist_candidates[j];
    if (candidate.executable.ok()) {
      final_candidates.push_back({std::move(candidate.config),
                                  std::move(candidate.executable.value())});
      final_to_merged.push_back(shortlist[j]);
    } else {
      profiles[shortlist[j]].failure =
          ConfigRunner::Failure{ConfigRunner::FailureKind::kCompilationFailed,
                                candidate.executable.status().ToString()};
    }
  }
  TF_RET_CHECK(!final_candidates.empty())
      << "No shortlisted config could be recompiled for HLO: "
      << instr->ToString();

  ABSL_ASSIGN_OR_RETURN(
      std::vector<ConfigRunner::ConfigProfile> final_profiles,
      runners_[0]->ProfileAll(std::move(final_candidates), instr,
                              options_.excluded_backends));
  TF_RET_CHECK(final_profiles.size() == final_to_merged.size());

  // Durations measured on different devices are not comparable, so the second
  // round replaces the measurements of the configs it re-profiled, and only
  // those configs take part in the selection.
  for (int j = 0; j < static_cast<int>(final_profiles.size()); ++j) {
    profiles[final_to_merged[j]] = std::move(final_profiles[j]);
  }
  LogConfigProfiles(*instr, profiles, compilation_failures);

  std::vector<ConfigRunner::ConfigProfile> selection;
  selection.reserve(final_to_merged.size());
  for (int i : final_to_merged) {
    selection.push_back(std::move(profiles[i]));
  }

  ABSL_ASSIGN_OR_RETURN(
      ConfigRunner::ConfigProfile best_profile,
      PickBestConfig(selection, options_.scratch_bytes_window_size_us,
                     options_.excluded_backends, options_.preferred_backend));

  return std::move(best_profile.config);
}

void Autotuner::LogConfigProfiles(
    const HloInstruction& instr,
    absl::Span<const ConfigRunner::ConfigProfile> profiles,
    absl::Span<const ConfigRunner::ConfigProfile> compilation_failures) const {
  for (const auto& profile : profiles) {
    VLOG(2) << profile.ToString(/*verbose=*/VLOG_IS_ON(3));
  }
  for (const auto& result : compilation_failures) {
    VLOG(2) << result.ToString(/*verbose=*/VLOG_IS_ON(3));
  }

  if (options_.dump_logs_to.empty()) {
    return;
  }

  if (options_.use_new_logging_format) {
    autotuner::InstructionRawConfigProfiles instruction_profile;
    instruction_profile.set_hlo_fingerprint(
        xla::AutotuneFingerprintToString(GetHloFingerprint(instr)));
    instruction_profile.set_hlo_text(instr.ToString());

    for (const auto& profile : profiles) {
      if (profile.failure.has_value()) {
        *instruction_profile.add_failed_configs() =
            profile.ToFailedConfigsProto();
      } else {
        *instruction_profile.add_config_profiles() =
            profile.ToConfigProfileProto();
      }
    }
    for (const auto& failed_config : compilation_failures) {
      *instruction_profile.add_failed_configs() =
          failed_config.ToFailedConfigsProto();
    }

    absl::MutexLock lock(logs_mutex_);
    if (raw_profiles_.codegen_options_fingerprint().empty() &&
        instr.GetModule() != nullptr) {
      raw_profiles_.set_codegen_options_fingerprint(
          GetCodegenOptionsFingerprint(
              instr.GetModule()->config().debug_options()));
    }
    *raw_profiles_.add_instruction_profiles() = std::move(instruction_profile);
  } else {
    AutotuningLog log;
    log.mutable_instr()->PackFrom(instr.ToProto());
    for (const auto& profile : profiles) {
      *log.add_results() = profile.ToProto();
    }
    for (const auto& failed_config : compilation_failures) {
      *log.add_results() = failed_config.ToProto();
    }
    absl::MutexLock lock(logs_mutex_);
    *logs_.add_logs() = std::move(log);
  }
}

absl::Status Autotuner::DumpTuningLogs() {
  if (options_.dump_logs_to.empty()) {
    return absl::OkStatus();
  }
  std::string textproto;
  tsl::protobuf::TextFormat::Printer printer;
  printer.SetExpandAny(true);
  if (options_.use_new_logging_format) {
    autotuner::AllRawConfigProfiles profiles_to_dump;
    {
      absl::MutexLock lock(logs_mutex_);
      if (raw_profiles_.instruction_profiles().empty()) {
        return absl::OkStatus();
      }
      if (options_.cache_context.has_value()) {
        PopulateMetadata(raw_profiles_, options_.cache_context.value());
      }
      profiles_to_dump = std::move(raw_profiles_);
    }
    if (!printer.PrintToString(profiles_to_dump, &textproto)) {
      return absl::InternalError(
          "Failed to convert AllRawConfigProfiles to textproto.");
    }
  } else {
    AutotuningLogs logs_to_dump;
    {
      absl::MutexLock lock(logs_mutex_);
      if (logs_.logs().empty()) {
        return absl::OkStatus();
      }
      logs_to_dump = std::move(logs_);
    }
    if (!printer.PrintToString(logs_to_dump, &textproto)) {
      return absl::InternalError(
          "Failed to convert AutotuningLogs to textproto.");
    }
  }
  ABSL_RETURN_IF_ERROR(tsl::AppendStringToFile(
      tsl::Env::Default(), options_.dump_logs_to, textproto));
  VLOG(1) << "Autotune logs appended to file: " << options_.dump_logs_to;
  return absl::OkStatus();
}

}  // namespace xla
