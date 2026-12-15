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

// A measuring harness, not a test of behaviour: it compiles every config that
// the autotuner backends offer for a matrix product, times each one with the
// autotuner's own profiler, and prints one line per config. It is how the
// kernels that FlyDSL, Triton and the BLAS library produce for the same
// product are compared, with the measuring held fixed.
//
// It is controlled by environment variables (pass them with --test_env):
//   GEMM_TIMING_SHAPES    MxKxN;MxKxN;...      (default 1024x1024x1024)
//                         MxKxN:layout says how A and B are stored: mk_kn
//                         (A[M,K] and B[K,N], the default), km_kn (A[K,M]),
//                         mk_nk (B[N,K]) or km_nk (both)
//   GEMM_TIMING_BACKENDS  names, comma-separated (default: every backend)
//   GEMM_TIMING_RUNS      timed runs per measurement         (default 10)
//   GEMM_TIMING_REPEATS   measurements per config            (default 3)
//   GEMM_TIMING_FLUSH     1 flushes the caches before every timed run, as
//                         the autotuner does; 0 leaves them warm (default 1)
//   GEMM_TIMING_DUMP_DIR  where to write the code object of every config
//                         (default: not written)
//   GEMM_TIMING_CONFIGS   the configs to run, as BACKEND:index separated by
//                         commas, e.g. TRITON:4,FLYDSL:9 (default: all)
//   GEMM_TIMING_EXPRESSIONS  what the fusion computes around the product,
//                         separated by ';' (default plain): plain, neg, relu,
//                         scale (3 * C), shift (C + 1), bias (C + b, b[N]),
//                         bias_relu (max(C + b, 0)), scale_a ((1.5 * A) * B),
//                         scale_a_neg_b ((1.5 * A) * -B), scale_a_bias_relu
//                         (max((1.5 * A) * B + b, 0)). Every expression is
//                         its own fusion, with its own reference.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/base/casts.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/core/autotuner/backends.pb.h"
#include "xla/backends/core/autotuner/codegen_backend.h"
#include "xla/backends/core/autotuner/profiler.h"
#include "xla/backends/core/mlir_context_pool.h"
#include "xla/backends/gpu/codegen/emitters/mlir_kernel_emitter.h"
#include "xla/backends/gpu/core/autotuner/factory.h"
#include "xla/backends/gpu/core/autotuner/gpu_profiler.h"
#include "xla/backends/gpu/hlo/analysis/alias_info.h"
#include "xla/backends/gpu/runtime/custom_kernel_thunk.h"
#include "xla/backends/gpu/runtime/gpu_executable.h"
#include "xla/backends/gpu/runtime/kernel_thunk.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/service/compiler.h"
#include "xla/service/executable.h"
#include "xla/service/platform_util.h"
#include "xla/service/shaped_buffer.h"
#include "xla/shape.h"
#include "xla/stream_executor/kernel_spec.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform/platform_object_registry.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/stream_executor_address_allocator.h"
#include "xla/xla.pb.h"
#include "tsl/platform/protobuf.h"

namespace xla {
namespace gpu {
namespace {

se::Platform* GetDefaultPlatform() {
  absl::StatusOr<se::Platform*> platform = PlatformUtil::GetDefaultPlatform();
  CHECK_OK(platform.status());
  return *platform;
}

std::unique_ptr<Compiler> GetCompilerForPlatform(se::Platform* platform) {
  absl::StatusOr<std::unique_ptr<Compiler>> compiler =
      Compiler::GetForPlatform(platform->id());
  CHECK_OK(compiler.status());
  return *std::move(compiler);
}

se::StreamExecutor* GetStreamExecutor(se::Platform* platform) {
  absl::StatusOr<se::StreamExecutor*> stream_executor =
      platform->ExecutorForDevice(0);
  CHECK_OK(stream_executor.status());
  return *stream_executor;
}

std::string GetEnv(const char* name, absl::string_view default_value) {
  const char* value = std::getenv(name);
  return value == nullptr || *value == '\0' ? std::string(default_value)
                                            : std::string(value);
}

int GetEnvInt(const char* name, int default_value) {
  int value = default_value;
  CHECK(absl::SimpleAtoi(GetEnv(name, absl::StrCat(default_value)), &value))
      << name;
  return value;
}

// What a fusion computes from the product `dot`, of type `$c`, as `root`:
// the lines of HLO, and whether it takes a third operand `p2`, a vector of
// one value for every column of the product. `before` are lines that compute
// the operands of the product, `lhs` and `rhs`, from the parameters `p0` and
// `p1`, of the types `$a` and `$b`.
struct Expression {
  absl::string_view lines;
  bool takes_vector = false;
  absl::string_view before;
  absl::string_view lhs = "p0";
  absl::string_view rhs = "p1";
};

std::optional<Expression> GetExpression(absl::string_view name) {
  constexpr absl::string_view kScaledA = R"(  factor = f32[] constant(1.5)
  factors = $a broadcast(factor), dimensions={}
  lhs = $a multiply(p0, factors)
)";
  if (name == "scale_a") {
    return Expression{.before = kScaledA, .lhs = "lhs"};
  }
  if (name == "scale_a_neg_b") {
    return Expression{.before = R"(  factor = f32[] constant(1.5)
  factors = $a broadcast(factor), dimensions={}
  lhs = $a multiply(p0, factors)
  rhs = $b negate(p1)
)",
                      .lhs = "lhs",
                      .rhs = "rhs"};
  }
  if (name == "scale_a_bias_relu") {
    return Expression{.lines = R"(  bias = $c broadcast(p2), dimensions={1}
  sum = $c add(dot, bias)
  zero = f32[] constant(0)
  zeros = $c broadcast(zero), dimensions={}
  ROOT root = $c maximum(sum, zeros)
)",
                      .takes_vector = true,
                      .before = kScaledA,
                      .lhs = "lhs"};
  }
  if (name == "plain") {
    return Expression{""};
  }
  if (name == "neg") {
    return Expression{"  ROOT root = $c negate(dot)\n"};
  }
  if (name == "relu") {
    return Expression{R"(  zero = f32[] constant(0)
  zeros = $c broadcast(zero), dimensions={}
  ROOT root = $c maximum(dot, zeros)
)"};
  }
  if (name == "scale") {
    return Expression{R"(  three = f32[] constant(3)
  threes = $c broadcast(three), dimensions={}
  ROOT root = $c multiply(dot, threes)
)"};
  }
  if (name == "shift") {
    return Expression{R"(  one = f32[] constant(1)
  ones = $c broadcast(one), dimensions={}
  ROOT root = $c add(dot, ones)
)"};
  }
  if (name == "bias") {
    return Expression{R"(  bias = $c broadcast(p2), dimensions={1}
  ROOT root = $c add(dot, bias)
)",
                      /*takes_vector=*/true};
  }
  if (name == "bias_relu") {
    return Expression{R"(  bias = $c broadcast(p2), dimensions={1}
  sum = $c add(dot, bias)
  zero = f32[] constant(0)
  zeros = $c broadcast(zero), dimensions={}
  ROOT root = $c maximum(sum, zeros)
)",
                      /*takes_vector=*/true};
  }
  return std::nullopt;
}

// `expression` of C[m,n] = A * B over k as the fusion that GemmFusion makes of
// it, before any backend was chosen for it. This is what the autotuner hands
// to its backends. A is stored as [m,k], or as [k,m] if `lhs_k_first`; B as
// [k,n], or as [n,k] if `rhs_n_first`.
std::string GemmFusion(int64_t m, int64_t k, int64_t n, bool lhs_k_first,
                       bool rhs_n_first, const Expression& expression) {
  const std::string lhs =
      lhs_k_first ? absl::StrCat(k, ",", m) : absl::StrCat(m, ",", k);
  const std::string rhs =
      rhs_n_first ? absl::StrCat(n, ",", k) : absl::StrCat(k, ",", n);
  const std::string product = absl::StrCat("f32[", m, ",", n, "]");
  const std::string vector =
      expression.takes_vector
          ? absl::StrCat("  p2 = f32[", n, "] parameter(2)\n")
          : "";
  const std::string before = absl::StrReplaceAll(
      expression.before, {{"$a", absl::StrCat("f32[", lhs, "]")},
                          {"$b", absl::StrCat("f32[", rhs, "]")}});
  return absl::StrCat(
      absl::Substitute(
          R"(
gemm {
  p0 = f32[$1] parameter(0)
  p1 = f32[$2] parameter(1)
$5$9  $6dot = $0 dot($7, $8),
    lhs_contracting_dims={$3}, rhs_contracting_dims={$4}
)",
          product, lhs, rhs, lhs_k_first ? 0 : 1, rhs_n_first ? 1 : 0, vector,
          expression.lines.empty() ? "ROOT " : "", expression.lhs,
          expression.rhs, before),
      absl::StrReplaceAll(expression.lines, {{"$c", product}}),
      absl::Substitute(
          R"(}

ENTRY main {
  p0 = f32[$1] parameter(0)
  p1 = f32[$2] parameter(1)
$3  ROOT fusion = $0 fusion(p0, p1$4), kind=kCustom, calls=gemm,
    backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
})",
          product, lhs, rhs, vector, expression.takes_vector ? ", p2" : ""));
}

std::string OneLine(const tsl::protobuf::Message& message) {
  tsl::protobuf::TextFormat::Printer printer;
  printer.SetSingleLineMode(true);
  std::string text;
  printer.PrintToString(message, &text);
  absl::StripTrailingAsciiWhitespace(&text);
  return text;
}

// What an executable launches: its kernels with their launch sizes, and the
// code object that holds them.
struct Launch {
  std::string description;
  std::vector<uint8_t> code_object;
};

Launch DescribeLaunch(const Executable& executable) {
  Launch launch;
  const auto* gpu_executable = dynamic_cast<const GpuExecutable*>(&executable);
  if (gpu_executable == nullptr) {
    launch.description = "not a GpuExecutable";
    return launch;
  }
  launch.code_object = gpu_executable->binary();
  std::vector<std::string> thunks;
  for (const std::unique_ptr<Thunk>& thunk :
       gpu_executable->thunk_executor().thunks()) {
    if (const auto* kernel = dynamic_cast<const KernelThunk*>(thunk.get())) {
      thunks.push_back(absl::StrCat("kernel:", kernel->kernel_name(), " ",
                                    kernel->launch_dimensions().ToString(),
                                    " shmem=", kernel->shmem_bytes()));
    } else if (const auto* custom =
                   dynamic_cast<const CustomKernelThunk*>(thunk.get())) {
      thunks.push_back(
          absl::StrCat("custom_kernel:", custom->custom_kernel_name(), " ",
                       custom->launch_dimensions().ToString(),
                       " shmem=", custom->shmem_bytes()));
      if (std::optional<se::CudaCubinInMemory> binary =
              custom->custom_kernel().kernel_spec().cuda_cubin_in_memory()) {
        launch.code_object.assign(binary->cubin_bytes.begin(),
                                  binary->cubin_bytes.end());
      }
    } else {
      thunks.push_back(std::string(Thunk::KindToString(thunk->kind())));
    }
  }
  launch.description = absl::StrJoin(thunks, " + ");
  return launch;
}

class GemmTimingTest : public HloHardwareIndependentTestBase {
 protected:
  GemmTimingTest()
      : debug_options_(
            HloHardwareIndependentTestBase::GetDebugOptionsForTest()),
        platform_(GetDefaultPlatform()),
        stream_executor_(GetStreamExecutor(platform_)),
        target_config_(stream_executor_),
        compiler_(GetCompilerForPlatform(platform_)),
        allocator_(stream_executor_),
        alias_info_(stream_executor_->GetDeviceDescription()) {
    RegisterSymbolicExprStorage(&mlir_context_);
  }

  // Every backend that the platform registers, or the ones named in
  // GEMM_TIMING_BACKENDS.
  absl::StatusOr<std::vector<std::unique_ptr<CodegenBackend>>> GetBackends() {
    std::vector<autotuner::Backend> allowlist;
    for (absl::string_view name : absl::StrSplit(
             GetEnv("GEMM_TIMING_BACKENDS", ""), ',', absl::SkipEmpty())) {
      autotuner::Backend backend;
      if (!autotuner::Backend_Parse(absl::AsciiStrToUpper(name), &backend)) {
        return absl::InvalidArgumentError(
            absl::StrCat("Unknown backend: ", name));
      }
      allowlist.push_back(backend);
    }
    auto& registry =
        stream_executor::PlatformObjectRegistry::GetGlobalRegistry();
    ABSL_ASSIGN_OR_RETURN(
        const GetCodegenBackends::Type& get_codegen_backends,
        registry.FindObject<GetCodegenBackends>(platform_->id()));
    return get_codegen_backends(
        stream_executor_, &allocator_, &debug_options_, compiler_.get(),
        &target_config_, &alias_info_, &mlir_context_,
        /*shape_size_fn=*/[](const Shape&) { return 0; }, allowlist,
        /*thread_pool=*/nullptr, &mlir_context_pool_);
  }

  DebugOptions debug_options_;
  se::Platform* platform_;
  se::StreamExecutor* stream_executor_;
  Compiler::GpuTargetConfig target_config_;
  std::unique_ptr<Compiler> compiler_;
  stream_executor::StreamExecutorAddressAllocator allocator_;
  GpuAliasInfo alias_info_;
  mlir::MLIRContext mlir_context_;
  MlirContextPool mlir_context_pool_{CreateMlirContext};
};

TEST_F(GemmTimingTest, TimesEveryConfigOfEveryBackend) {
  const int num_timed_runs = GetEnvInt("GEMM_TIMING_RUNS", 10);
  const int num_repeats = GetEnvInt("GEMM_TIMING_REPEATS", 3);
  const bool flush = GetEnvInt("GEMM_TIMING_FLUSH", 1) != 0;
  const std::string dump_dir = GetEnv("GEMM_TIMING_DUMP_DIR", "");
  const std::vector<std::string> only_configs =
      absl::StrSplit(GetEnv("GEMM_TIMING_CONFIGS", ""), ',', absl::SkipEmpty());

  ProfileOptions profile_options;
  profile_options.should_init_buffers = true;
  profile_options.num_timed_runs = num_timed_runs;
  // Every config gets all of its runs, however slow it is.
  profile_options.adaptive_early_stopping = false;
  profile_options.flush_caches = flush;

  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<CodegenBackend>> backends,
                       GetBackends());

  for (absl::string_view shape :
       absl::StrSplit(GetEnv("GEMM_TIMING_SHAPES", "1024x1024x1024"), ';',
                      absl::SkipEmpty())) {
    SCOPED_TRACE(shape);
    const std::vector<std::string> parts = absl::StrSplit(shape, ':');
    ASSERT_LE(parts.size(), 2) << "A shape is MxKxN or MxKxN:layout";
    const std::vector<std::string> sizes = absl::StrSplit(parts[0], 'x');
    ASSERT_EQ(sizes.size(), 3) << "A shape is MxKxN";
    int64_t m = 0;
    int64_t k = 0;
    int64_t n = 0;
    ASSERT_TRUE(absl::SimpleAtoi(sizes[0], &m) &&
                absl::SimpleAtoi(sizes[1], &k) &&
                absl::SimpleAtoi(sizes[2], &n));
    const std::string layout = parts.size() == 2 ? parts[1] : "mk_kn";
    ASSERT_TRUE(layout == "mk_kn" || layout == "km_kn" || layout == "mk_nk" ||
                layout == "km_nk")
        << "A layout is mk_kn, km_kn, mk_nk or km_nk";
    for (absl::string_view expression_name :
         absl::StrSplit(GetEnv("GEMM_TIMING_EXPRESSIONS", "plain"), ';',
                        absl::SkipEmpty())) {
      SCOPED_TRACE(expression_name);
      const std::optional<Expression> expression =
          GetExpression(expression_name);
      ASSERT_TRUE(expression.has_value()) << "Unknown expression";
      ASSERT_OK_AND_ASSIGN(
          std::unique_ptr<HloModule> module,
          ParseAndReturnVerifiedModule(GemmFusion(
              m, k, n, /*lhs_k_first=*/layout == "km_kn" || layout == "km_nk",
              /*rhs_n_first=*/layout == "mk_nk" || layout == "km_nk",
              *expression)));
      const HloInstruction& fusion =
          *module->entry_computation()->root_instruction();

      std::unique_ptr<GpuProfiler> profiler =
          GpuProfiler::Create(stream_executor_, profile_options, &allocator_);
      ASSERT_NE(profiler, nullptr);
      // One set of inputs for all the configs of a product, as in the
      // autotuner.
      std::unique_ptr<InputBuffers> buffers;

      // What the first config of the reference backend computes for those
      // inputs. Every other config has to compute the same, within `rtol`.
      const std::string reference_name =
          GetEnv("GEMM_TIMING_REFERENCE", "HIPBLASLT_FISSION");
      float rtol = 1e-3f;
      ASSERT_TRUE(absl::SimpleAtof(GetEnv("GEMM_TIMING_RTOL", "1e-3"), &rtol));
      std::optional<ScopedShapedBuffer> reference;
      for (const std::unique_ptr<CodegenBackend>& backend : backends) {
        if (backend->name() != reference_name) {
          continue;
        }
        ASSERT_OK_AND_ASSIGN(
            std::vector<std::unique_ptr<BackendConfig>> configs,
            backend->GetSupportedConfigs(fusion));
        ASSERT_FALSE(configs.empty()) << reference_name << " has no config";
        ASSERT_OK_AND_ASSIGN(std::unique_ptr<Executable> executable,
                             backend->Compile(fusion, *configs[0]));
        ASSERT_OK_AND_ASSIGN(
            buffers, profiler->CreateInputBuffers(executable.get(), &fusion));
        ASSERT_OK_AND_ASSIGN(ProfileResult result,
                             profiler->Profile(executable.get(), *buffers));
        ASSERT_TRUE(result.output_buffer.has_value());
        reference = std::move(result.output_buffer);
      }

      for (const std::unique_ptr<CodegenBackend>& backend : backends) {
        ASSERT_OK_AND_ASSIGN(
            std::vector<std::unique_ptr<BackendConfig>> configs,
            backend->GetSupportedConfigs(fusion));
        for (int i = 0; i < configs.size(); ++i) {
          const std::string id = absl::StrCat(
              "shape=", shape, " flush=", flush, " runs=", num_timed_runs,
              " expression=", expression_name, " backend=", backend->name(),
              " index=", i);
          if (!only_configs.empty() &&
              !absl::c_linear_search(only_configs,
                                     absl::StrCat(backend->name(), ":", i))) {
            continue;
          }
          const absl::Time compile_start = absl::Now();
          absl::StatusOr<std::unique_ptr<Executable>> executable =
              backend->Compile(fusion, *configs[i]);
          const absl::Duration compile_time = absl::Now() - compile_start;
          if (!executable.ok()) {
            LOG(INFO) << "GEMM_TIMING " << id << " status=COMPILE_FAILED"
                      << " config={" << OneLine(*configs[i]) << "} message="
                      << executable.status().message().substr(0, 120);
            continue;
          }
          const Launch launch = DescribeLaunch(**executable);
          if (!dump_dir.empty() && !launch.code_object.empty()) {
            const std::string path =
                absl::StrCat(dump_dir, "/", shape, ".", expression_name, ".",
                             backend->name(), ".", i, ".hsaco");
            std::ofstream file(path, std::ios::binary);
            file.write(reinterpret_cast<const char*>(launch.code_object.data()),
                       launch.code_object.size());
            ASSERT_TRUE(file.good()) << path;
          }
          if (buffers == nullptr) {
            ASSERT_OK_AND_ASSIGN(buffers, profiler->CreateInputBuffers(
                                              executable->get(), &fusion));
          }

          std::vector<std::string> times_us;
          absl::Status status;
          // Whether the config computed what the reference did: OK, WRONG, or
          // NONE if there is nothing to compare with.
          std::string check = "NONE";
          for (int repeat = 0; repeat < num_repeats; ++repeat) {
            absl::StatusOr<ProfileResult> result =
                profiler->Profile(executable->get(), *buffers);
            if (!result.ok()) {
              status = result.status();
              break;
            }
            times_us.push_back(
                absl::StrCat(absl::ToDoubleMicroseconds(result->duration)));
            if (repeat == 0 && reference.has_value() &&
                result->output_buffer.has_value()) {
              const absl::Status same = profiler->CheckOutputBuffer(
                  *result->output_buffer, *reference, rtol);
              check = same.ok() ? "OK" : "WRONG";
              if (!same.ok()) {
                LOG(INFO) << "GEMM_CHECK " << id << " "
                          << same.message().substr(0, 300);
              }
            }
          }
          if (!status.ok()) {
            LOG(INFO) << "GEMM_TIMING " << id << " status=RUN_FAILED"
                      << " config={" << OneLine(*configs[i])
                      << "} message=" << status.message().substr(0, 120);
            continue;
          }
          LOG(INFO) << "GEMM_TIMING " << id << " status=OK check=" << check
                    << " times_us=" << absl::StrJoin(times_us, "/")
                    << " compile_ms="
                    << absl::ToDoubleMilliseconds(compile_time) << " launch={"
                    << launch.description << "} config={"
                    << OneLine(*configs[i]) << "}";
        }
      }
    }
  }
}

}  // namespace
}  // namespace gpu
}  // namespace xla
