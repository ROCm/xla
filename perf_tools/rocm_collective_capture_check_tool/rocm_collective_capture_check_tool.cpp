// ROCm Collective Capture Check Tool: checks what capturing RCCL collectives into HIP graphs
// costs in HIP stream creation.
//
// XLA records collectives into command buffers (HIP graphs) by stream capture, one thread or
// process per GPU, and re-captures them whenever their buffers move. RCCL releases whose
// ncclStreamAdvanceToEvent creates and destroys a temporary HIP stream for every captured
// launch make each re-capture pay a hipStreamCreate + hipStreamDestroy, which is expensive on
// ROCm. This tool captures each collective the way XLA does, counts the HIP streams created
// while capturing, replays the graph, and checks the result.
//
// Checks per collective (all must hold for PASS):
//   1. no HIP stream is created during the measured captures,
//   2. every replay produces the expected values.
// Timings and graph shapes are reported, never gated on.
#include <dlfcn.h>
#include <hip/hip_runtime.h>
#include <pthread.h>
#include <rccl/rccl.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <functional>
#include <map>
#include <string>
#include <thread>
#include <vector>

#define HIPCHECK(rank, x)                                                                \
  do {                                                                                   \
    hipError_t e_ = (x);                                                                 \
    if (e_ != hipSuccess) {                                                              \
      fprintf(stderr, "rank %d: %s:%d %s -> %s\n", (rank), __FILE__, __LINE__, #x,        \
              hipGetErrorString(e_));                                                    \
      abort();                                                                           \
    }                                                                                    \
  } while (0)
#define NCCLCHECK(rank, x)                                                               \
  do {                                                                                   \
    ncclResult_t r_ = (x);                                                               \
    if (r_ != ncclSuccess) {                                                             \
      fprintf(stderr, "rank %d: %s:%d %s -> %s\n", (rank), __FILE__, __LINE__, #x,        \
              ncclGetErrorString(r_));                                                   \
      abort();                                                                           \
    }                                                                                    \
  } while (0)

// ---------------------------------------------------------------------------------------------
// HIP stream create/destroy counters.
//
// The executable defines the HIP stream entry points and is linked with -rdynamic, so librccl's
// calls bind here before libamdhip64 (the same lookup an LD_PRELOAD shim relies on). Each call
// is counted, then forwarded to the next definition. CheckInterposer() verifies the binding.
// ---------------------------------------------------------------------------------------------
namespace {

std::atomic<uint64_t> g_creates{0};
std::atomic<uint64_t> g_destroys{0};
std::atomic<uint64_t> g_rccl_creates{0};
thread_local int t_depth = 0;
thread_local bool t_in_capture = false;
thread_local uint64_t t_capture_creates = 0;

struct DepthGuard {
  DepthGuard() { ++t_depth; }
  ~DepthGuard() { --t_depth; }
};

template <typename Fn>
Fn NextSymbol(const char* name) {
  void* p = dlsym(RTLD_NEXT, name);
  if (p == nullptr) {
    fprintf(stderr, "cannot resolve %s in the HIP runtime: %s\n", name, dlerror());
    abort();
  }
  return reinterpret_cast<Fn>(p);
}

bool CalledFromRccl(void* return_address) {
  Dl_info info;
  return dladdr(return_address, &info) != 0 && info.dli_fname != nullptr &&
         strstr(info.dli_fname, "librccl") != nullptr;
}

// Only the outermost call counts: the runtime may route one entry point through another.
void CountCreate(void* return_address) {
  if (t_depth > 1) return;
  g_creates++;
  if (CalledFromRccl(return_address)) g_rccl_creates++;
  if (t_in_capture) t_capture_creates++;
}

}  // namespace

extern "C" hipError_t hipStreamCreate(hipStream_t* stream) {
  static auto next = NextSymbol<hipError_t (*)(hipStream_t*)>("hipStreamCreate");
  DepthGuard guard;
  CountCreate(__builtin_return_address(0));
  return next(stream);
}

extern "C" hipError_t hipStreamCreateWithFlags(hipStream_t* stream, unsigned int flags) {
  static auto next =
      NextSymbol<hipError_t (*)(hipStream_t*, unsigned int)>("hipStreamCreateWithFlags");
  DepthGuard guard;
  CountCreate(__builtin_return_address(0));
  return next(stream, flags);
}

extern "C" hipError_t hipStreamCreateWithPriority(hipStream_t* stream, unsigned int flags,
                                                  int priority) {
  static auto next = NextSymbol<hipError_t (*)(hipStream_t*, unsigned int, int)>(
      "hipStreamCreateWithPriority");
  DepthGuard guard;
  CountCreate(__builtin_return_address(0));
  return next(stream, flags, priority);
}

extern "C" hipError_t hipStreamDestroy(hipStream_t stream) {
  static auto next = NextSymbol<hipError_t (*)(hipStream_t)>("hipStreamDestroy");
  DepthGuard guard;
  if (t_depth == 1) g_destroys++;
  return next(stream);
}

namespace {

// True when a global lookup of the HIP stream entry points finds this executable's definitions,
// which is how librccl's calls are resolved.
bool CheckInterposer() {
  return dlsym(RTLD_DEFAULT, "hipStreamCreateWithFlags") ==
             reinterpret_cast<void*>(&hipStreamCreateWithFlags) &&
         dlsym(RTLD_DEFAULT, "hipStreamDestroy") == reinterpret_cast<void*>(&hipStreamDestroy);
}

// ---------------------------------------------------------------------------------------------
// Collectives.
// ---------------------------------------------------------------------------------------------
enum class Coll { kAllReduce, kAllGather, kReduceScatter, kAllToAll, kBroadcast, kSendRecv };

constexpr Coll kAllColls[] = {Coll::kAllReduce, Coll::kAllGather, Coll::kReduceScatter,
                              Coll::kAllToAll,  Coll::kBroadcast, Coll::kSendRecv};

const char* CollName(Coll c) {
  switch (c) {
    case Coll::kAllReduce: return "allreduce";
    case Coll::kAllGather: return "allgather";
    case Coll::kReduceScatter: return "reducescatter";
    case Coll::kAllToAll: return "alltoall";
    case Coll::kBroadcast: return "broadcast";
    case Coll::kSendRecv: return "sendrecv";
  }
  abort();
}

// `count` is the per-rank (per-peer for alltoall) element count.
size_t SendElems(Coll c, int n, size_t count) {
  switch (c) {
    case Coll::kAllReduce:
    case Coll::kAllGather:
    case Coll::kBroadcast:
    case Coll::kSendRecv: return count;
    case Coll::kReduceScatter:
    case Coll::kAllToAll: return n * count;
  }
  abort();
}

size_t RecvElems(Coll c, int n, size_t count) {
  switch (c) {
    case Coll::kAllReduce:
    case Coll::kReduceScatter:
    case Coll::kBroadcast:
    case Coll::kSendRecv: return count;
    case Coll::kAllGather:
    case Coll::kAllToAll: return n * count;
  }
  abort();
}

// Inputs are small integers, so every expected value is exact in float.
void FillSend(Coll c, int rank, int n, size_t count, std::vector<float>& v) {
  v.assign(SendElems(c, n, count), float(rank + 1));
  if (c == Coll::kAllToAll) {
    for (int peer = 0; peer < n; peer++)
      std::fill_n(v.begin() + peer * count, count, float(rank * n + peer));
  }
}

void FillExpected(Coll c, int rank, int n, size_t count, std::vector<float>& v) {
  v.assign(RecvElems(c, n, count), 0.0f);
  switch (c) {
    case Coll::kAllReduce:
    case Coll::kReduceScatter:
      std::fill(v.begin(), v.end(), float(n * (n + 1) / 2));
      return;
    case Coll::kAllGather:
      for (int peer = 0; peer < n; peer++)
        std::fill_n(v.begin() + peer * count, count, float(peer + 1));
      return;
    case Coll::kAllToAll:
      for (int peer = 0; peer < n; peer++)
        std::fill_n(v.begin() + peer * count, count, float(peer * n + rank));
      return;
    case Coll::kBroadcast:
      std::fill(v.begin(), v.end(), 1.0f);  // root 0 sends rank + 1
      return;
    case Coll::kSendRecv:
      std::fill(v.begin(), v.end(), float((rank - 1 + n) % n + 1));
      return;
  }
}

void Enqueue(Coll c, const float* send, float* recv, size_t count, int rank, int n,
             ncclComm_t comm, hipStream_t s) {
  switch (c) {
    case Coll::kAllReduce:
      NCCLCHECK(rank, ncclAllReduce(send, recv, count, ncclFloat, ncclSum, comm, s));
      return;
    case Coll::kAllGather:
      NCCLCHECK(rank, ncclAllGather(send, recv, count, ncclFloat, comm, s));
      return;
    case Coll::kReduceScatter:
      NCCLCHECK(rank, ncclReduceScatter(send, recv, count, ncclFloat, ncclSum, comm, s));
      return;
    case Coll::kAllToAll:
      NCCLCHECK(rank, ncclAllToAll(send, recv, count, ncclFloat, comm, s));
      return;
    case Coll::kBroadcast:
      NCCLCHECK(rank, ncclBroadcast(send, recv, count, ncclFloat, 0, comm, s));
      return;
    case Coll::kSendRecv:
      NCCLCHECK(rank, ncclGroupStart());
      NCCLCHECK(rank, ncclSend(send, count, ncclFloat, (rank + 1) % n, comm, s));
      NCCLCHECK(rank, ncclRecv(recv, count, ncclFloat, (rank - 1 + n) % n, comm, s));
      NCCLCHECK(rank, ncclGroupEnd());
      return;
  }
}

// Node count, edge count and a hash of node types + edge list in insertion order.
struct GraphShape {
  uint32_t nodes = 0;
  uint32_t edges = 0;
  uint64_t hash = 0;
};

GraphShape Shape(int rank, hipGraph_t g) {
  size_t n = 0, ne = 0;
  HIPCHECK(rank, hipGraphGetNodes(g, nullptr, &n));
  std::vector<hipGraphNode_t> nodes(n);
  if (n) HIPCHECK(rank, hipGraphGetNodes(g, nodes.data(), &n));
  HIPCHECK(rank, hipGraphGetEdges(g, nullptr, nullptr, &ne));
  std::vector<hipGraphNode_t> from(ne), to(ne);
  if (ne) HIPCHECK(rank, hipGraphGetEdges(g, from.data(), to.data(), &ne));
  std::map<hipGraphNode_t, int> idx;
  std::string sig;
  for (size_t i = 0; i < n; i++) {
    idx[nodes[i]] = int(i);
    hipGraphNodeType t;
    HIPCHECK(rank, hipGraphNodeGetType(nodes[i], &t));
    sig += std::to_string(int(t)) + ",";
  }
  std::vector<std::pair<int, int>> el;
  for (size_t i = 0; i < ne; i++) el.push_back({idx[from[i]], idx[to[i]]});
  std::sort(el.begin(), el.end());
  sig += "|";
  for (auto& [a, b] : el) sig += std::to_string(a) + ">" + std::to_string(b) + " ";
  return {uint32_t(n), uint32_t(ne), uint64_t(std::hash<std::string>{}(sig))};
}

// ---------------------------------------------------------------------------------------------
// Configuration.
// ---------------------------------------------------------------------------------------------
struct Config {
  int num_gpus = 0;                  // --num-gpus (0 = all visible)
  bool fork_procs = false;           // --procs threads|fork
  std::vector<Coll> colls{std::begin(kAllColls), std::end(kAllColls)};  // --collectives
  int iters = 50;                    // --iters
  int ops_per_capture = 1;           // --ops-per-capture
  size_t count = size_t(1) << 20;    // --count (floats per rank / per peer)
  int warmup_captures = 3;           // --warmup-captures
  hipStreamCaptureMode capture_mode = hipStreamCaptureModeThreadLocal;  // --capture-mode
  int timeout_sec = 600;             // --timeout-sec
  std::string csv_path;              // --csv
  std::string label;                 // --label
};

const char* CaptureModeName(hipStreamCaptureMode m) {
  switch (m) {
    case hipStreamCaptureModeGlobal: return "global";
    case hipStreamCaptureModeThreadLocal: return "thread_local";
    case hipStreamCaptureModeRelaxed: return "relaxed";
  }
  abort();
}

void PrintHelp(const char* argv0) {
  printf(
      "Usage: %s [flags]   (flags accept --flag value and --flag=value)\n"
      "  --num-gpus N          GPUs / ranks, >= 2 (default: all visible)\n"
      "  --procs MODE          threads = one process, one thread per GPU (default)\n"
      "                        fork    = one process per GPU\n"
      "  --collectives LIST    comma list of allreduce,allgather,reducescatter,alltoall,\n"
      "                        broadcast,sendrecv (default: all)\n"
      "  --iters N             measured captures per collective (default 50)\n"
      "  --ops-per-capture N   collectives captured back to back into one graph (default 1)\n"
      "  --count N             floats per rank, per peer for alltoall (default 1048576)\n"
      "  --warmup-captures N   unmeasured captures before the measured ones (default 3)\n"
      "  --capture-mode MODE   thread_local (default, as XLA) | global | relaxed\n"
      "  --timeout-sec N       kill the run and report HANG after N seconds (default 600)\n"
      "  --csv PATH            append one row per collective\n"
      "  --label STR           ROCm release tag stamped into the CSV rocm_version column\n"
      "  -h, --help\n"
      "Exit code: 0 all PASS, 1 a check failed, 2 stream counting not engaged, 3 crash or hang.\n",
      argv0);
}

[[noreturn]] void UsageError(const std::string& msg) {
  fprintf(stderr, "error: %s (see --help)\n", msg.c_str());
  exit(64);
}

long ParseInt(const std::string& flag, const std::string& v, long min) {
  char* end = nullptr;
  long x = strtol(v.c_str(), &end, 10);
  if (v.empty() || *end != '\0' || x < min)
    UsageError(flag + " needs an integer >= " + std::to_string(min) + ", got '" + v + "'");
  return x;
}

Config ParseArgs(int argc, char** argv) {
  Config c;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i], v;
    if (a == "-h" || a == "--help") {
      PrintHelp(argv[0]);
      exit(0);
    }
    size_t eq = a.find('=');
    if (eq != std::string::npos) {
      v = a.substr(eq + 1);
      a = a.substr(0, eq);
    } else if (i + 1 < argc) {
      v = argv[++i];
    } else {
      UsageError(a + " needs a value");
    }
    if (a == "--num-gpus") {
      c.num_gpus = int(ParseInt(a, v, 2));
    } else if (a == "--procs") {
      if (v != "threads" && v != "fork") UsageError("--procs is threads or fork");
      c.fork_procs = v == "fork";
    } else if (a == "--collectives") {
      c.colls.clear();
      size_t p = 0;
      while (p <= v.size()) {
        size_t q = v.find(',', p);
        std::string name = v.substr(p, q == std::string::npos ? std::string::npos : q - p);
        auto it = std::find_if(std::begin(kAllColls), std::end(kAllColls),
                               [&](Coll x) { return name == CollName(x); });
        if (it == std::end(kAllColls)) UsageError("unknown collective '" + name + "'");
        c.colls.push_back(*it);
        if (q == std::string::npos) break;
        p = q + 1;
      }
    } else if (a == "--iters") {
      c.iters = int(ParseInt(a, v, 1));
    } else if (a == "--ops-per-capture") {
      c.ops_per_capture = int(ParseInt(a, v, 1));
    } else if (a == "--count") {
      c.count = size_t(ParseInt(a, v, 1));
    } else if (a == "--warmup-captures") {
      c.warmup_captures = int(ParseInt(a, v, 0));
    } else if (a == "--capture-mode") {
      if (v == "thread_local") c.capture_mode = hipStreamCaptureModeThreadLocal;
      else if (v == "global") c.capture_mode = hipStreamCaptureModeGlobal;
      else if (v == "relaxed") c.capture_mode = hipStreamCaptureModeRelaxed;
      else UsageError("--capture-mode is thread_local, global or relaxed");
    } else if (a == "--timeout-sec") {
      c.timeout_sec = int(ParseInt(a, v, 1));
    } else if (a == "--csv") {
      c.csv_path = v;
    } else if (a == "--label") {
      c.label = v;
    } else {
      UsageError("unknown flag " + a);
    }
  }
  return c;
}

// ---------------------------------------------------------------------------------------------
// Memory shared between the supervisor and the worker process(es).
//
// The supervisor never initialises HIP, so forking workers is safe in both modes: one worker
// process with a thread per GPU, or one worker process per GPU.
// ---------------------------------------------------------------------------------------------
constexpr int kMaxRanks = 64;

struct Platform {  // filled by a short-lived probe process
  int device_count = 0;
  int hip_runtime_version = 0;
  int hip_driver_version = 0;
  int rccl_version = 0;
  char arch[64] = {};
  char device_name[128] = {};
};

struct RankResult {
  uint64_t creates_in_capture;
  uint64_t replays;
  uint64_t bad_replays;
  uint32_t graph_nodes;
  uint32_t graph_edges;
  uint64_t graph_hash;
  uint32_t graph_stable;  // first and last measured capture have the same shape
};

struct ProcCounters {  // per worker process, stored at the index of its first rank
  uint64_t creates;
  uint64_t destroys;
  uint64_t rccl_creates;
};

struct Header {
  pthread_barrier_t barrier;
  ncclUniqueId id;
  int interposer_broken;
  int progress_coll[kMaxRanks];
  int progress_iter[kMaxRanks];
  ProcCounters init[kMaxRanks];
};

enum Sample { kCapture = 0, kInstantiate = 1, kReplay = 2, kNumSamples = 3 };

struct Shared {
  Header* hdr;
  RankResult* results;     // [coll][rank]
  ProcCounters* measured;  // [coll][rank]
  double* samples;         // [sample][coll][rank][iter], microseconds
  int ncoll, nranks, iters;

  RankResult& Result(int c, int r) { return results[c * nranks + r]; }
  ProcCounters& Measured(int c, int r) { return measured[c * nranks + r]; }
  double& At(int s, int c, int r, int it) {
    return samples[((size_t(s) * ncoll + c) * nranks + r) * iters + it];
  }
};

void* MapShared(size_t bytes) {
  void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) {
    perror("mmap");
    exit(1);
  }
  return p;  // zero-filled
}

Shared MakeShared(int ncoll, int nranks, int iters) {
  size_t off_results = (sizeof(Header) + 63) & ~size_t(63);
  size_t off_measured = off_results + sizeof(RankResult) * ncoll * nranks;
  size_t off_samples = (off_measured + sizeof(ProcCounters) * ncoll * nranks + 7) & ~size_t(7);
  size_t bytes = off_samples + sizeof(double) * kNumSamples * ncoll * nranks * iters;
  char* base = static_cast<char*>(MapShared(bytes));
  Shared s{reinterpret_cast<Header*>(base), reinterpret_cast<RankResult*>(base + off_results),
           reinterpret_cast<ProcCounters*>(base + off_measured),
           reinterpret_cast<double*>(base + off_samples), ncoll, nranks, iters};
  pthread_barrierattr_t attr;
  pthread_barrierattr_init(&attr);
  pthread_barrierattr_setpshared(&attr, PTHREAD_PROCESS_SHARED);
  pthread_barrier_init(&s.hdr->barrier, &attr, nranks);
  pthread_barrierattr_destroy(&attr);
  return s;
}

void Barrier(Shared& sh) { pthread_barrier_wait(&sh.hdr->barrier); }

ProcCounters Snapshot() {
  return {g_creates.load(), g_destroys.load(), g_rccl_creates.load()};
}

ProcCounters Minus(const ProcCounters& a, const ProcCounters& b) {
  return {a.creates - b.creates, a.destroys - b.destroys, a.rccl_creates - b.rccl_creates};
}

// ---------------------------------------------------------------------------------------------
// Worker: one rank. `leader` is the first rank of its process and owns the process counters.
// ---------------------------------------------------------------------------------------------
void RunRank(const Config& cfg, Shared& sh, int rank, bool leader) {
  const int n = sh.nranks;
  if (!CheckInterposer()) __atomic_store_n(&sh.hdr->interposer_broken, 1, __ATOMIC_RELAXED);
  HIPCHECK(rank, hipSetDevice(rank));
  if (rank == 0) NCCLCHECK(rank, ncclGetUniqueId(&sh.hdr->id));
  Barrier(sh);
  ncclComm_t comm;
  NCCLCHECK(rank, ncclCommInitRank(&comm, n, sh.hdr->id, rank));
  hipStream_t s;
  HIPCHECK(rank, hipStreamCreateWithFlags(&s, hipStreamNonBlocking));

  size_t max_send = 0, max_recv = 0;
  for (Coll c : cfg.colls) {
    max_send = std::max(max_send, SendElems(c, n, cfg.count));
    max_recv = std::max(max_recv, RecvElems(c, n, cfg.count));
  }
  float *send = nullptr, *recv = nullptr;
  HIPCHECK(rank, hipMalloc(&send, max_send * sizeof(float)));
  HIPCHECK(rank, hipMalloc(&recv, max_recv * sizeof(float)));
  std::vector<float> host_send, expected, got(max_recv);

  Barrier(sh);
  if (leader) sh.hdr->init[rank] = Snapshot();

  for (int ci = 0; ci < sh.ncoll; ci++) {
    const Coll c = cfg.colls[ci];
    FillSend(c, rank, n, cfg.count, host_send);
    FillExpected(c, rank, n, cfg.count, expected);
    const size_t recv_bytes = expected.size() * sizeof(float);
    // Never the legacy stream: HIP rejects it while another rank's stream is capturing.
    HIPCHECK(rank, hipMemcpyAsync(send, host_send.data(), host_send.size() * sizeof(float),
                                  hipMemcpyHostToDevice, s));
    HIPCHECK(rank, hipStreamSynchronize(s));
    __atomic_store_n(&sh.hdr->progress_coll[rank], ci, __ATOMIC_RELAXED);

    // One capture + instantiate + replay; returns false if the replay result is wrong.
    auto capture_and_replay = [&](int it, bool measured) {
      HIPCHECK(rank, hipMemsetAsync(recv, 0, recv_bytes, s));
      HIPCHECK(rank, hipStreamSynchronize(s));
      Barrier(sh);  // ranks capture concurrently, as XLA's per-device threads do
      auto t0 = std::chrono::steady_clock::now();
      t_in_capture = true;
      HIPCHECK(rank, hipStreamBeginCapture(s, cfg.capture_mode));
      for (int k = 0; k < cfg.ops_per_capture; k++)
        Enqueue(c, send, recv, cfg.count, rank, n, comm, s);
      hipGraph_t g;
      HIPCHECK(rank, hipStreamEndCapture(s, &g));
      t_in_capture = false;
      auto t1 = std::chrono::steady_clock::now();
      hipGraphExec_t ge;
      HIPCHECK(rank, hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
      auto t2 = std::chrono::steady_clock::now();
      HIPCHECK(rank, hipGraphLaunch(ge, s));
      HIPCHECK(rank, hipStreamSynchronize(s));
      auto t3 = std::chrono::steady_clock::now();
      HIPCHECK(rank, hipMemcpyAsync(got.data(), recv, recv_bytes, hipMemcpyDeviceToHost, s));
      HIPCHECK(rank, hipStreamSynchronize(s));
      bool ok = memcmp(got.data(), expected.data(), recv_bytes) == 0;
      if (measured) {
        using us = std::chrono::duration<double, std::micro>;
        sh.At(kCapture, ci, rank, it) = us(t1 - t0).count();
        sh.At(kInstantiate, ci, rank, it) = us(t2 - t1).count();
        sh.At(kReplay, ci, rank, it) = us(t3 - t2).count();
        RankResult& rr = sh.Result(ci, rank);
        if (it == 0 || it == cfg.iters - 1) {
          GraphShape shape = Shape(rank, g);
          if (it == 0) {
            rr.graph_nodes = shape.nodes;
            rr.graph_edges = shape.edges;
            rr.graph_hash = shape.hash;
          }
          if (it == cfg.iters - 1) rr.graph_stable = shape.hash == rr.graph_hash;
        }
      }
      HIPCHECK(rank, hipGraphExecDestroy(ge));
      HIPCHECK(rank, hipGraphDestroy(g));
      return ok;
    };

    // Eager first: RCCL connects peers lazily on the first collective, which creates streams.
    Enqueue(c, send, recv, cfg.count, rank, n, comm, s);
    HIPCHECK(rank, hipStreamSynchronize(s));
    for (int w = 0; w < cfg.warmup_captures; w++) capture_and_replay(w, false);

    Barrier(sh);
    ProcCounters before{};
    if (leader) before = Snapshot();
    const uint64_t tl_before = t_capture_creates;
    Barrier(sh);
    RankResult& rr = sh.Result(ci, rank);
    for (int it = 0; it < cfg.iters; it++) {
      __atomic_store_n(&sh.hdr->progress_iter[rank], it, __ATOMIC_RELAXED);
      rr.replays++;
      if (!capture_and_replay(it, true)) rr.bad_replays++;
    }
    rr.creates_in_capture = t_capture_creates - tl_before;
    Barrier(sh);
    if (leader) sh.Measured(ci, rank) = Minus(Snapshot(), before);
  }

  HIPCHECK(rank, hipFree(send));
  HIPCHECK(rank, hipFree(recv));
  HIPCHECK(rank, hipStreamDestroy(s));
  NCCLCHECK(rank, ncclCommDestroy(comm));
}

// ---------------------------------------------------------------------------------------------
// Supervisor.
// ---------------------------------------------------------------------------------------------
Platform ProbePlatform() {
  auto* p = static_cast<Platform*>(MapShared(sizeof(Platform)));
  fflush(stdout);
  pid_t pid = fork();
  if (pid == 0) {
    if (hipGetDeviceCount(&p->device_count) != hipSuccess) p->device_count = 0;
    if (hipRuntimeGetVersion(&p->hip_runtime_version) != hipSuccess) p->hip_runtime_version = 0;
    if (hipDriverGetVersion(&p->hip_driver_version) != hipSuccess) p->hip_driver_version = 0;
    ncclGetVersion(&p->rccl_version);
    hipDeviceProp_t prop;
    if (p->device_count > 0 && hipGetDeviceProperties(&prop, 0) == hipSuccess) {
      snprintf(p->arch, sizeof(p->arch), "%s", prop.gcnArchName);
      snprintf(p->device_name, sizeof(p->device_name), "%s", prop.name);
    }
    _exit(0);
  }
  int status = 0;
  waitpid(pid, &status, 0);
  Platform out = *p;
  munmap(p, sizeof(Platform));
  return out;
}

double Percentile(std::vector<double> v, double q) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[size_t(q * (v.size() - 1) + 0.5)];
}

std::string NowIso() {
  char buf[64];
  time_t t = time(nullptr);
  strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%S", localtime(&t));
  return buf;
}

std::string VersionString(int v) {  // HIP encodes major * 10000000 + minor * 100000 + patch
  return std::to_string(v / 10000000) + "." + std::to_string(v / 100000 % 100) + "." +
         std::to_string(v % 100000);
}

std::string RcclVersionString(int v) {  // NCCL_VERSION(X,Y,Z) = X * 10000 + Y * 100 + Z
  return std::to_string(v / 10000) + "." + std::to_string(v / 100 % 100) + "." +
         std::to_string(v % 100);
}

// Runs the workers; returns 0 when they all exit cleanly, 3 on a crash or timeout.
int Supervise(const Config& cfg, Shared& sh) {
  std::vector<pid_t> pids;
  std::map<pid_t, std::string> who;
  fflush(stdout);
  fflush(stderr);
  if (cfg.fork_procs) {
    for (int r = 0; r < sh.nranks; r++) {
      pid_t pid = fork();
      if (pid == 0) {
        RunRank(cfg, sh, r, /*leader=*/true);
        _exit(0);
      }
      pids.push_back(pid);
      who[pid] = "rank " + std::to_string(r);
    }
  } else {
    pid_t pid = fork();
    if (pid == 0) {
      std::vector<std::thread> threads;
      for (int r = 0; r < sh.nranks; r++)
        threads.emplace_back([&, r] { RunRank(cfg, sh, r, /*leader=*/r == 0); });
      for (auto& t : threads) t.join();
      _exit(0);
    }
    pids.push_back(pid);
    who[pid] = "ranks 0-" + std::to_string(sh.nranks - 1);
  }

  auto kill_all = [&] {
    for (pid_t p : pids) kill(p, SIGKILL);
    for (pid_t p : pids) waitpid(p, nullptr, 0);
  };
  auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(cfg.timeout_sec);
  size_t live = pids.size();
  while (live > 0) {
    int status = 0;
    pid_t p = waitpid(-1, &status, WNOHANG);
    if (p > 0) {
      pids.erase(std::find(pids.begin(), pids.end(), p));
      live--;
      if (WIFEXITED(status) && WEXITSTATUS(status) == 0) continue;
      fprintf(stderr, "CRASH: worker (%s) %s %d\n", who[p].c_str(),
              WIFSIGNALED(status) ? "killed by signal" : "exited with",
              WIFSIGNALED(status) ? WTERMSIG(status) : WEXITSTATUS(status));
      kill_all();
      return 3;
    }
    if (std::chrono::steady_clock::now() > deadline) {
      fprintf(stderr, "HANG: no completion after %d s; last progress per rank:\n",
              cfg.timeout_sec);
      for (int r = 0; r < sh.nranks; r++)
        fprintf(stderr, "  rank %d: collective %s, iteration %d\n", r,
                CollName(cfg.colls[__atomic_load_n(&sh.hdr->progress_coll[r], __ATOMIC_RELAXED)]),
                __atomic_load_n(&sh.hdr->progress_iter[r], __ATOMIC_RELAXED));
      kill_all();
      return 3;
    }
    usleep(20000);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Config cfg = ParseArgs(argc, argv);
  Platform plat = ProbePlatform();
  if (plat.device_count < 2) {
    fprintf(stderr, "error: need at least 2 visible GPUs, found %d\n", plat.device_count);
    return 1;
  }
  if (cfg.num_gpus == 0) cfg.num_gpus = plat.device_count;
  if (cfg.num_gpus > plat.device_count || cfg.num_gpus > kMaxRanks)
    UsageError("--num-gpus " + std::to_string(cfg.num_gpus) + " exceeds the " +
               std::to_string(std::min(plat.device_count, kMaxRanks)) + " usable GPUs");

  const std::string hip_compiled = std::to_string(HIP_VERSION_MAJOR) + "." +
                                   std::to_string(HIP_VERSION_MINOR) + "." +
                                   std::to_string(HIP_VERSION_PATCH);
  const std::string rocm_version = cfg.label.empty() ? hip_compiled : cfg.label;
  std::string coll_list;
  for (Coll c : cfg.colls) coll_list += std::string(coll_list.empty() ? "" : ",") + CollName(c);

  printf("ROCm Collective Capture Check Tool\n");
  printf("  device        : %s (%s) x %d visible\n", plat.device_name, plat.arch,
         plat.device_count);
  printf("  HIP           : compiled %s, runtime %s, driver %s\n", hip_compiled.c_str(),
         VersionString(plat.hip_runtime_version).c_str(),
         VersionString(plat.hip_driver_version).c_str());
  printf("  RCCL          : %s\n", RcclVersionString(plat.rccl_version).c_str());
  printf("  topology      : %d ranks, %s\n", cfg.num_gpus,
         cfg.fork_procs ? "one process per GPU" : "one process, one thread per GPU");
  printf("  capture       : %s mode, %d op(s) per capture, %d warmup + %d measured captures\n",
         CaptureModeName(cfg.capture_mode), cfg.ops_per_capture, cfg.warmup_captures,
         cfg.iters);
  printf("  collectives   : %s, %zu floats per rank\n\n", coll_list.c_str(), cfg.count);

  Shared sh = MakeShared(int(cfg.colls.size()), cfg.num_gpus, cfg.iters);
  int rc = Supervise(cfg, sh);
  if (rc != 0) return rc;

  uint64_t init_rccl = 0, init_all = 0;
  for (int r = 0; r < sh.nranks; r++) {
    init_rccl += sh.hdr->init[r].rccl_creates;
    init_all += sh.hdr->init[r].creates;
  }
  // RCCL creates its own streams during communicator setup; seeing none means the counters
  // are not wired to librccl and a zero during capture would prove nothing.
  const bool counting_ok = !sh.hdr->interposer_broken && init_rccl > 0;
  printf("stream counting : %s (communicator setup created %lu streams, %lu from librccl)\n\n",
         counting_ok ? "engaged" : "NOT ENGAGED", (unsigned long)init_all,
         (unsigned long)init_rccl);

  std::ofstream csv;
  if (!cfg.csv_path.empty()) {
    std::ifstream probe(cfg.csv_path);
    bool has_header = probe.good() && probe.peek() != std::ifstream::traits_type::eof();
    csv.open(cfg.csv_path, std::ios::app);
    if (!has_header) {
      csv << "timestamp_iso,rocm_version,hip_version,hip_runtime_version,hip_driver_version,"
             "rccl_version,label,gpu_arch,procs,num_ranks,collective,ops_per_capture,count,"
             "iters,warmup_captures,capture_mode,streams_created_measured,"
             "streams_created_in_capture,streams_created_by_rccl_measured,"
             "streams_created_by_rccl_init,replays,bad_replays,graph_nodes,graph_edges,"
             "graph_same_all_ranks,graph_stable,capture_us_p50,capture_us_p90,capture_us_max,"
             "capture_us_per_op_p50,instantiate_us_p50,replay_us_p50,verdict\n";
    }
  }

  bool any_fail = false;
  std::vector<std::pair<std::string, std::string>> summary;
  for (int ci = 0; ci < sh.ncoll; ci++) {
    uint64_t in_capture = 0, replays = 0, bad = 0;
    ProcCounters m{};
    bool same_shape = true, stable = true;
    std::vector<double> cap, inst, rep;
    for (int r = 0; r < sh.nranks; r++) {
      const RankResult& rr = sh.Result(ci, r);
      in_capture += rr.creates_in_capture;
      replays += rr.replays;
      bad += rr.bad_replays;
      same_shape &= rr.graph_hash == sh.Result(ci, 0).graph_hash;
      stable &= rr.graph_stable != 0;
      const ProcCounters& pc = sh.Measured(ci, r);
      m.creates += pc.creates;
      m.destroys += pc.destroys;
      m.rccl_creates += pc.rccl_creates;
      for (int it = 0; it < sh.iters; it++) {
        cap.push_back(sh.At(kCapture, ci, r, it));
        inst.push_back(sh.At(kInstantiate, ci, r, it));
        rep.push_back(sh.At(kReplay, ci, r, it));
      }
    }
    const RankResult& r0 = sh.Result(ci, 0);
    const double cap50 = Percentile(cap, 0.5), cap90 = Percentile(cap, 0.9);
    const double capmax = *std::max_element(cap.begin(), cap.end());
    const double per_op = cap50 / cfg.ops_per_capture;
    std::string verdict = "PASS", why;
    if (m.creates != 0) {
      verdict = "FAIL";
      why = "HIP streams created while capturing";
    }
    if (bad != 0) {
      verdict = "FAIL";
      why += std::string(why.empty() ? "" : "; ") + "wrong replay results";
    }
    if (!counting_ok && verdict == "PASS") verdict = "UNVERIFIED";
    any_fail |= verdict == "FAIL";

    printf("== %s\n", CollName(cfg.colls[ci]));
    printf("  streams created during captures : %lu (in capture calls %lu, by librccl %lu; "
           "destroyed %lu)   expect 0\n",
           (unsigned long)m.creates, (unsigned long)in_capture, (unsigned long)m.rccl_creates,
           (unsigned long)m.destroys);
    printf("  replay results                  : %lu of %lu wrong\n", (unsigned long)bad,
           (unsigned long)replays);
    printf("  graph per capture               : %u nodes, %u edges; same on all ranks: %s; "
           "stable across captures: %s\n",
           r0.graph_nodes, r0.graph_edges, same_shape ? "yes" : "no", stable ? "yes" : "no");
    printf("  capture host time (us)          : p50 %.1f  p90 %.1f  max %.1f  (per op p50 %.1f)\n",
           cap50, cap90, capmax, per_op);
    printf("  instantiate / replay p50 (us)   : %.1f / %.1f\n", Percentile(inst, 0.5),
           Percentile(rep, 0.5));
    printf("  verdict                         : %s%s%s\n\n", verdict.c_str(),
           why.empty() ? "" : " - ", why.c_str());
    summary.push_back({CollName(cfg.colls[ci]), verdict});

    if (csv.is_open()) {
      char nums[512];
      snprintf(nums, sizeof(nums), "%.1f,%.1f,%.1f,%.1f,%.1f,%.1f", cap50, cap90, capmax, per_op,
               Percentile(inst, 0.5), Percentile(rep, 0.5));
      csv << NowIso() << "," << rocm_version << "," << hip_compiled << ","
          << VersionString(plat.hip_runtime_version) << ","
          << VersionString(plat.hip_driver_version) << ","
          << RcclVersionString(plat.rccl_version) << "," << cfg.label << "," << plat.arch << ","
          << (cfg.fork_procs ? "fork" : "threads") << "," << sh.nranks << ","
          << CollName(cfg.colls[ci]) << "," << cfg.ops_per_capture << "," << cfg.count << ","
          << cfg.iters << "," << cfg.warmup_captures << "," << CaptureModeName(cfg.capture_mode)
          << "," << m.creates << "," << in_capture << "," << m.rccl_creates << "," << init_rccl
          << "," << replays << "," << bad << "," << r0.graph_nodes << "," << r0.graph_edges
          << "," << int(same_shape) << "," << int(stable) << "," << nums << "," << verdict
          << "\n";
    }
  }

  printf("Summary:");
  for (auto& [name, verdict] : summary) printf("  %s=%s", name.c_str(), verdict.c_str());
  printf("\n");
  if (!counting_ok) {
    fprintf(stderr,
            "stream counting is not engaged: build with -rdynamic (see README) and make sure "
            "librccl calls hipStreamCreateWithFlags through the dynamic linker.\n");
    return 2;
  }
  return any_fail ? 1 : 0;
}
