# XLA Toolbox: One Workflow for Developers and Agents
*ROCm XLA team, December 2026. Draft.*

## 1. Introduction

AI makes it possible for one developer to drive several changes at once: one
written by hand, others worked on by agents in parallel. Each of those changes
still needs its own build, GPU and test run. The infrastructure to serve them
already exists. What has to change is how we use it. With the right workflow,
a second, third or fourth task is as cheap to start as the first: ready in
seconds, answered in minutes, with more work done on the same hardware.

Used without that workflow, the same infrastructure is slow. Building XLA from
an empty cache takes hours, and a remote GPU machine runs the tests of one
change at a time on the few GPUs it has. Our goals, for developers and coding
agents alike:

- **Simplify the dev workflow.** One way to check out, build, test, measure
  and debug, the same for every developer and every agent, through a handful
  of scripts.
- **Give everyone more hardware.** Our Buildbarn (BB) remote execution
  cluster has far more CPU and MI350 workers than any single remote machine, so
  one build or test run can spread its actions over many of them at once.
- **Use the hardware we have better.** Today developers build on remote GPU
  machines, hopping on and off nodes as they become free. Each node keeps its
  own Bazel cache, so every move to another node means warming it up again,
  and a node is hard to share between several people. BB is a separate pool
  with one cache shared by every developer, agent and CI job, and a scheduler
  that hands each action to the next free worker. Work that anyone has already
  built is not built again, and a machine is not held by one person while it
  sits idle.
- **Start fast.** A new task should be ready to build in seconds and give its
  first test result within minutes, not hours.
- **Make turnaround minimal.** Iteration speed sets the pace of everything
  else. A one-minute edit-test loop means more experiments per day, quicker
  answers to "did this fix it?", and faster progress on performance work.

This post describes a workflow built on three points:

1. **The developer's machine is a thin client, and BB has the cache.** The
   machine a developer or a coding agent works on runs only the Bazel client.
   A CI job builds and tests the top of the tree (`main`) on BB every 6
   hours. Work starts from `main` at or near the commit that job last built and
   uses CI's cache keys, and BB does the compiling and the GPU testing.
2. **One git worktree per task.** A git worktree is an extra checkout that
   shares one clone's history. Worktrees are cheap and keep their warm state, so
   tasks, agents and A/B experiments run side by side without blocking each
   other.
3. **One workflow for developers and agents.** The same scripts run the same
   Bazel configs as CI, whether a person or Claude runs them. There is one way
   to build, test and measure, not one for people and another for agents, so
   every improvement to the workflow helps both.

Measured on BB:
- A new worktree is ready in **4-7 s**.
- Its first test run, including server start and analysis, takes **13-18 min**.
- After that, an edit-and-rerun cycle takes **36-98 s**.
- The 430-test single-GPU suite takes **3-6 min** in a warm worktree.
- A 45-module HLO perf suite runs in **4-7 min** on 21-26 MI350X workers at
  once, with a median noise of 0.2%.

The tools that make this the default are `dev_tools/`, `perf_tools/` and a set
of Claude Code skills, all on the `rocm-dev-infra` branch of ROCm/xla.

What follows:
- Section 2 details the approach.
- Section 3 gives the measurements.
- Sections 4-6 describe the tools, the agent skills and the everyday workflows.
- Section 7 shows how to get started, and Section 8 lists further work.

## 2. Approach

**Thin client, warm cache.** The CI job that builds and tests `main` every 6
hours fills BB's cache with every action needed to build and test XLA at that
commit. A developer build of the same commit, with the same cache keys, gets
almost everything from that cache:
- In the first run of a new worktree, when nothing is cached locally yet,
  93-99.5% of the actions Bazel sent to BB were answered from BB's cache.
- Only the touched files and the tests themselves run remotely.

The developer's machine runs only the Bazel client. It needs neither its own
GPU nor much CPU, so its GPUs stay free and several tasks fit on one machine.
Four details matter:
- **The cache keys.** A build only hits CI's cache if it uses the same settings
  as CI. Our scripts set them. Without them, the hit rate drops to about 1%.
- **Access.** `--config=rocm_rbe_internal` needs no setup on the AMD network,
  because a credential helper fetches short-lived tokens.
- **The network.** The client talks to BB for every action: it uploads the
  inputs BB doesn't have yet, asks for cache hits, and downloads the outputs it
  needs. A thin client is only as fast as its link to BB, so the machine has to
  sit on the AMD network with a fast, low-latency connection to the cluster. A
  machine on a slow or distant link loses much of the speed-up, however warm
  the cache is.
- **Disk.** Disk is the limit, not CPU. Each output base takes 40-43 GB even
  with `--remote_download_minimal`, on top of a 38 GB repository cache that all
  of them share. With 200 GB free, that is about four active tasks. Twelve
  output bases took 376 GB on one of our machines.

**One worktree per task.** A git worktree shares the repository's objects and
costs seconds to create. Each one gets its own Bazel server and output base.
The expensive part is the output base's first run: repository fetch, ROCm
unpack and analysis. That cost is paid once per worktree and reused on every
later run. So tasks get their own worktree, and a worktree is kept for as long
as its task lives.

**One workflow.** Developers and agents use the same entry points:
`run_test.sh`, `xla_checkout.sh`, `bazel_output_bases.sh`, `rbe_hlo_eval.sh`
and `bisect_run.sh`. The Claude Code skills on top of them encode the team's
conventions: base on the commit CI last built, branch naming, title-only commits, a
ROCm/xla PR before upstream. Agents follow the same conventions as developers,
because the skills are where those conventions are written down.

## 3. Measurements

Unless noted, all runs were on BB with CI's cache keys, based on the commit CI
last built.

### 3.1 From checkout to first result

| Stage | Time | Notes |
|---|---|---|
| One-time clone of `rocm-dev-infra` and `upstream` | not timed | Once per machine. All worktrees share its 820 MB `.git`. |
| One-time download of the ROCm tarball | **~47 min** (one run) | Once per machine and ROCm version, at about 4 MB/s for a 10 GB tarball. It lands in Bazel's repository cache, which every output base shares. |
| New worktree | **4-7 s** (3 runs) | 11.3k files, 479 MB. |
| First run in the worktree | **13-18 min** (median 15, n=5) | About 8 min of server start, repository fetch, ROCm unpack (5-6 min per new output base) and analysis. Then ~16k remote cache hits and only 80-1,200 actions run remotely. Leaves a 40-43 GB output base. |

### 3.2 Iteration

| Stage | Time | Notes |
|---|---|---|
| Edit, rerun one or a few tests | **36-98 s** | Only the changed files and their dependents rebuild. Most of the time is the test itself. |
| Rerun with nothing changed | **6.6 s** | 430 targets analyzed, nothing executed. |

### 3.3 Test suites

| Suite | Time | Tests |
|---|---|---|
| `ci_rocm_cpu` over `//xla/...`, first run in a new worktree | **19 min** | 173 |
| `ci_rocm_cpu` over `//xla/...`, warm worktree | **2 min** (112 s) | 173 |
| `ci_single_gpu` over `//xla/...`, warm worktree | **3-6 min** (193-366 s) | 430 |

### 3.4 Performance runs

| Run | Time | Notes |
|---|---|---|
| HLO perf suite, 40 one-GPU leaves (`rbe_hlo_eval.sh all`) | **3.8-7.3 min** warm | 45 modules, 20 runs each, noisy leaves rerun. Spread over 21-26 MI350X workers at once. |

**Noise.** Run-to-run noise is small enough for the changes we measure. Across
four all-model runs, the median module varied by about 0.2% of its time, and no
module by more than 1.3%. The time change is reported as (new - base) / base,
so negative means faster.

## 4. The toolbox

Everything lives on the `rocm-dev-infra` branch, which is ROCm/xla's default:

```bash
git clone git@github.com:ROCm/xla.git ~/xla-dev-infra
git -C ~/xla-dev-infra remote add upstream https://github.com/openxla/xla
```

### 4.1 Develop: `dev_tools/`

| Tool | What it does |
|---|---|
| `run_test.sh` | Runs `bazel test` the way ROCm CI does, through the checkout's `run_xla_ci_build.sh`, locally or on BB. Adds CI's cache keys. `--xla <ref>` tests any branch or SHA in its own worktree. `--config=ci_rocm_cpu` / `ci_single_gpu` / `ci_multi_gpu` select what each CI step runs. |
| `xla_checkout.sh` | Creates or reuses `worktrees/<name>` for a branch, remote ref or SHA. |
| `bazel_output_bases.sh` | Lists, stops and deletes output bases by worktree, with size, last use and whether a run is using the base. |

```bash
dev_tools/run_test.sh --xla <user>/my-fix --config=rocm_rbe_internal \
    //xla/backends/gpu/autotuner:fission_backend_test
```

### 4.2 Measure: `perf_tools/`

| Tool | What it does |
|---|---|
| `hlo_eval_tools/rbe_hlo_eval.sh` | Replays the pre-optimization HLO of 27 JAX models on BB's MI350 pools: 11 LLMs, 10 vision/diffusion, 4 multimodal and 2 science, in training and inference. Runs each module 20 times and reruns noisy leaves, keeping the attempt with the smallest spread. Writes `summary.tsv` with median, IQR sigma and status per module. |
| `hlo_eval_tools/hlo_eval_summarize.py` | Compares two or more runs module by module. |
| `hlo_eval_tools/bisect_run.sh` | `git bisect run` script for a perf regression (`--mode time`), a crash (`status`) or a specific error (`grep`). Builds and times on the developer's machine and its GPU. |

```bash
perf_tools/hlo_eval_tools/rbe_hlo_eval.sh --xla rocm/main all -- --jobs=200
perf_tools/hlo_eval_tools/rbe_hlo_eval.sh --xla <user>/my-fix sdxl,vit inference/1gpu
```

## 5. Agents use the same toolbox

The repository ships Claude Code skills in `.claude/skills/`. They load
automatically when `claude` runs in `~/xla-dev-infra`.

| Skill | Use when |
|---|---|
| `fix-issue` | A bug, failing test or regression, taken all the way to a PR. Calls the skills below. |
| `run-xla-tests` | Choosing and running the tests a change affects. |
| `run-hlo-perf-rbe` | Perf runs and A/B tests on BB, and reading `summary.tsv`. |
| `bisect-xla` | Finding the commit behind a test failure or slowdown. |
| `bazel-hygiene` | Every Bazel run: warm servers, CI's cache keys, one worktree per task, disk. |
| `comment-hygiene` | Trimming code comments to the ones that say what the code can't, before a commit. |
| `xla-pr-description` | Filling in the openxla/xla PR template from the branch's commits and diff. |
| `create-pr` | Opening the PR on ROCm/xla, with a link to send it upstream. Claude confirms before every push or post. |
| `review-xla-pr` | Reviewing an XLA PR. |

Because agents use the same scripts, an agent's task looks like a developer's
task, only run in parallel with others.

An agent's work is reviewed like any other PR. Review is not only a check that
the change is correct. It keeps the codebase's complexity under control, and it
keeps the team owning its code: every change, whoever wrote it, is one the team
has seen and accepted.

## 6. Workflows

These are the steps a developer follows by hand, and the steps the `fix-issue`,
`run-xla-tests`, `run-hlo-perf-rbe` and `bisect-xla` skills follow for an agent.
Every build and test runs on BB.

**Feature or fix.**
1. The feature branch starts from the latest `main`. CI builds `main` every 6
   hours, so the latest commit is at most a few hours newer than the one CI
   last built, and most of its build is already in BB's cache. The exception
   is an LLVM integrate since that build, which rebuilds almost everything.

   ```bash
   git fetch upstream main
   git worktree add -b <user>/<feature> worktrees/<feature> upstream/main
   ```

2. The developer runs the tests the change affects: the tests in each changed
   package, and the tests of the targets that depend on it.

   ```bash
   dev_tools/run_test.sh --xla worktrees/<feature> --config=rocm_rbe_internal \
       //xla/pkg:a_test //xla/pkg:b_test
   ```

   The first run warms the worktree up in about 15 min.
3. The developer edits and reruns the same command, at about a minute per
   iteration.
4. Before the PR, the developer can also run the CI suites over `//xla/...`
   with `--config=ci_single_gpu` and `--config=ci_rocm_cpu`. This is optional,
   since CI runs them on the PR. In the warm worktree the CPU suite takes 2 min
   and the single-GPU suite 3-6 min.

With Claude, the same workflow is a few requests in `~/xla-dev-infra`, where
the skills load. Requests name the branch, because `~/xla-dev-infra` itself is
not the feature's checkout:
- "Fix <issue URL>." The `fix-issue` skill does every step above.
- "Implement <what> on <user>/<feature>." Then "Run the affected tests of
  <user>/<feature>."
- "Create a PR for <user>/<feature>." Claude waits for an OK before it pushes.

**Performance A/B of a feature.** The question is how much faster, or slower,
the feature is than the commit it started from.
1. Both arms run in the feature's own worktree, one after the other. Switching
   the worktree between the base and the feature branch rebuilds only what
   differs.

   ```bash
   git -C worktrees/<feature> checkout --detach <base>
   perf_tools/hlo_eval_tools/rbe_hlo_eval.sh --xla worktrees/<feature> all
   git -C worktrees/<feature> checkout <user>/<feature>
   perf_tools/hlo_eval_tools/rbe_hlo_eval.sh --xla worktrees/<feature> all
   ```

2. Once the worktree is warm, each run takes 4-7 min. The arms alternate, base,
   feature, base, feature, so a drift on the cluster shows up in both.
3. `hlo_eval_summarize.py` compares the result directories module by module.
   A difference below about 1% is repeated before it is believed.

With Claude: "Run a perf A/B of <user>/<feature> against its base." The
`run-hlo-perf-rbe` skill does the rest.

**Bisecting a failing test.** A test passes at a commit CI built earlier and
fails at a newer commit.
1. A detached worktree starts at the failing commit, and the failure is
   reproduced there on BB, with `--runs_per_test=N` if it is flaky:

   ```bash
   dev_tools/xla_checkout.sh <bad> bisect
   dev_tools/run_test.sh --xla worktrees/bisect --config=rocm_rbe_internal \
       //xla/service/gpu:some_test --test_output=all
   ```

2. `git bisect run` drives the same script at every step. The good commit is
   the last commit at which CI saw the test pass:

   ```bash
   cd worktrees/bisect
   git bisect start <bad> <good>
   git bisect run ../../dev_tools/run_test.sh --config=rocm_rbe_internal \
       //xla/service/gpu:some_test
   ```

   It takes log2(N) steps for N commits. Each step rebuilds only what changed
   since the previous one, on BB. If some commits in the range do not build,
   the `bisect-xla` skill wraps the script so those commits are skipped instead
   of counted as bad.
3. With the first bad commit known, the fix follows the feature workflow, with a
   regression test that fails before the fix and passes after it.

With Claude: "Bisect //xla/service/gpu:some_test." Then "Fix it." The
`bisect-xla` and `fix-issue` skills do the rest.

## 7. Getting started

A developer new to this workflow:
1. Clones `rocm-dev-infra` and adds the `upstream` remote (Section 4).
2. On the AMD network, runs
   `dev_tools/run_test.sh --xla rocm/main --config=rocm_rbe_internal <a test>`.
   This first run is the 15-minute warm-up.
3. Uses one worktree per task, and checks disk with
   `dev_tools/bazel_output_bases.sh list --no-size`.
4. Optionally, runs `claude` in `~/xla-dev-infra` and asks it to "Fix <issue
   URL>" or "Run the affected tests of <user>/<feature>".

Details are in
[`dev_tools/README.md`](https://github.com/ROCm/xla/blob/rocm-dev-infra/dev_tools/README.md).

## 8. Further work

- **More GPU architectures and SPX mode.** BB's GPU workers are MI350X in DPX
  mode, with each GPU split into two partitions. Perf work also needs SPX mode,
  the whole GPU as one device, and pools of other architectures, so a change
  can be measured where it matters. 4-GPU workers would bring the multi-GPU
  tests to BB too.
- **Faster startup for a new worktree.** Each new output base unpacks the
  ROCm tarball again, which takes 5-6 min and 6 GB of its first run. Sharing
  one unpacked ROCm between output bases would cut both.
- **Better test sharding.** The single-GPU suite ran in about 3 min with finer
  test sharding, against about 6 min today. The same change
  would shorten CI as well as developer runs.
- **Less ROCm start-up per test.** Every GPU test process starts the ROCm
  runtime on its own. How much of a short test's time goes to that has not
  been measured yet, and it is worth finding out.
