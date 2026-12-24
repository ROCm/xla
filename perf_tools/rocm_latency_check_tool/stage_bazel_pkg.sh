#!/usr/bin/env bash
# No longer needed: the package is built in place, from an XLA checkout that
# injects perf_tools/ as a repository. Kept only to point old invocations at the
# new one; delete once nothing calls it. See README.md, "Running on RBE with
# Bazel".
cat >&2 <<'EOF'
stage_bazel_pkg.sh: nothing to stage any more. From the root of this repo:

  dev_tools/run_test.sh --xla <dir|ref> --config=rocm_rbe_internal \
    --inject_repository=perf_tools="$PWD/perf_tools" \
    @perf_tools//rocm_latency_check_tool:latency_check_1gpu \
    --test_output=all --nocache_test_results \
    --remote_download_regex='.*/testlogs/external/[^/]*perf_tools/.*'
EOF
exit 2
