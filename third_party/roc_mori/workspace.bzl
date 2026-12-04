"""MORI - ROCm Modular RDMA Interface.

Hermetic Bazel build of @roc_mori from a GitHub source tarball, with all
BUILD files supplied as overlays from this directory (Option 4 — Bazel
label list for hermetic overlays).

To update to a new commit:
  1. Change _MORI_COMMIT to the new full SHA.
  2. Run any bazel build that touches @roc_mori — Bazel will print the
     actual sha256 in the error output; paste it back here. (A stale or
     empty _MORI_SHA256 both cause Bazel to report the correct hash.)
"""

load("//third_party:repo.bzl", "tf_http_archive", "tf_mirror_urls")

# Vendored from mori:pemeliya/collectives-develop on 29-November-2026
# ("XLA collectives: tupled push all-gather"), 7 commits after tag xla-pin-20261126.
_MORI_COMMIT = "53ee7bf78254402675bee9514f4e89b5931dec1b"
_MORI_SHA256 = "e7e6b6f1efebbfa14c2d8d3388d667902db9b3da2b6a2d0e8549f8480dc6cb68"

def xla_repo():
    """Registers @roc_mori, fetched from GitHub and overlaid with our BUILD files."""
    if not _MORI_SHA256:
        fail(
            "_MORI_SHA256 is empty in third_party/roc_mori/workspace.bzl. " +
            "Run a build to have Bazel print the actual sha256 for commit " +
            "{}, then paste it into _MORI_SHA256.".format(_MORI_COMMIT),
        )
    tf_http_archive(
        name = "roc_mori",
        sha256 = _MORI_SHA256,
        strip_prefix = "mori-{}".format(_MORI_COMMIT),
        urls = tf_mirror_urls(
            "https://github.com/ROCm/mori/archive/{}.zip".format(_MORI_COMMIT),
        ),
        # Top-level BUILD (exports headers-only targets and the config header).
        build_file = "//third_party/roc_mori:roc_mori.BUILD",
        # Additional BUILD overlays, one per MORI sub-library we have bazelified.
        # Adding a new sub-library (e.g. src/application) is a single extra
        # entry here plus a sibling BUILD.<name> file in this directory.
        link_files = {
            "//third_party/roc_mori:src_application.BUILD": "src/application/BUILD.bazel",
            "//third_party/roc_mori:src_cco.BUILD": "src/cco/BUILD.bazel",
        },
    )
