# Copyright 2026 The OpenXLA Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Build rules for sources that are written against the cuDNN frontend API.

Two libraries implement the cuDNN frontend API (cudnn_frontend): NVIDIA's cuDNN
frontend on top of cuDNN, and the cuDNN compatibility layer of the hipDNN
frontend on top of hipDNN. XLA has one set of sources that uses the API, and
builds it against each of the two: for CUDA against cuDNN, for ROCm against
hipDNN. The rules here declare both variants of a target from one definition,
so that neither the sources nor the targets need a preprocessor conditional or
a select() to tell the two apart.
"""

load("@local_config_rocm//rocm:build_defs.bzl", "if_rocm_hipdnn")
load("//xla/tests:build_defs.bzl", "AMD_GPU_DEFAULT_BACKENDS", "xla_test")
load("//xla/tsl/platform:rules_cc.bzl", "cc_library")

# What is appended to the name of a target to get the name of its variant for
# hipDNN.
HIPDNN_SUFFIX = "_hipdnn"

# The hipDNN frontend needs exceptions, which the other XLA sources are built
# without. No exception leaves the code that is built with these options, see
# WithCudnnFrontend() in //xla/stream_executor/gpu:cudnn_graph.
HIPDNN_COPTS = ["-fexceptions"]

# The libraries that give a target the cuDNN frontend API: the headers of the
# API and of cuDNN, by the paths under which the sources include them. The
# headers of the API include the ones of cuDNN, whether a source does or not.
CUDNN_FRONTEND_DEPS = [
    "@cudnn_frontend_archive//:cudnn_frontend",
    "@local_config_cuda//cuda:cudnn_header",  # build_cleaner: keep
]

HIPDNN_FRONTEND_DEPS = [
    "//third_party/hipdnn:cudnn_frontend",
    "//third_party/hipdnn:cudnn_header",  # build_cleaner: keep
]

def hipdnn_tags():
    """Returns the tags of a target that is built against hipDNN.

    hipDNN is an optional part of a ROCm toolkit. Where the toolkit has none
    that XLA can be built with, the targets that need it are left out of what
    wildcard target patterns build ("manual").
    """
    return ["gpu", "rocm-only"] + if_rocm_hipdnn([], ["manual"])

def hipdnn_variant(label):
    """Returns the label of the variant for hipDNN of a target."""
    return label + HIPDNN_SUFFIX

def cudnn_frontend_cc_library(
        name,
        deps = [],
        cudnn_frontend_deps = [],
        cudnn_deps = [],
        hipdnn_deps = [],
        copts = [],
        cudnn_copts = [],
        tags = [],
        **kwargs):
    """Declares a cc_library that uses the cuDNN frontend API, once for each library that implements it.

    The targets are:

      <name>         built against cuDNN, tagged "cuda-only".
      <name>_hipdnn  built against hipDNN, tagged "rocm-only", from the same
                     sources.

    Args:
      name: the name of the library that is built against cuDNN.
      deps: the dependencies that both variants have.
      cudnn_frontend_deps: the dependencies that are themselves declared by
        this rule. Each variant depends on its own variant of them.
      cudnn_deps: the dependencies of the variant for cuDNN alone.
      hipdnn_deps: the dependencies of the variant for hipDNN alone.
      copts: the compiler options of both variants.
      cudnn_copts: the compiler options of the variant for cuDNN alone.
      tags: the tags of both variants, in addition to the ones that restrict
        them to their platform.
      **kwargs: the other attributes of both variants.
    """
    cc_library(
        name = name,
        copts = copts + cudnn_copts,
        tags = tags + [
            "cuda-only",
            "gpu",
        ],
        deps = deps + cudnn_frontend_deps + cudnn_deps,
        **kwargs
    )
    cc_library(
        name = hipdnn_variant(name),
        copts = copts + HIPDNN_COPTS,
        tags = tags + hipdnn_tags(),
        deps = deps + [hipdnn_variant(dep) for dep in cudnn_frontend_deps] + hipdnn_deps,
        **kwargs
    )

def cudnn_frontend_xla_test(
        name,
        deps = [],
        cudnn_frontend_deps = [],
        cudnn_deps = [],
        hipdnn_deps = [],
        backends = [],
        hipdnn_backends = AMD_GPU_DEFAULT_BACKENDS,
        tags = [],
        args = [],
        hipdnn_tests = [],
        copts = [],
        env = {},
        **kwargs):
    """Declares an xla_test of code that uses the cuDNN frontend API, once for each library that implements it.

    The targets are:

      <name>         the test of the variants for cuDNN, tagged "cuda-only".
      <name>_hipdnn  the test of the variants for hipDNN, tagged "rocm-only",
                     from the same sources. It runs with
                     --xla_gpu_enable_hipdnn, and runs the test cases that are
                     named in `hipdnn_tests`: hipDNN has a part of what cuDNN
                     has, and a test case that is added for cuDNN is not one
                     for hipDNN until it is listed.

    Args:
      name: the name of the test of the variants for cuDNN.
      deps: the dependencies that both tests have.
      cudnn_frontend_deps: the dependencies that are declared by
        cudnn_frontend_cc_library. Each test depends on its own variant of
        them.
      cudnn_deps: the dependencies of the test for cuDNN alone.
      hipdnn_deps: the dependencies of the test for hipDNN alone.
      backends: the backends of the test for cuDNN.
      hipdnn_backends: the backends of the test for hipDNN.
      tags: the tags of both tests, in addition to the ones that restrict them
        to their platform.
      args: the arguments of both tests.
      hipdnn_tests: the test cases that the test for hipDNN runs, as patterns
        of --gtest_filter.
      copts: the compiler options of both tests.
      env: the environment of both tests.
      **kwargs: the other attributes of both tests.
    """
    xla_test(
        name = name,
        args = args,
        backends = backends,
        copts = copts,
        env = env,
        tags = tags + ["cuda-only"],
        deps = deps + cudnn_frontend_deps + cudnn_deps,
        **kwargs
    )
    if not hipdnn_tests:
        fail("The test for hipDNN of %s needs the test cases that it runs." % name)
    xla_test(
        name = hipdnn_variant(name),
        args = args + ["--gtest_filter=" + ":".join(hipdnn_tests)],
        backends = hipdnn_backends,
        copts = copts + HIPDNN_COPTS,
        env = env | {"XLA_FLAGS": "--xla_gpu_enable_hipdnn=true"},
        tags = tags + ["rocm-only"] + if_rocm_hipdnn([], ["manual"]),
        deps = deps + [hipdnn_variant(dep) for dep in cudnn_frontend_deps] + hipdnn_deps,
        **kwargs
    )
