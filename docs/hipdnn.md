# hipDNN on the ROCm GPU backend

hipDNN (`projects/hipdnn` in
[ROCm/rocm-libraries](https://github.com/ROCm/rocm-libraries)) is AMD's graph
API for deep learning primitives: a frontend that mirrors the cuDNN frontend, a
backend library (`libhipdnn_backend.so`) and engine plugins that run the graphs
(MIOpen, hipBLASLt, HIP kernels). On ROCm devices XLA can run the operations
that go through the cuDNN Graph API on CUDA devices through hipDNN instead.

It is off by default:

```sh
XLA_FLAGS=--xla_gpu_enable_hipdnn=true
```

The flag is read when a module is compiled. Without it nothing about the ROCm
backend changes, and hipDNN is neither needed nor loaded.

It is a debug option of the module that is compiled, so a client can also set
it for a single compilation instead of the whole process. From JAX:

```python
jax.jit(f, compiler_options={"xla_gpu_enable_hipdnn": True})
```

## What runs through hipDNN

| Operation | With the flag | Otherwise |
| --------- | ------------- | --------- |
| Convolution: forward, input gradient, filter gradient; `f16`, `bf16`, `f32`; 1 to 3 spatial dimensions; any stride, padding and dilation; grouped and depthwise; channels first or last | hipDNN, MIOpen engine | MIOpen, as without the flag |
| Forward convolution followed by an optional per-channel bias and a rectifier (`max(x, 0)`, or a clamp between two constants such as ReLU6), `f16` and `f32` | one hipDNN graph | hipDNN runs the convolution alone, XLA the rest; or MIOpen as above |
| Fused attention (`__cudnn$fmha*` Custom Calls, as emitted by `jax.nn.dot_product_attention(implementation="cudnn")`): forward and gradient, `f16` and `bf16`, causal, sliding window, padding and bias masks, dropout | hipDNN, HIP kernel engines | an error: there is no other implementation |
| Layer norm (needs `--xla_gpu_enable_cudnn_layer_norm` as well): inference, training and gradient | hipDNN, HIP MLOps engine | XLA's own kernels |

Everything else keeps its existing ROCm implementation with or without the
flag. In particular matrix multiplication fusions keep using hipBLASLt and
Triton directly (hipDNN's only matmul engine is hipBLASLt), batch
normalization keeps using MIOpen, and convolutions of other types (`f64`,
integers), true convolutions (reversed windows) and convolutions with more
than three spatial dimensions keep using MIOpen.

hipDNN has no engine for FP8 attention, paged attention, attention with a score
modifier, packed sequences, and the gradient of attention that combines a bias
with a causal, sliding window or padding mask. These fail to compile on ROCm
with an error that names the operation.

## How XLA decides

Which library runs an operation is decided by the compiler, for the device the
module is compiled for:

*   A convolution is only considered if hipDNN can express it
    (`ConvKindAssignment`). After layout assignment `ConvFusionRewriter` forms
    the same DNN-library graph fusion a cuDNN convolution becomes, and asks
    hipDNN whether one of its engines builds an execution plan for it, first
    with the epilogue, then for the convolution alone. If there is a plan, the
    engine is recorded in the fusion, and that engine is the one that runs. If
    there is none, the convolution becomes the same MIOpen Custom Call it would
    have been without the flag. This is also what happens to every convolution
    when hipDNN cannot be used at all: XLA was built without it, the backend
    library or its plugins are not installed or do not load, or the module is
    compiled without a device.
*   Fused attention has no other implementation on ROCm. If hipDNN is disabled,
    cannot be used or has no engine for the call, the compilation fails and the
    error says which of these it is.
*   A layer norm is only rewritten if hipDNN has a plan for it. Otherwise the
    HLO stays as it is.
*   With `--xla_gpu_deterministic_ops` or
    `--xla_gpu_exclude_nondeterministic_ops` only engines that guarantee
    reproducible results are considered. Convolutions then use MIOpen's
    deterministic engine. hipDNN has no deterministic attention and layer norm
    engines, so attention is an error and layer norms are not rewritten.
*   A DNN-library graph fusion that is already in the module the compiler is
    given (`__cudnn$fusion`) runs through hipDNN if hipDNN has an engine for it
    and is an error otherwise: unlike a convolution that has not been fused, it
    has no other form to go back to.

hipDNN's plans are not serializable. XLA stores a description of the graph, the
engine and the workspace the plan needs; the plan is rebuilt with that engine
when the executable is loaded, and loading fails if it no longer fits the
workspace. The MIOpen engine picks its algorithm when a graph first executes,
so hipDNN graphs are not recorded into command buffers.

## Finding out what ran

A result that is right says nothing about which library computed it. XLA logs
what hipDNN does:

```sh
TF_CPP_VMODULE=rocm_hipdnn=1    # one line for hipDNN itself, one per execution plan
TF_CPP_VMODULE=rocm_hipdnn=3    # and one line per executed graph
TF_CPP_VMODULE=hipdnn_conv_fusion_delegate=1,amdgpu_compiler=1  # what the compiler decided, and why
```

```
hipDNN initialized: hipdnn-0.6.0.597f2e3b/0.5.0.597f2e3b[libhip_kernel_provider.so,libhipblaslt_plugin.so,libmiopen_plugin.so], backend libhipdnn_backend.so
hipDNN plan built: graph=conv_fprop engine=MIOPEN_ENGINE (1563989756945604898) workspace=6912
hipDNN graph executed: conv_fprop
```

In the optimized HLO, a convolution hipDNN runs is a `kCustom` fusion with
`kind: "__cudnn$fusion"` and the id of the engine as its `plan_id`; a
convolution MIOpen runs is a `__cudnn$convForward`, `__cudnn$convBackwardInput`
or `__cudnn$convBackwardFilter` Custom Call.

## Requirements

*   A ROCm toolkit with hipDNN frontend 0.6.0 or later when XLA is built (ROCm
    10.3). With an older toolkit XLA builds without hipDNN: the flag then
    produces a warning, convolutions keep using MIOpen, and fused attention
    fails to compile as it does without the flag.
*   `libhipdnn_backend.so` and its engine plugins when the flag is used. XLA
    does not link against hipDNN: the backend is loaded the first time a
    module needs it. It is found next to the HIP runtime or on the library
    search path; `HIPDNN_BACKEND_LIBRARY_PATH` names another directory and
    `HIPDNN_PLUGIN_DIR` another plugin directory.

## Source

*   `xla/stream_executor/rocm/rocm_hipdnn.{h,cc}`: the boundary. The header has
    no hipDNN types; `rocm_hipdnn.cc` is the only file that includes hipDNN
    headers. Graphs cross it as `hipdnn_graph_spec.proto` messages.
*   `xla/backends/gpu/hlo/transforms/hipdnn_*`: lowering of HLO to graph
    descriptions and the compiler passes, shared with the cuDNN path where the
    logic does not depend on the library (`ConvKindAssignment`,
    `ConvFusionRewriter`, `ConvDimensionAdapter`, `CudnnNormRewriter`,
    `CuDnnThunk`, `NormThunk`).
*   `xla/backends/gpu/amdgpu_compiler.cc`: where the passes run.
