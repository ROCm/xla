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
| Convolution: forward, input gradient, filter gradient; `f16`, `bf16`, `f32`; 1 to 3 spatial dimensions; any stride, padding and dilation; grouped and depthwise; channels first or last | hipDNN, the faster one of its MIOpen engines | MIOpen, as without the flag |
| Forward convolution followed by an optional per-channel bias and a rectifier (`max(x, 0)`, or a clamp between two constants such as ReLU6), `f16` and `f32` | one hipDNN graph, where that is not slower than the convolution alone followed by a kernel of XLA's | hipDNN runs the convolution alone, XLA the rest; or MIOpen as above |
| Fused attention (`__cudnn$fmha*` Custom Calls, as emitted by `jax.nn.dot_product_attention(implementation="cudnn")`): forward and gradient, `f16` and `bf16`, causal, sliding window, padding and bias masks, dropout, head dims up to 512 | hipDNN, the fastest one of its HIP kernel engines | an error: there is no other implementation |
| Layer norm (needs `--xla_gpu_enable_cudnn_layer_norm` as well): inference, training and gradient | hipDNN, HIP kernel engine | XLA's own kernels |

Everything else keeps its existing ROCm implementation with or without the
flag. In particular matrix multiplication fusions keep using hipBLASLt and
Triton directly (hipDNN's only matmul engine is hipBLASLt), batch
normalization keeps using MIOpen, and convolutions of other types (`f64`,
integers), true convolutions (reversed windows) and convolutions with more
than three spatial dimensions keep using MIOpen.

hipDNN has no engine for FP8 attention, paged attention, attention with a score
modifier, packed sequences, and the gradient of attention that combines a bias
with a causal, sliding window or padding mask. These fail to compile on ROCm
with an error that names the operation. (JAX does not ask for the last one: it
folds the masks into the bias, which is a graph hipDNN's backward engines run.)

The layer norm engine is there for completeness. With hipDNN 0.6 on an MI355X
it is slower than the kernels XLA generates for a layer norm (by a quarter
forward, and by more for the gradient), which is why it stays behind its flag.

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
    error says which of these it is. Before that, a call whose head dim no
    engine takes is given one that an engine does take
    (`HipDnnFmhaHeadDimPadding`): the head dim of its operands is padded with
    zeros, which changes neither the attention nor its gradients, and the
    results are sliced. hipDNN's backward engines take multiples of 8, for
    example.
*   A layer norm is only rewritten if hipDNN has a plan for it. Otherwise the
    HLO stays as it is.
*   With `--xla_gpu_deterministic_ops` or
    `--xla_gpu_exclude_nondeterministic_ops` only engines that guarantee
    reproducible results are considered. Convolutions then use MIOpen's
    deterministic engine. For attention, hipDNN's engines with that guarantee
    take a few head dims (64, 128, 256 and 512 on an MI355X with hipDNN 0.6;
    64 and 128 if the call has a bias); a call with another head dim is padded
    to one of those, as above. A call none of them takes at any head dim is an
    error that says so: XLA does not fall back to an engine without the
    guarantee.
*   A DNN-library graph fusion that is already in the module the compiler is
    given (`__cudnn$fusion`) runs through hipDNN if hipDNN has an engine for it
    and is an error otherwise: unlike a convolution that has not been fused, it
    has no other form to go back to.

### Choosing between engines

hipDNN usually has more than one engine for a graph, and the one its heuristic
ranks first is not always the fastest: MIOpen's deterministic engine runs an
`f16` convolution almost twice as fast as its default engine on an MI355X, and
which attention engine wins depends on the masks and the lengths of a call. So
where XLA autotunes (`--xla_gpu_autotune_level` above 0, the default, and none
of the determinism flags), the compiler lets hipDNN run the graph with every
engine that accepts it, on scratch operands on the device, and takes the
fastest one (`HipDnnPlanRequest::measure`). The scratch operands are zeros;
the sequence lengths of a padding mask, which decide how much work attention
has left, are spread evenly from short to full over the batch. An engine has
to be 3% faster than one ranked before it to replace it. A graph is measured
once per process; the same graph in another module, or in another layer of the
same model, gets the same engine without being run again. If the device has no
memory for the scratch operands, hipDNN's heuristic decides as it does without
autotuning.

The same measurements decide what hipDNN is given:

*   **Epilogues.** hipDNN's convolution engines run a bias and a rectifier in
    the graph of the convolution, but not always well: a clamp, 16-bit floats
    or a stride can make the fused graph several times slower than the
    convolution alone. The compiler measures both. The epilogue stays in the
    hipDNN graph if that takes no longer than the convolution alone plus what
    the epilogue costs as a kernel of XLA's, which is what moving the result of
    the convolution once costs (`HipDnn::MeasureCopy`).
*   **Layouts.** hipDNN runs the convolutions of dense networks faster
    channels-last than channels-first: between 0.5x and 1.05x the time on an
    MI355X for one to three spatial dimensions, `f32` and `bf16`, forward and
    gradients (the input gradient of a three-channel stem is the exception at
    1.25x). Grouped and depthwise convolutions are 1.1x to 1.8x slower
    channels-last. So the convolutions of a channels-last program, which is
    what JAX programs mostly are, keep their layout and need no transposes if
    no convolution of the module is grouped. `--xla_gpu_force_conv_nchw` and
    `--xla_gpu_force_conv_nhwc` override this.

The measurements run while a module is compiled. Each engine of each distinct
graph executes a handful of times; what takes time is the first execution of a
MIOpen engine, in which MIOpen searches for its algorithm. MIOpen keeps what it
finds (`~/.config/miopen`, `~/.cache/miopen`), so this is seconds per
convolution the first time a shape is seen on a machine and around ten
milliseconds per engine afterwards. An executable then starts with the engines
it will keep: nothing is left to find on its first run.

With `--xla_gpu_autotune_level=0` nothing is measured. Every graph gets the
engine hipDNN ranks first, every epilogue hipDNN accepts is fused, convolutions
get the channels-first layout, and MIOpen searches for its algorithms when the
executable first runs. This is also what a compilation with one of the
determinism flags does, restricted to the engines with the guarantee: its
result must not depend on timing.

`HIPDNN_FORCE_BENCHMARKING=1` makes MIOpen's search exhaustive. That may find
faster algorithms, at the price of tens of seconds per convolution the first
time.

### Keeping the measurements

A measurement is remembered by the process that made it. With the directory of
XLA's autotune cache,

```sh
XLA_FLAGS="--xla_gpu_enable_hipdnn=true --xla_autotune_cache_dir=/path/to/cache"
```

it is also written to `/path/to/cache/hipdnn/`: one small text file per graph
and per size of a copy, with the engine that was chosen, its time and the
times of the engines it was compared with. A later process that compiles the
same graph, on the same device and with the same hipDNN (versions and engine
plugins), takes the engine from the file and runs nothing. Compiling then
costs one plan per graph, as it does without measuring, and less where a
fusion is known to be slower than its convolution: the times that were kept
say so before hipDNN builds a plan for the fusion.

What an engine does once is not skipped, only moved: with an engine from the
cache nothing has run on the device when the executable starts, so MIOpen
searches for its algorithm in the first execution, as it does with
`--xla_gpu_autotune_level=0`.

`--xla_autotune_cache_mode` applies as it does to the autotuner:
`AUTOTUNE_CACHE_MODE_READ` uses what is there and adds nothing,
`AUTOTUNE_CACHE_MODE_WRITE_ONLY` measures everything and writes it. An entry
whose engine no longer builds a plan for its graph is measured again and
replaced. Nothing else invalidates an entry: a directory is as good as the
moment its measurements were made, and deleting `hipdnn/` in it is how they
are made again. Compilations with one of the determinism flags do not measure
and do not use the directory.

hipDNN's plans are not serializable. XLA stores a description of the graph, the
engine and the workspace the plan needs; the plan is rebuilt with that engine
when the executable is loaded, and loading fails if it no longer fits the
workspace. The MIOpen engine picks its algorithm when a graph first executes,
so hipDNN graphs are not recorded into command buffers.

An execution needs hipDNN's handle bound to its stream. Binding is not free
(MIOpen queries the device every time), so XLA binds the handle only when the
stream is another one than that of the execution before, as it does with
cuDNN's handle.

## Finding out what ran

A result that is right says nothing about which library computed it. XLA logs
what hipDNN does:

```sh
TF_CPP_VMODULE=rocm_hipdnn=1    # one line for hipDNN itself, one per measured graph and per execution plan
TF_CPP_VMODULE=rocm_hipdnn=3    # and one line per executed graph
TF_CPP_VMODULE=hipdnn_conv_fusion_delegate=1,amdgpu_compiler=1  # what the compiler decided, and why
TF_CPP_VMODULE=hipdnn_fmha_head_dim_padding=1                   # the attention calls whose head dim was padded
```

```
hipDNN initialized: hipdnn-0.7.0.bbbcf44c3/0.6.0.bbbcf44c3[libhip_kernel_provider.so,libhipblaslt_plugin.so,libmiopen_plugin.so], backend libhipdnn_backend.so
hipDNN plan measured: graph=conv_fprop engine=MIOPEN_ENGINE_DETERMINISTIC (-6748551569128940061) workspace=822378496 candidates=[MIOPEN_ENGINE 0.657 ms (first run 1711.18 ms), MIOPEN_ENGINE_DETERMINISTIC 0.357 ms (first run 201.613 ms)]
hipDNN runs fusion fusion in 5.19652 ms (MIOPEN_ENGINE) and its convolution alone in 1.73845 ms (MIOPEN_ENGINE); the epilogue costs 0.132528 ms as a kernel of its own: XLA runs the epilogue
hipDNN plan built: graph=conv_fprop engine=MIOPEN_ENGINE_DETERMINISTIC (-6748551569128940061) workspace=822378496
hipDNN graph executed: conv_fprop
```

"plan measured" is the choice of an engine while a module is compiled, with
what each candidate took per execution and in its first one (where MIOpen
searches for its algorithm: this is what a measurement costs); "plan built" is
the plan of an executable. With a cache directory, a graph an earlier process
measured is logged as "plan from the measurement cache" instead, and
`TF_CPP_VMODULE=hipdnn_measurement_cache=1` names the files that are written.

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
    `CuDnnThunk`, `NormThunk`). `GpuLayoutAssignment` has the layout rule.
*   `xla/backends/gpu/amdgpu_compiler.cc`: where the passes run.
