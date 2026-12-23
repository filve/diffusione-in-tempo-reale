## Use Flash Attention to save memory and improve speed.

DGL versions of the generation examples are linked below. Edit each script's
`var` block and follow the [DGL run instructions](../dgl/README.md).


Enabling flash attention for the diffusion model reduces memory usage by varying amounts of MB.
eg.:
 - flux 768x768 ~600mb
 - SD2 768x768 ~1400mb

`--attn-type auto|flash|off` controls flash attention. Its effect on speed depends
on GPU architecture, backend, driver, model, and tensor shapes. Automatic
selection uses backend rules and, for some paths, small probes; it does not
guarantee the fastest end-to-end generation. Compare `flash` and `off` with the
same model and generation settings over repeated runs, separating startup/probe
time from steady-state generation time. See [backend selection](backend.md)
for automatic selection rules and per-module overrides. You can also try
[quantized or sparse attention](#quantized-and-sparse-attention).

Watch for:
```
[INFO ] stable-diffusion.cpp:312  - Using flash attention in the diffusion model
```
and the compute buffer shrink in the debug log:
```
[DEBUG] ggml_runner.cpp:280 - flux compute buffer size: 650.00 MB(VRAM) on CUDA0 (peak across 1 segment)
```
This reports the actual peak compute workspace capacity per backend, including
CPU fallback. It excludes weights and cache buffers. Within a runner lifecycle,
the summary is printed only on the first graph or when backend capacities or the
segment count change.

## Quantized and sparse attention

Start with `--attn-type flash` as a baseline. Select one of the following
modes explicitly to compare it with flash attention. The default `auto` mode
never selects these kernels.

These modes require patched GGML and kernels compiled for your GPU. CUDA
requires Toolkit 12 or newer. HIP supports `sage` and `int8` on RDNA3, RDNA3.5
and RDNA4 for unmasked attention with head dimensions up to 128. See the
[HIP support table](sage_attention.md#hip) for version requirements.

| CLI option | Minimum NVIDIA GPU | When to try it |
| --- | --- | --- |
| `--attn-type sage` or `--sage-attn` | SM80 | Unmasked attention with head dimensions up to 128. Selects the highest supported [SageAttention version](sage_attention.md). |
| `--attn-type int8` or `--attn-type i8` | SM75 | Head dimensions up to 256, including layers with supported additive masks |
| `--attn-type spark` | SM80 | Long video sequences in Wan 2.1/2.2, LTX-2 and MiniMax H3 |

These options apply to the diffusion model, including the high-noise model
when present. Other modules keep their automatic settings. In DGL, set
`attn_type` on each `load_dit` call you want to change, for example
`load_dit(model_path, family = "wan2", attn_type = "spark")`.

Unsupported layers fall back to flash attention when available. If the build
or diffusion device lacks the requested SageAttention or `int8` kernel, loading the
diffusion model fails. With `spark`, an unsupported device also uses the
fallback path.

### SageAttention and INT8 attention

Attention quantization is independent of weight quantization. Use `sage1`,
`sage2`, `sage2++` or `sage3` to force a version. SageAttention3 uses NVFP4
for both matrix products on supported Blackwell GPUs. Earlier versions use
INT8 queries and keys with FP16 or FP8 probabilities and values.
INT8 attention uses 8-bit probabilities and values with INT32 accumulation.
On CUDA it can skip fully masked blocks of 64 keys. See the
[SageAttention guide](sage_attention.md) for kernel selection, mask layouts
and build instructions.

### Spark-Attn

Spark-Attn applies to video self-attention in Wan (including VACE) and LTX-2,
and to the main MiniMax H3 transformer. It requires at least 8,192 video tokens
and at most 131,072 total tokens. The layer must have unmasked F32 queries,
keys and values, equal query and key lengths, equal head counts and a head
dimension of 128.

For each query block, Spark-Attn computes token-level attention for the
highest-scoring 20% of video key blocks and uses weighted summaries for the
rest. Wan reference frames packed into the video sequence follow the same
rule. MiniMax H3 keeps blocks overlapping its conditioning prefix at token
level. That prefix counts only toward the total token limit. H3 can retry
with tiled flash attention if the full graph exceeds the device memory
budget during segmented execution.

### Compare speed and quality

Keep the seed, resolution, frame count and sampling settings fixed. Compare
output quality as well as time per step after warmup. Quantization and sparse
attention can change the result, and their preprocessing costs can outweigh
the savings on short sequences. Measure model loading and the first step
separately.

## Tune direct convolution.

`--conv-direct on|off|auto` selects direct convolution or the im2col-based
path. Performance depends on GPU architecture, backend, driver, model, and
tensor shapes, so enabling direct convolution can either improve or reduce speed.

Automatic selection uses small benchmarks on Vulkan and implicit GEMM checks
on other backends. It does not guarantee the fastest end-to-end generation.
Compare `on` and `off` with the same model and generation settings over
repeated runs, keeping flash attention unchanged and separating startup/probe
time from steady-state generation time. See [backend selection](backend.md)
for automatic selection rules and per-module overrides.

## Run conditional and unconditional CFG in one batched UNet forward.

For UNet models, the conditional and unconditional guidance branches are
concatenated into a single batch of two and run through one UNet forward per
step instead of two separate forwards. This is enabled by default whenever the
run qualifies for it.

When the device has no room for the batch and the margin the engine keeps free,
the two branches run one after the other for the rest of the pass, with the same
result up to rounding and about half the compute buffers; the log says so. Use
`--batched-cfg off` to force separate conditional and unconditional forwards
from the start. SYCL automatically uses separate forwards in builds configured
with `SD_USE_UPSTREAM_GGML=ON`.

In DGL mode the flag sets `batched_cfg` on the execution context. Compatible
`cfg(positive, negative, ...)` branches use batching automatically; combinations
that require separate forwards retain their original execution. See
[DGL context execution settings](../dgl.md#context-execution-settings).

## Use VAE tiling to reduce encode and decode memory usage.

`--vae-tiling` enables spatial tiling for both VAE encoding and decoding. The
default tile size is 256x256 **image pixels**, independent of the VAE scale factor:

```shell
--vae-tiling --vae-tile-size 256x256 --vae-tile-overlap 0.5
```

`--vae-tile-size` accepts one size or `WIDTHxHEIGHT`. A zero dimension uses the
256-pixel default. Sizes are rounded down to a multiple of the VAE scale factor
and capped at the current input dimensions. Explicit sizes below four latent
pixels per axis (or the full axis when it is smaller) are rejected. Encoding and
decoding use the same spatial sizes, without an additional encoding multiplier.
Inputs that fit within a tile are processed as one tile.

For a 512x512 image with the default 50% overlap, both encoding and decoding use
3x3 tiles. A 256-pixel tile corresponds to 32 latent pixels for an 8x VAE, 16 for
a 16x VAE, and 8 for a 32x VAE. Smaller tiles reduce each graph's memory demand,
but overlapping work can increase processing time and tiling can affect image
quality, especially during encoding. Use larger tiles when more context is needed.

`--vae-relative-tile-size` overrides the absolute size on each axis with a positive
value. Values up to and including 1 specify a fraction of the current input size;
values greater than 1 specify a target number of tiles per axis, accounting for
overlap. For example, `0.5x0.5` uses half the width and height in both encode and
decode. The target overlap is clamped to 0 through 0.5 and the actual overlap is
adjusted to fit the image. Size and overlap options require `--vae-tiling`.

**Migration:** `--vae-tile-size` and the C/JSON fields `tile_size_w` and
`tile_size_h` now use image pixels instead of latent units. The C/JSON fields
`tile_size_x/y` have been renamed to `tile_size_w/h`, and `rel_size_x/y` to
`rel_size_w/h`. The command-line option names are unchanged. For example, an old
decode tile size of 32 corresponds to 256 pixels for an 8x VAE or 512 pixels for a
16x VAE. Encoding no longer enlarges explicit or relative tile sizes.

The main VAE decode path retries allocation failures with smaller tiles, even
without `--vae-tiling`. Supported video VAEs first try temporal tiling; spatial
retries use at most 256-pixel tiles initially and then halve the effective tile
dimensions down to the minimum size. Each spatial retry must reduce the effective
tile size. These runtime adjustments do not change the caller's parameters.
Execution failures are not retried.

The VAE encode path retries allocation failures the same way. It starts from the
tile size the encoder's tiling resolver actually produces -- for VAEs that force
tiling, 256 pixels even with `--vae-tiling` off -- and then halves the effective
tile dimensions down to the minimum size. So for a 1024x1024 input with
`--vae-tiling` off, the first retry goes straight to 128x128. Each spatial retry
must reduce the effective tile size. Execution failures are not retried.

While a smaller tile is still possible, a decode or encode attempt whose device
memory estimate exceeds the free device memory fails before allocating and goes
straight to the retry: on Windows the driver would otherwise place the allocation
in shared system memory, which is slow and can abort the process later. The last
attempt, with the smallest tiles, still tries the allocation.

`--temporal-tiling` remains independent of spatial tiling. The original MiniMax-H3
video VAE uses spatial tiling (256x256 pixels and 25% overlap by default) and its own
temporal windows. With `--vae-tiling`, its overlap follows `--vae-tile-overlap` and
explicit spatial sizes are honored.

With the bundled ggml, CUDA, HIP, MUSA and Vulkan can split and blend spatial
tiles on the GPU during VAE decoding. This applies to AutoEncoderKL (including
SD, SDXL and FLUX), TAESD, TAEHV for Wan and Qwen Image, Mage, Wan (including
Qwen Image), LTX, Hunyuan Video and the original H3 video and image decoders.
The same path runs when a memory retry enables spatial tiling. The decoder
processes one spatial tile at a time and copies the result to the host in the
requested output format.

The GPU workspace includes the latent and an FP32 output buffer. For video,
the original H3 decoder only needs a rolling window. Other video decoders
reserve space for the full output and process temporal chunks in order within
each spatial tile. If the workspace does not fit, the decoder falls back to
host-side tiling with the same tile settings. SeedVR2, Sol-H3, the tiny H3
decoder and VAE encoding still use host-side tiling, as do other backends and
upstream ggml builds.

[Sol-H3-VAE](../models/minimax_h3.md#sol-h3-vae-decoding)
decodes the whole clip by default and supports opt-in spatial and block-aligned
temporal tiling. Tiling may affect output quality.

## Stop runs that can only end badly (`--step-guard`)

The step guard is on by default (`--step-guard on`, generation option `step_guard`) and works in two places.

Before the run starts, it looks at the size. A model learns to compose a scene at the size it is trained for, and
a text to image request far above that size tends to lose the composition (repeated subjects, a scene that drifts
from the prompt) or to come out flat. Such a request is composed at the native size with the same proportions and
brought to the size asked with a second pass (`--hires`, Lanczos, 60% of the steps). The second pass keeps the
subject, the pose and the framing and redraws the details. Its strength is 0.45 up to twice the size; above that,
0.45 lets it redraw too much (on Pony, at 2.8 times, a castle came back with other towers), so the strength is 0.9
divided by the enlargement, never below 0.25. 3840x2160 on SDXL starts from 1344x768 and gets strength 0.32. A
lower `--hires-denoising-strength` keeps the result closer to the first image. The plan applies above 1.5 times the native
pixels (512x512 for SD 1.x, 768x768 for SD 2.x, 1024x1024 for SDXL and SD3, 1328x1328 for Qwen Image) and above
twice 1024x1024 for Flux and Chroma. Other families, image to image, inpainting, edits with reference images,
requests with a control image and requests that already ask for `--hires` are left as asked, and second-pass
options given with the request (`--hires-upscaler`, `--hires-steps`,
`--hires-denoising-strength`) are kept. With `--cfg-scale 1` or less, SD 1.x, SD 2.x, SDXL and SD3 get one
warning, because the guidance they need is then turned off.

During the run, every sampling step is watched:

- A prediction with invalid values (NaN or infinity) stops the run at once, because the image would come out
  black. Common causes are a broken model or LoRA, weights that overflow in fp16, a very high `--cfg-scale`, or
  a `--type` that loses too much precision. A VAE that overflows while decoding is not caught here: decoding
  comes after the last step.
- In a text to image run of 8 steps or more, a prediction that keeps almost no contrast for 3 steps in a row,
  from 40% of the steps on, stops the run, because it would come out as a flat colour. The contrast is the
  standard deviation of the quick `proj` preview, and the limit is 12 levels of 255: on an RTX 3060 with Pony V6
  XL a normal picture kept 28 or more, a white sheet on a white table 19.9, and 3840x2160 generated directly with
  `--cfg-scale 1` at most 8.1. Image to image, inpainting, edits with reference images and video are not judged
  on contrast.
- A step at least three times slower than the median of the earlier ones, and at least 2 s slower, gives one
  warning with the time left: device memory has probably spilled into shared system memory, or another program
  is using the GPU.

A stopped run fails with the error code `SD_ERROR_STEP_GUARD` (`step_guard`) and a message that says what to
change; sd-server answers 422 and does not retry with a lighter profile. `--step-guard warn` only reports: a
request far above the native size runs as asked and the log suggests the options of the plan. `--step-guard off`
leaves every request and every run as upstream does. DGL scripts, which have no such option, get no plan and the
first and the last rule of the run.

## Offload weights to the CPU to save VRAM without reducing generation speed.

Using `--offload-to-cpu` allows you to offload weights to the CPU, saving VRAM without reducing generation speed.

## Use params backend to reduce VRAM or RAM usage.

`--params-backend` controls where model parameters are kept. If it is not set, parameters are kept on the `--backend` device, and weights that do not fit move to RAM, then disk. See [weight residency](backend.md#weight-residency).

Use CPU params to reduce VRAM usage:

```shell
--backend cuda0 --params-backend cpu
```

This keeps model weights in system RAM and moves them to the runtime backend when needed. In the example CLI/server, `--offload-to-cpu` is a compatibility shortcut that prepends `*=cpu` to `--params-backend` before creating the context, so explicit module assignments can still override it:

```shell
--offload-to-cpu --params-backend te=disk
```

Use disk params to reduce both VRAM and RAM usage:

```shell
--backend cuda0 --params-backend disk
```

This reloads parameters from the model file on demand, retains unpinned compute copies while space permits, and releases them under pressure or at module-run completion. It has the lowest source-memory residency, but can be slower because evicted weights must be read again. `disk` is never selected implicitly; set it explicitly when RAM usage matters more than reload cost.

Per-module assignments can target only the largest modules:

```shell
--backend cuda0 --params-backend diffusion=disk,te=cpu,vae=cpu
```

See [backend selection](./backend.md) for full syntax.

## Run models that don't fit in VRAM (automatic segmented execution).

`--offload-to-cpu` keeps the source parameters in system RAM and creates compute-side GPU replicas on demand. Unpinned replicas remain resident for reuse, but automatic graph-cut execution evicts them from the last segment backward when the next weight or compute allocation needs space. Disk-backed parameters follow the same policy without retaining a RAM source copy.

On CUDA and HIP, the runner registers CPU weight buffers for asynchronous
transfer when it needs them. If registration runs out of memory, the runner
unregisters idle weights from lower-priority components and retries. Their
data stays in RAM for reuse. There is no fixed percentage of RAM reserved for
registration. `--max-ram` counts registered and pageable weights alike.

On AMD Vulkan devices, CPU-offloaded weights use pageable system RAM. Other
Vulkan devices try to store offloaded weight blocks in `Vulkan_Host` and fall
back to pageable RAM if pinned memory is unavailable.

Backends with pinned host buffers can upload pageable weights through two
reusable staging slots of up to 64 MiB each per transfer queue. This adds a CPU
copy. The runner queues the current segment's computation before filling the
slots for the next segment. If it cannot allocate staging memory, uploads
from pageable RAM may block.

When a graph has cut markers and its missing weights plus incremental compute workspace exceed the available device headroom, it runs its fixed segment list in order. An existing monolithic workspace can be reused without a new allocation. An explicit `--max-vram` budget includes resident managed weights, compute and cache buffers registered by runners sharing the device, and ggml's idle buffer pool. The current segment's weights are pinned during compute. On devices that support asynchronous transfer, the runner can upload weights for the next segment with parameters while the current segment computes. No opt-in streaming flag is required.

During segmented execution, `Weights ready` shows how far the graph can run
in order with weights already prepared or available for compute. Each graph
starts by counting consecutive ready segments from the beginning. A pending
upload or a read into RAM alone does not count as GPU readiness. `Compute done`
counts segments that have finished executing in this graph.

For disk-backed weights, the runner can read ahead for several segments while
the current segment runs. Reads for later segments stay in RAM until their
segment is next. With pinned host memory and available VRAM, the runner
can overlap that upload with further reads and the current computation.
CPU-offloaded weights can use the same pipeline on first use. The runner can
keep the prefetched host buffer as the RAM copy for later iterations.

Backends with asynchronous transfers, events and pinned host buffers can
also keep an upload as the device copy when the weights use the compute
backend's default device memory. This includes eligible CUDA, HIP, MUSA,
Vulkan and SYCL devices. Actual overlap depends on the transfer queue and
available memory. Weights outside the read budget load on demand.

On a single device, the runner can use spare RAM to prefetch the next
model's weights while the current model runs. This can reduce the wait
between stages. Use `--max-ram` to limit RAM used for weights or
`--disable-prefetch` to turn off all weight prefetching.

When planning a new monolithic workspace allocation, the runner requires an
additional 128 MiB in both available device memory and any explicit managed
budget. New device allocations also leave 512 MiB free for backend scratch
buffers and allocations still in use. Windows CUDA leaves 1 GiB free.
On Linux, Vulkan also leaves 1 GiB free on discrete AMD GPUs with at least
6 GiB of total VRAM. A graph that reuses its resident
weights and workspace still checks the managed budget.

- `--max-vram <GiB>` optionally lowers the live-memory limit. A positive value is a managed per-device budget, `0` uses the device's current free memory without an explicit budget, and a negative value snapshots free memory at startup while reserving that many GiB (`--max-vram -1` reserves about 1 GiB). Driver contexts and unrelated external allocations remain outside the managed budget.
- `--max-ram <GiB>` caps host memory used by managed weight buffers in `sd-cli` and `sd-server`, including DGL runs. Use a nonnegative value. `0` disables the explicit cap. Temporary compute buffers are outside this budget.
- `--disable-prefetch` disables asynchronous weight prefetch while retaining synchronous loading, eviction, and segmented execution.
- `--disable-segmented-compute` forces monolithic graph execution for diagnostics or compatibility, even when the automatic memory check would select segments.

Single-device monolithic execution also reclaims unpinned weight replicas before
loading weights or allocating compute workspace, including graphs without cut
markers and runs with `--disable-segmented-compute`. It still respects the managed
device budget and fails if the graph cannot fit after reclamation.

Segment completion releases active workspace use while retaining the runner's
allocator/scheduler capacity. Compatible gallocr reservations are reused across
graphs; idle workspaces can be reclaimed under pressure and are freed at runner
completion. Cross-graph caches survive individual graphs, but cut buffers do not.

CUDA, HIP, and discrete Vulkan can reuse released device buffers of the same
size. The pool retains up to 4 GiB per device for CUDA and HIP and up to 1 GiB
for Vulkan, subject to the remaining device budget. Under pressure, the runner
trims idle buffers. A prefetch can also reuse an evicted weight buffer
directly when its size and buffer type match. Set
`GGML_CUDA_REUSE_BUFFERS=0` for CUDA or HIP, or `GGML_VK_REUSE_BUFFERS=0` for
Vulkan, to disable the pool. Vulkan also disables the pool when it prefers host
memory. Unified-memory mode disables the pool.

Discrete NVIDIA and non-GCN AMD Vulkan devices use a separate transfer queue by
default when available and graphics queue use is disabled, so weight prefetch can overlap compute. Set
`GGML_VK_ASYNC_USE_TRANSFER_QUEUE=0` to disable it.

On discrete NVIDIA devices, allocation chunks can grow up to 4 GiB, bounded by the device's buffer and allocation
limits, to reduce fragmentation within large graph workspaces. Other devices
retain the 1 GiB default. `GGML_VK_SUBALLOCATION_BLOCK_SIZE` overrides this limit
in bytes on any vendor; for example, `1073741824` selects 1 GiB and `4294967296`
selects 4 GiB, subject to device limits. This is a soft chunk limit, not a reservation
or a change to `--max-vram`: a single oversized tensor or exhausting the allocator's
chunk count can require a larger allocation, which may fail.

The recommended shape for "biggest model my card can host" is:

```shell
sd-cli --diffusion-model flux1-dev.safetensors ... \
       --offload-to-cpu --max-vram -1
```


- `--offload-to-cpu`: params in RAM, staged as needed.
- `--max-vram -1`: reserve about 1 GiB from the startup free-memory snapshot; live free memory can still lower the effective limit for every graph.

Use `--params-backend diffusion=disk` instead when reducing system RAM residency is more important than avoiding repeated model-file reads.

## Keep device memory below a pressure threshold (`--memory-guard`).

`--memory-guard <percent>` (e.g. `--memory-guard 90`) makes capacity management
act before allocations approach device limits instead of only when a graph no
longer fits. For every managed device, usage is measured against the
device-reported memory and, when set, the `--max-vram` budget — whichever is
more pressed:

- At or above the threshold, capacity checks evict unpinned weight replicas
  (later segments first, then least recently used) until usage drops below the
  threshold, and asynchronous next-segment prefetch is suspended until pressure
  recovers.
- At 5 points above the threshold the same reduction runs and is reported as
  critical pressure.
- The target is best effort: a graph that still fits is never failed just
  because the threshold cannot be reached, and a warning is logged once per
  device instead.

The guard covers memory managed by the runners (weights, compute workspaces,
caches). Driver contexts and allocations made outside the managed runners stay
invisible to it, so it is not a hard physical cap. On Vulkan the reported heap
usage can lag the frees of the last submissions; meanwhile the guard counts the
weights just freed as free, the same way the capacity check does, so it neither
stops early nor evicts more than the threshold needs. On backends that do not
report device memory the guard only tracks the managed `--max-vram` budget.
`0` (the default) disables the guard.

On CPU backends the guard measures system RAM instead: used memory (total minus
the memory available without swapping, plus the allocation a graph is about to
make) against total physical memory. Under pressure it releases unpinned weights
that can be re-read from disk (`--params-backend disk`); weights that live only
in RAM cannot be released, so the guard logs a warning once and the run
continues. RAM is shared with other programs, so the percentage covers the whole
machine, not only this process. The guard never fails a graph on the CPU, and it
does nothing on platforms that cannot report available memory.

Weights that stream from disk are counted before they are loaded, so on the CPU
the guard sees what a graph is about to need and not only what is resident. When
that total would pass the threshold, a graph that has graph cuts runs in segments,
as it does on a GPU: each segment reads its weights, computes, and lets them go
before the next one starts, which keeps the peak well below the whole model. This
only applies when some weights can be released (`--params-backend disk`); if
every weight is resident in RAM, splitting the graph would not lower the peak and
the graph runs in one piece. `--disable-segmented-compute` turns segmentation off.

On a machine without a GPU, weights stay in RAM while it has room and are read
again from the model file otherwise (see
[weight residency](./backend.md#weight-residency)); the guard comes from
`--memory-guard` or from a profile (see below).
On Linux, available memory comes from `/proc/meminfo`, which does not reflect the
limit of a container's memory cgroup; inside a container with such a limit, pass
`--memory-guard` and `--params-backend disk` explicitly and leave headroom.

## Stay out of shared memory (`--shared-memory`)

Some drivers never refuse an allocation that a graphics card has no room for. On Windows the drivers of CUDA (NVIDIA's,
from version 536.40) and Vulkan can put the rest in shared system memory, the RAM of the computer, reached across the
PCIe bus. The run goes on, but every step is much slower, and a later allocation there can end the process.

Before each allocation the engine knows how much the next step needs, its weights included. When the card has no room
for it even after every weight the step does not need has left, `--shared-memory` (context option `shared_memory`)
says what to do:

| Value | What happens |
| --- | --- |
| `auto` (default) | stop on Windows with CUDA and Vulkan; elsewhere let the driver decide |
| `stop` | stop on every graphics card, on any system |
| `allow` | go on, and let the driver use shared memory |

A model larger than the card is no reason to stop: its weights still load in pieces, and the stop comes only when one
piece and its buffers do not fit together. Neither is the margin the engine likes to keep free: a step that fits
without it stays in the memory of the card, and runs. The CPU and integrated GPUs, whose memory is the system RAM, are
never stopped.

Before that point the engine takes the lighter ways by itself, on every system and with every value of the option: the
two guidance branches of a [batched step](#run-conditional-and-unconditional-cfg-in-one-batched-unet-forward) one after
the other, a VAE in smaller tiles, a LoRA merged in smaller groups.

A stopped run has allocated nothing in shared memory. It fails with the error code `SD_ERROR_SHARED_MEMORY`
(`shared_memory`) and a message with all the figures:

```
stopped before using shared system memory: not enough free memory on CUDA0 (NVIDIA GeForce RTX 3060 Laptop GPU)
- asked by: unet (diffusion model), 5.00 GiB: 4.50 GiB of compute buffers and 512 MiB of weights
- free on the card: 3.00 GiB of 6.00 GiB; this engine holds 1.00 GiB, other programs and the driver 2.00 GiB
- why it stopped: the driver would put the missing 2.00 GiB in shared system memory, the RAM of the computer; every step would be much slower, and a later allocation there can end the process
- already tried: one guidance branch at a time; every weight this step does not need was moved off the card
- to go on: a picture (or an enlargement) with up to about 74% of this width and height should fit; closing the other programs that use the GPU may be enough; --shared-memory allow accepts the slowdown
```

The size is an estimate on the safe side, because the buffers grow at least as fast as the area of the picture. A text
encoder or a VAE that does not fit is offered `--clip-on-cpu` or `--vae-on-cpu` instead.

`sd-server` answers a stopped request at once, with `503` and the message above, and keeps its model and its profile: a
lighter profile would not make the step smaller, and the CPU would take hours.

## Pick a resource profile (`--profile`).

`--profile` sets, in one option, the settings that trade speed for a smaller
memory footprint:

| Profile | What it sets |
|---|---|
| `max` | nothing; the defaults of the engine |
| `balanced` | `--memory-guard 90` |
| `lite` | `--memory-guard 85`, `--vae-tiling`, `--batched-cfg off`, and `--multi-gpu on` when `--multi-gpu` is not set or is `auto` (an explicit `off` is kept; with one GPU it changes nothing) |
| `auto` | one of the three above, chosen from the machine (below) |
| `calibrate` | the profile that runs fastest on this machine within the memory limit, measured on the request itself ([below](#measure-instead-of-estimate---profile-calibrate)) |

An option given on the command line always wins over the profile: with
`--profile lite --memory-guard 70` the guard is 70, and `--memory-guard 0` keeps
it off. A profile does not set `--params-backend` or `--backend`, so `--auto-fit`
still decides where the weights live. It does not change the size, the steps or
the sampler of an image; it only changes where the memory goes, and with it the
speed (the tiled VAE is slower, unbatched CFG needs two forwards per step). None
of the profiles you can choose hands compute to the CPU: the GPUs keep all of it.
Before this change `lite` also put the text encoder on the CPU; if you want that,
ask for it with `--clip-on-cpu` or `--backend te=cpu`.

`auto` adds up the size of the model files and a working-memory reserve (1 GiB
plus a fifth of the weights) and compares it with the memory where the compute
happens: the free memory of the discrete GPU with the most, or the available RAM
without one. With several discrete GPUs of the same backend it counts their free
memory together (less 2 GiB of working memory for each GPU after the first), because
`--auto-fit` can spread a model over them (see `--multi-gpu` in
[backend.md](./backend.md#several-gpus---multi-gpu-autoonoff)); `--multi-gpu off`, an
explicit `--backend` or `--params-backend`, or `--auto-fit off` keep the count to one
GPU. `max` when it fits with a quarter to spare, `balanced` when it fits,
`lite` when it does not and the weights will have to be streamed. The decision and
the figures are logged, for example:

```
[INFO ] profile auto -> lite (model 6.9 GiB + 2.4 GiB working memory, RAM available 5.0 GiB, GPU free 5.5 GiB: does not fit, weights will be streamed)
[INFO ] profile auto -> balanced (model 14.0 GiB + 3.8 GiB working memory, RAM available 8.0 GiB, GPU free 22.0 GiB over 2 GPUs: fits with little margin)
```

With no GPU the line says `no GPU memory reported` and the available RAM decides.

The estimate comes from the file sizes (it does not read the models) and does not
account for `--type` conversions at load time. When the sizes or the memory are
unknown, `auto` leaves the defaults alone. The thresholds are heuristics.

### Measure instead of estimate (`--profile calibrate`)

`auto` estimates from the file sizes. `calibrate` measures: before the run, it
runs the request itself for a few steps with each profile that suits the machine,
and keeps the fastest one whose memory peak stays under the limit. The limit is
`--memory-guard` when it is given and 90% otherwise, for the memory of each
discrete GPU and for the RAM. The peaks are read ten times a second during each
trial and include the memory of the other programs, so a calibration made while
another application is open leaves room for it.

The profiles tried follow the same estimate as `auto`:

| Estimate | Profiles tried |
|---|---|
| fits with a quarter to spare | `max` |
| fits on the GPU with little margin | `balanced`, `lite` |
| too big for the GPU, fits in RAM | `balanced`, `lite`, `lite+offload` (`lite` with the weights waiting in RAM, `--offload-to-cpu`), `lite-hybrid` |
| too big for the GPU and the RAM | `lite`, `lite+offload`, `lite-hybrid`, `lite-disk` |
| no GPU | `max`; or `balanced` and `lite`; or `lite` and `lite-disk` |

When none of them stays under the limit (or they run out of memory), the lighter
levels of the [server ladder](#more-levels-for-the-server) are tried one at a time
down to `lite-cpu`, at most six trials in all; without a GPU the ladder stops at
`lite-disk`. If none stays under the limit even then, the fastest of those whose peak
is within 2 points of the lowest is kept: so small a difference can come from the
other programs alone. Options given on the command line win, as with every profile,
and a profile they make identical to one already tried is skipped.

A trial is the request as given (the same size, frames, images and LoRAs) with one
image and at most 4 steps; a request of 4 steps or fewer runs whole. The model files
are read once beforehand when they fit in half of the available RAM, so that every
trial finds them in the cache of the system and none is slowed by the disk alone.
The time of the whole request is the time of the trial plus the missing steps at the
median pace of the trial, leaving out the first step of each pass, which pays for
the warm-up; a profile up to 3% slower wins when its memory peak is lower. A trial
is stopped as soon as it is bound to take longer than the whole request takes with
the fastest profile so far, since it can no longer win: when its time, plus the steps
it still has to run at the pace of its steps so far, passes that. After the first step
of a pass, which pays for the warm-up, the steps still to run count at half its time.
A failure that no profile gets around
(a model file that cannot be read, an invalid option) ends the calibration with that
error.

The log shows every trial and the choice. With the synthetic SD 1.5 of the tests on
a 2-core CPU, 64x64 and 20 steps:

```
calibration: reading the model files once (2.0 GiB), so that every trial finds them in the cache of the system
calibration: trial 1, profile max, 4 steps
  max              10.2 s for 4 steps, 1.58 s a step, RAM 29% -> about 36 s for 20 steps
calibration: max, the fastest profile that stays under 90% of the memory
```

(the run itself then took 36.4 s). The measurements are saved in `calibration.json`
in the cache folder of the user (`%LOCALAPPDATA%\stable-diffusion.cpp` on Windows,
`~/Library/Caches/stable-diffusion.cpp` on macOS, `$XDG_CACHE_HOME/stable-diffusion.cpp`
or `~/.cache/stable-diffusion.cpp` elsewhere), or in the file given with
`--calibration-file`. The next run uses them without trials as long as the build of
the engine, the devices and their total memory, the total RAM, the model files (path,
size and modification time), the shape of the request (mode, size, frames, images,
LoRAs, guidance) and the context options stay the same. The number of steps is not
part of that: the choice is made again from the saved figures, so the same
measurements serve a request of 20 steps and one of 30. `--memory-guard`, which also
sets the limit, is a context option, so another value runs the trials again.
`--recalibrate` measures again; it is worth doing after closing or opening an
application that holds much memory. When a run of `sd-cli` that followed a calibration runs out of memory, or a
backend fails, the measurements of that request are forgotten and the next run
measures again. The file keeps the 32 most recent requests.

`sd-cli` calibrates `img_gen` and `vid_gen` runs; in the other modes `calibrate` acts
as `auto`. `sd-server` calibrates at start on its default request: the generation
options of its command line (`-W`, `-H`, `--steps`, ...) with the defaults of the model
for the rest. The chosen profile becomes the top of the ladder below, so a request much
larger than the default one relies on the server stepping down; `GET /sdcpp/v1/health`
reports it as `base_profile` (a `+offload` profile shows as its level). Without a
model given at start there is nothing to measure and the server starts with the
defaults of the engine.

A calibration costs a few short runs, each loading the model: on a machine where the
model does not fit, about four trials.

On a laptop with an RTX 3060 of 6 GB and 16 GB of RAM, more than half of it held by
other programs, an SDXL checkpoint of 6.5 GiB at 1024x1024 and 25 steps:

```
  lite             51.3 s for 4 steps, 11.76 s a step, GPU 84%, RAM 95% -> about 298 s for 25 steps
  lite+offload     35.7 s for 4 steps, 6.45 s a step, GPU 83%, RAM 95% -> about 171 s for 25 steps
  lite-hybrid      46.0 s for 4 steps, 9.38 s a step, GPU 82%, RAM 95% -> about 243 s for 25 steps
  lite-disk        44.1 s for 4 steps, 9.42 s a step, GPU 81%, RAM 94% -> about 242 s for 25 steps
  lite-cpu       stopped after 192.5 s, longer than the whole request takes with the fastest profile
calibration: lite-disk, the one with the lowest memory peak: no profile stayed under 90% of the memory
```

Every profile took the RAM over 90%, and that build kept the lowest peak: the run with
`lite-disk` then took 216.8 s, against 283.5 s with `lite`, the choice of `auto`. The
run that measured took 615 s, trials included. With the rules described above, the same
measurements give `lite+offload`, about 171 s, whose peak is less than one point
higher, and `lite-cpu` stops about a minute earlier, at about 130 s instead of 192.5 s.

On Windows, `scripts/prova_calibrazione.ps1` (also in the CUDA + Vulkan zip of the
releases) runs one request with `auto`, with `calibrate --recalibrate` and with the
saved measurements, and writes the times, the GPU memory read by `nvidia-smi`, the
choices and the estimate next to the real time into one `riepilogo.txt`. Its messages
are in Italian.

### More levels for the server

`sd-server` can go beyond `lite` on its own. When a request runs out of memory, it
loads the model again with the next lighter profile and runs the request again:

| Level | What it sets |
|---|---|
| `lite-disk` | `--params-backend disk` (weights are streamed from the file instead of kept in memory); `--eager-load` is switched off |
| `lite-hybrid` | the text encoder on the CPU (`--clip-on-cpu`); only when the machine has another device |
| `lite-cpu` | everything on the CPU (`--backend cpu`); only when the machine has another device |

These are not values of `--profile`. Up to `lite-disk` all the compute stays on the
GPUs, so a model that is short of memory gets slower but is not handed to the CPU;
the CPU takes work only from `lite-hybrid` on, and all of it only at `lite-cpu`.
The server climbs back one level at a time after `--degradation-cooldown` seconds;
every climb loads the model once, which takes long on a large model. If that cost is
not worth it, start the server on the lighter profile with `--profile lite` and
`--degradation-cooldown 0`, or use `--disable-degradation` to get the error at once.

A device that fails is not a memory problem, so it does not walk down this ladder.
The server tries the same device once more, then every other GPU the engine lists
(graphics cards first, a card through its vendor's backend before the same card
through Vulkan, integrated GPUs last) and takes the CPU only when none is left. While
a GPU is left to try it also stops the engine from falling back to the CPU by itself,
which would hide the failure behind a slow run. `GET /sdcpp/v1/health` shows the
`device`, the `cpu_modules` and the `fallback_devices`, and the log says every move.
See [Failures and recovery](../examples/server/api.md#failures-and-recovery).

## Use quantization to reduce memory usage.

[quantization](./quantization_and_gguf.md)
