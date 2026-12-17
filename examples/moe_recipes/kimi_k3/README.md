# Kimi-K3 Blackwell recipes

These decoder-only recipes use `pretrain_hybrid.py`. The full model has 93 decoder
blocks (69 KDA and 24 MLA) and one additional MLA/MoE multi-token prediction (MTP)
depth. The 9-block proxy has seven KDA blocks, two MLA blocks and one MTP depth.
Both use the full widths, 96 attention heads and 896 routed experts with top-16 routing.

## GTP on 256 GB300 GPUs

At 1M context, the full Kimi-K3 model achieves **894.7 TFLOP/s/GPU** with
generalized tensor parallelism (GTP) on 256 GB300 GPUs. All three GTP recipes
use 64 dense weight shards, four expert weight shards and EP64. Each
context-parallel rank processes 8,192 tokens per microbatch. Two accumulated
microbatches give 4,194,304 input tokens per optimizer step.

| Packed THD length | Effective CP | MLA communication | Global batch size |
|---|---:|---|---:|
| [64K](gb300/mxfp8_THD64K_256GPU_GTP64EP64CP8_muon.yaml) | 8 | A2A8 | 64 |
| [256K](gb300/mxfp8_THD256K_256GPU_GTP64EP64CP32_muon.yaml) | 32 | A2A32 | 16 |
| [1M](gb300/mxfp8_THD1M_256GPU_GTP64EP64CP128_muon.yaml) | 128 | A2A32 + P2P4 | 4 |

Set `RECIPE` to the YAML path and launch `pretrain_hybrid.py`. [Launch instructions](#prepare-the-launch)

## Full-model throughput on GB300

| Packed THD length | GPUs | TP/PP/EP/CP | GBS | Median step | Median TFLOP/s/GPU |
|---|---:|---|---:|---:|---:|
| [1M GTP](gb300/mxfp8_THD1M_256GPU_GTP64EP64CP128_muon.yaml) | 256 | 1/1/64/128 | 4 | 55.9167 s | **894.7** |
| [64K PP4](gb300/mxfp8_THD64K_256GPU_TP1PP4EP64CP8_muon.yaml) | 256 | 1/4/64/8 | 256 | 58.8662 s | 877.9 |
| [256K PP4](gb300/mxfp8_THD256K_256GPU_TP1PP4EP64CP32_muon.yaml) | 256 | 1/4/64/32 | 64 | 94.5596 s | 860.5 |
| [1M PP4](gb300/mxfp8_THD1M_512GPU_TP4PP4EP64CP32_muon.yaml) | 512 | 4/4/64/32 | 32 | — | — |

The 1M GTP benchmark uses cuDNN KDA, FlashAttention-4 MLA and one MTP depth.
Step time and throughput are separate medians over optimizer steps 6–20. The
benchmark launcher uses NUMA-local host memory, early copies of optimizer
master weights to the host, deferred NaN/Inf checks and a HybridEP JIT patch.

The 64K and 256K PP4 medians cover optimizer steps 6–50. Each mock document
fills one packed sequence. Both recipes process 16,777,216 tokens per step
and 8,192 tokens per CP rank. Peak allocated device memory is 219.9 GiB at
64K and 220.0 GiB at 256K. A dash denotes an unmeasured configuration.

## 9-block proxy

| Recipe | GPUs | TP/PP/EP/CP | GBS | Data | Median step | Median TFLOP/s/GPU |
|---|---:|---|---:|---|---:|---:|
| [64K benchmark (GB300, MoK)](../kimi_k3_proxy_9layer/gb300/mxfp8_THD64K_64GPU_TP1PP1EP64CP8_muon.yaml) | 64 | 1/1/64/8 | 256 | Packed 32K–64K mock | 20.7224 s | 775.1 |
| [512K benchmark](../kimi_k3_proxy_9layer/gb300/mxfp8_THD512K_64GPU_TP4PP1EP64CP16_muon.yaml) | 64 | 4/1/64/16 | 32 | Fixed-length mock | — | — |
| [64K continuation](../kimi_k3_proxy_9layer/gb300/mxfp8_THD64K_64GPU_TP4PP1EP64CP2_muon.yaml) | 64 | 4/1/64/2 | 256 | LongAlign-10k | — | — |

The 64K proxy medians cover unprofiled steps 4–20.

### TE EP overlap on GB200 NVL72 and B200 HGX (9-block proxy)

The Transformer Engine EP overlap backend (`moe_megakernel_backend: te` with
`moe_flex_dispatcher_backend: ncclep`) overlaps BF16 routed-expert dispatch and
combine with MXFP8 grouped GEMM computation across both single-domain NVL72 and
multi-domain InfiniBand topologies. All recipes below preserve the reference
BF16/BF16 communication dtype, non-interleaved `gate_then_up` SiTU-GLU layout,
split expert weights (`moe_single_grouped_weight: false`), and Muon optimizer.

| Recipe | System & topology | GPUs | TP/PP/EP/CP | MoE activation | Median step | Median TFLOP/s/GPU | vs. baseline | Peak alloc / dev mem |
|---|---|---:|---|---|---:|---:|---|---:|
| [GB200 EP64](../kimi_k3_proxy_9layer/gb200/mxfp8_THD64K_64GPU_TP1PP1EP64CP8_muon_ep_overlap.yaml) | GB200 NVL72 (16N×4, 1 NVL72) | 64 | 1/1/64/8 | Recompute | **20.4103 s** | **787.3** | **−11.81%** *(vs. GB200 MoK 23.1428 s)* | 95.9 / 115.4 GiB |
| [GB200 EP128](../kimi_k3_proxy_9layer/gb200/mxfp8_THD64K_128GPU_TP1PP1EP128CP8_muon_ep_overlap.yaml) | GB200 NVL72 (32N×4, 2× NVL72) | 128 | 1/1/128/8 | Recompute | **11.2666 s** | **701.7** | **−15.75%** *(vs. `ncclep`+op fuser 13.3735 s)* | 82.7 / 111.7 GiB |
| [GB200 EP128 + offload](../kimi_k3_proxy_9layer/gb200/mxfp8_THD64K_128GPU_TP1PP1EP128CP8_muon_ep_overlap_offload.yaml) | GB200 NVL72 (32N×4, 2× NVL72) | 128 | 1/1/128/8 | `fused_moe_op` offload | **10.8250 s** | **716.2** | **−19.06%** *(vs. `ncclep`+op fuser 13.3735 s)* | 88.8 / 132.4 GiB |
| [B200 EP64](../kimi_k3_proxy_9layer/b200/mxfp8_THD64K_64GPU_TP1PP1EP64CP8_muon_ep_overlap.yaml) | B200 HGX (8N×8, 400G IB) | 64 | 1/1/64/8 | Recompute | **32.1416 s** | **498.8** | **−8.18%** *(vs. `ncclep`+op fuser 35.0060 s)* | 95.9 / 119.5 GiB |
| [B200 EP32+PP2](../kimi_k3_proxy_9layer/b200/mxfp8_THD64K_64GPU_TP1PP2EP32CP8_muon_ep_overlap.yaml) | B200 HGX (8N×8, 1-pod 400G IB) | 64 | 1/2/32/8 | Recompute | **28.5013–28.6328 s** | **548.9–551.1** | **−18.21% to −18.58%** *(vs. EP64 baseline)* | S0 76.4–80.1 / S1 67.8 GiB |

- GB200 medians cover unprofiled steps 4–20; B200 medians cover unprofiled steps
  4–12. All runs converge to matching `lm loss` and `mtp_1 loss` with
  `fusion_skipped=0`.
- On B200 HGX, enabling shared-expert side-stream overlap
  (`TE_MOE_SE_OVERLAP=combine`, `TE_MOE_SE_BWD=dgrad`) hides shared-expert GEMMs
  under cross-node IB combine/dgrad; balancing the 9-block + MTP proxy across
  two pipeline stages (`K-KEKE+EKEKE|KE+EKE/+E`) halves cross-node EP traffic.
- On GB200 NVL72, single-domain EP64 keeps `TE_MOE_SE_OVERLAP=serial` to avoid
  SM contention with fast NVLink combine; cross-domain EP128 spans two 16-node
  NVL72 domains (`--segment=16`, auto-detected `LSA=64`, `rdma_team_size=2`)
  with `NVTE_EP_OVERLAP_COMBINE_CHUNK_COLS=1792`. Removing `moe` from
  `recompute_modules` and adding `fused_moe_op` to `offload_modules` leverages
  NVLink-C2C to eliminate MoE recomputation for an additional 3.92% speedup at
  +6.15 GiB peak allocated memory.
- **Container & CPython 3.12 datastack cache**: Build the NGC 26.11 image for
  either ARM64 (GB200) or x86_64 (B200) using
  [`Dockerfile.ep_overlap`](Dockerfile.ep_overlap) (`TransformerEngine@1e70b9c6`,
  `cudnn-frontend@9a5b94f37`, `nccl-extensions@9199e0c`). The image also builds
  `/opt/lib/libpychunk.so` from [`tools/pychunk.c`](tools/pychunk.c), a
  caller-filtered 2-slot TLS hysteresis cache for CPython 3.12's 16 KB
  datastack chunks (`mmap`/`munmap` from `python`/`libpython` only) that avoids
  `mmap_lock` / TLB-shootdown host stalls during forward passes without
  modifying training code. Do **not** set `CUDA_DEVICE_MAX_CONNECTIONS=1` on
  Blackwell.

```bash
# Build from the Megatron-LM repository root (use linux/amd64 on B200 HGX).
docker build --platform=linux/arm64 \
    -f examples/moe_recipes/kimi_k3/Dockerfile.ep_overlap \
    -t megatron-kimi-k3:blackwell-ep-overlap .
```

## Runtime configuration

- KDA uses `kda_backend: cudnn`, `linear_cp_mode: chunkwise` and contiguous
  packed THD shards. FLA remains the implementation of attention residuals,
  including their fused output RMSNorm.
- Dense MLA exchanges latent KV with FlashAttention-4. At TP1 the 64K PP4 recipe
  uses all-to-all over eight ranks. The 256K PP4 recipe adds a four-way ring
  (`a2a+p2p` with group sizes `[8, 4]`). Both use MBS1, ETP1 and four
  pipeline stages with 24/24/24/21 decoder blocks. MTP runs on the last stage.
- The PP4 benchmarks use forced balanced expert routing, MXFP8 parameter
  gather, per-head Muon, the MoK routed-expert megakernel with native shared
  experts, selective recomputation of GDN/MoE/MLP, and chunked optimizer-state
  offload. The 64K and 256K PP4 recipes fuse the elementwise MLA output gate
  and offload core attention and the attention projection.
- The PP4 recipes set `NCCL_BUFFSIZE=2097152` and the proxies use `1048576`.
  Both use `NCCL_LL128_BUFFSIZE=1048576` and `NCCL_PROTO=^LL128`. Launch
  from the repository root so the shared communicator config resolves.
  The `tp_dp_cp` group uses `max_ctas: 16`. [Communicator configuration](nccl/tp_dp_cp_max_ctas16.yaml)

## Build the container

Build the shared KDA/MLA environment on an ARM64 builder. The benchmark image
has manifest digest
`sha256:5991a37ee5019e514c064e01bb69d49bcc796e8eaed2d513688e3f22b2ff66ea`.
The public build pins its dependencies in the [Dockerfile](Dockerfile).

```bash
# Run from the Megatron-LM repository root.
docker build --platform=linux/arm64 \
    -f examples/moe_recipes/kimi_k3/Dockerfile -t megatron-kimi-k3:blackwell .
```

The public build uses the following fixed components:

| Component | Version / revision |
|---|---|
| NVIDIA PyTorch base | `nvcr.io/nvidia/pytorch:26.04-py3` |
| NCCL runtime and headers | `2.32.3-1+cuda13.4` (CUDA toolkit and PyTorch unchanged) |
| TransformerEngine | `0a2ebe942b9f6a66aa0292502966e73114a7b912` |
| cuDNN frontend | `1.33.0` (CPython 3.12 ARM64 wheel, SHA-256 `5ab2417b891b126d7cfdb11066a65a791a715bfbe53113502ecfdf0de1216abe`) |
| Flash Linear Attention / fla-core | `0.5.2` |
| FlashAttention-4 | `4.0.0b11` (required by the MLA latent CP split forward/backward API) |
| Quack kernels | `0.4.1` |
| Transformers | `5.16.1` |
| NVIDIA Resiliency Extension | `0.6.0` |
| Emerging-Optimizers | `a44d1f83a4950b445f2a77ca71177c5f033d45d5` |
| causal-conv1d | `4f6ae4e26ae5fe8af9372f8d312ab25cc4595223` (1.6.2.post1) |
| HybridEP | `10d4dd7377d5bce900fbb4b80cce863764892b95` (hybrid-ep branch) |
| Mixture-of-Kittens (MoK) | `d59188aab3c9d5f92dd197d9997226ba3a43c701` (ThunderKittens 1c3920d9 with the MXFP8 MN-major patch; built for sm_100a and sm_103a) |
| CUTLASS DSL | `4.8.1` (CUDA 13) |
| Apache TVM FFI | `0.1.11` |

The measured environment preserves the FA4 split forward/backward API and
applies two DSL 4.8 adaptations to FA4 and Quack: `ThrMma` and `ThrCopy`
move to `cutlass.cute`, and register allocation uses `cute.make_rmem_tensor`.
The frontend wheel supplies the KDA summaries and FROST state-chain routines.

The Dockerfile pins the NCCL runtime and development packages together and
checks the loaded library with `ncclGetVersion`. HybridEP is pinned to
`10d4dd7` for its pinned-host token-count lifetime handling. The public build
sets `HYBRID_EP_MULTINODE=0`. Place each EP64 group within one NVLink domain.

All recipes enable `gdn_pre_gated_delta_rule_fusion`, which requires the
C++ convolution backward from causal-conv1d. The Dockerfile builds it from
the pinned source revision against the NGC CUDA/PyTorch installation.
TE targets SM100a and SM103a; its optional NCCL EP extension stays disabled
because these recipes use HybridEP.

A `/opt/venv` environment inherits NGC's system packages and installs recipe
dependencies locally. The venv is first on `PATH`; `pip check` remains a
build requirement, and the build includes `pytest` for NGC's triton-kernels.
Run with the image's default Python environment.

The Dockerfile removes the build-time rdma-core RUNPATH from the HybridEP
extension. This lets the NCCL network plugin use the system RDMA libraries
for communication across NVLink domains.

## Prepare the launch

The YAML has the recipe schema `DEPENDENCIES` / `ENV_VARS` / `ARGS`; it is
not the training entry point's `--yaml-cfg` schema. Export `ENV_VARS` and
translate `ARGS` into command-line flags. Lists become multiple arguments;
`true` becomes a flag; `false` and `null` are omitted. A JSON-valued mapping is encoded as one argument.

The following example renders the selected recipe from the repository root
inside the container. It requires Python and PyYAML. Set `OUTPUT_PATH` to a
writable, container-visible directory. The GTP recipes load the Hugging Face
tokenizer `moonshotai/Kimi-K3` even with mock data. Make the tokenizer available
on every node. The PP4 and proxy benchmarks use `NullTokenizer`. The
separate TP4/CP2 64K continuation example uses LongAlign-10k and
`SFTTokenizer`, with a training-only split and a cache under
`${OUTPUT_PATH}/data_cache/longalign_10k`. For a continuation
check, supply a matching checkpoint with `--load CHECKPOINT --finetune`.
For recipes with MTP enabled, loading a checkpoint without MTP weights requires
removing `mtp_num_layers` and the trailing MTP segment from `hybrid_layer_pattern`
before rendering the launcher.

```bash
export RECIPE="${RECIPE:-examples/moe_recipes/kimi_k3_proxy_9layer/gb300/mxfp8_THD64K_64GPU_TP1PP1EP64CP8_muon.yaml}"
: "${OUTPUT_PATH:?Set OUTPUT_PATH to the run output directory}"
export OUTPUT_PATH
python - <<'PYTHON' > run-kimi-k3.sh
import json
import os
import shlex
import yaml

with open(os.environ["RECIPE"]) as stream:
    recipe = yaml.safe_load(stream)
print("#!/usr/bin/env bash\nset -euo pipefail")
for key, value in recipe["ENV_VARS"].items():
    print(f"export {key}={shlex.quote(str(value))}")
args = []
for key, value in recipe["ARGS"].items():
    if value is None or value is False:
        continue
    args.append("--" + key.replace("_", "-"))
    if isinstance(value, dict):
        args.append(json.dumps(value, separators=(",", ":")))
    elif value is not True:
        values = value if isinstance(value, list) else [value]
        args.extend(os.path.expandvars(str(item)) for item in values)
launcher = (
    'exec python -m torch.distributed.run --nnodes="${NNODES:?}" '
    '--nproc-per-node="${GPUS_PER_NODE:-4}" --node-rank="${NODE_RANK:?}" '
    '--master-addr="${MASTER_ADDR:?}" --master-port="${MASTER_PORT:-29500}" '
    'pretrain_hybrid.py '
)
print(launcher + shlex.join(args) + ' "$@"')
PYTHON
```

The launcher uses `python -m torch.distributed.run` to keep the worker
processes in the image's default Python environment.

Launch `bash run-kimi-k3.sh` once per node through your scheduler, with the
checkout and output directory mounted at the same paths on every node.
Provide `NNODES`, `GPUS_PER_NODE`, `NODE_RANK`, `MASTER_ADDR` and
`MASTER_PORT` from the allocation. With four GPUs per node, use 64 nodes for the
GTP recipes and the full 64K and 256K PP4 recipes, 128 nodes for 1M PP4, and
16 nodes for the proxy. For GTP, place each consecutive group of 16 node ranks
(64 GPUs) in one NVLink domain so each HybridEP group stays within that domain.
Use the same recipe, image and rendezvous address on all nodes, with a unique
`NODE_RANK` per node.

`DYNAMO_CACHE_SIZE_LIMIT=64` accommodates the different depth-source counts
in the compiled AttnRes path.
