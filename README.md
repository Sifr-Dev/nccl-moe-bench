# nccl-moe-bench

Benchmarks for multi-GPU NCCL collectives, sparse MoE all-to-all token dispatch/combine, and single-GPU compute/communication overlap, with roofline accounting against theoretical hardware peaks.

[![CI](https://github.com/Sifr-Dev/nccl-moe-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/Sifr-Dev/nccl-moe-bench/actions/workflows/ci.yml)

Every number in this README comes from a committed results file under `results/` produced by the commands shown below. No synthetic numbers.

## What is measured

1. **NCCL collectives (`collectives.py`)**: `AllReduce`, `AllGather`, and `ReduceScatter` for 1 MiB to 512 MiB per-rank payloads in `float16` and `float32`. Uses `torch.distributed` with the NCCL backend, CUDA-event timing, warmup iterations, and per-rank time gathering. Reports algorithm bandwidth (payload / time) and ring bus bandwidth accounting (`busbw`), plus percent of theoretical peak.
2. **MoE all-to-all dispatch/combine (`moe.py`)**: top-k gating, global expert capacity with drop accounting, destination-major permutation, variable-split `dist.all_to_all_single` for token dispatch, local expert MLP compute, reverse all-to-all combine, and weighted scatter-add back to token order. Reports dispatch/combine link GB/s, dropped fraction, pre/post-capacity load balance factor, and tokens/s.
3. **Single-GPU compute/communication overlap (`overlap.py`)**: a GEMM workload overlapped with a device-to-device copy (D2D, device memory ceiling) and with a pinned host-to-device transfer (H2D, PCIe ceiling) using separate CUDA streams. Reports serial time, overlapped time, speedup, and overlap efficiency.
4. **Triton elementwise kernel (`overlap.py`)**: fused SiLU-multiply kernel over 16M float16 elements with correctness check against PyTorch, reported in effective GB/s and percent of device memory peak.
5. **Roofline analysis (`roofline.py`)**: theoretical ceilings and efficiency formulas.

## Repository layout

```
nccl_moe_bench/
  collectives.py   NCCL collective benchmark loop
  moe.py           Distributed MoE all-to-all dispatch/combine benchmark
  overlap.py       CUDA-stream overlap and Triton kernel benchmarks
  routing.py       Top-k routing, capacity, permutation, combine helpers
  roofline.py      PCIe / memory peak formulas, busbw, overlap efficiency
  schema.py        Result JSON schema validation
  env.py           Hardware and software metadata collection
  run_all.py       CLI entrypoint (local and 2x T4 modes)
tests/             CPU unit tests (run in GitHub Actions)
results/           Committed result JSON files (RTX 4060 and 2x T4)
scripts/           Kaggle 2x T4 runner
```

## Reproduce

Local single GPU (RTX 4060 Laptop, sm_89, CUDA 13.2, PyTorch 2.16.0+cu132):

```bash
python -m nccl_moe_bench.run_all --mode local --out results/rtx4060_local.json
```

Multi-GPU 2x Tesla T4 (Kaggle, sm_75, NCCL, 32 GB total VRAM):

```bash
python -m nccl_moe_bench.run_all --mode kaggle --world-size 2 \
  --sizes-mb 1,2,4,8,16,32,64,128,256,512 --dtypes float16,float32 \
  --expert-counts 4,8 --tokens-per-rank 1024,4096,16384 \
  --hidden-dim 2048 --top-k 2 --capacity-factor 1.25 \
  --out results/kaggle_2xt4.json
```

Run the CPU unit tests:

```bash
python -m pytest -q
```

## Results

### Single GPU: NVIDIA GeForce RTX 4060 Laptop (sm_89)

Run metadata: 8 GB GDDR6, 128-bit bus at 8.001 GHz memory clock (256.03 GB/s theoretical peak), PCIe Gen4 x8 (15.75 GB/s one-way theoretical peak), driver 620.73.04, PyTorch 2.16.0+cu132, CUDA 13.2, Triton 3.9.0. Source: `results/rtx4060_local.json`.

| Measurement | Value | Ceiling or note |
|---|---:|---|
| Device memory copy (read+write) | 214.91 GB/s | 83.9% of 256.03 GB/s peak |
| Triton fused SiLU-mul (float16, 16M elements) | 0.438 ms, 230.0 GB/s | 89.8% of peak, max abs diff 0.0039 vs PyTorch |
| Compute-only GEMM baseline | 5.275 ms | used for both overlap experiments |
| D2D overlap (GEMM + 603 MB copy) | compute 5.275 ms, comm 5.594 ms, serial 10.272 ms, overlapped 9.956 ms | 1.03x speedup, overlap efficiency 0.163 |
| Pinned H2D overlap (GEMM + 70.6 MB copy) | compute 5.275 ms, comm 5.283 ms, serial 10.219 ms, overlapped 6.381 ms | 1.60x speedup, overlap efficiency 0.791, comm 13.37 GB/s (84.9% of PCIe Gen4 x8 ceiling) |

The D2D copy saturates the same device memory bus that the GEMM needs, so overlap efficiency is low (0.163). The pinned H2D transfer uses the copy engine over PCIe and does not compete for device memory bandwidth, so overlap efficiency is high (0.791). This contrast is the intended takeaway.

### Multi-GPU: 2x Tesla T4 (sm_75), Kaggle

The 2x T4 run is recorded in `results/kaggle_2xt4.json` with the full collective and MoE tables.

<!-- T4_RESULTS_START -->
T4 results are recorded from the Kaggle run and will be inserted here from `results/kaggle_2xt4.json`.
<!-- T4_RESULTS_END -->

## Methodology and accounting

- **Bandwidth units**: decimal GB/s (1e9 bytes/s). Message sizes are MiB (1024 * 1024 bytes).
- **Ring bus bandwidth accounting** (`roofline.py`):
  - `AllReduce`: `bus_bytes = 2 * S * (P - 1) / P`
  - `AllGather`: `bus_bytes = S * (P - 1) / P`
  - `ReduceScatter`: `bus_bytes = S * (P - 1) / P`
- **PCIe peak**: `GT/s * lanes * encoding / 8`. Gen3 x16 and Gen4 x8 are both about 15.75 GB/s one way. The 2x T4 comparison uses the Gen3 x16 ceiling.
- **Device memory peak**: `memory_clock_hz * 2 (DDR) * bus_width_bits / 8`.
- **Overlap efficiency**: `(compute_ms + comm_ms - overlapped_ms) / max(compute_ms, comm_ms)`. Zero means no time was saved; higher is better. The maximum possible value is `min(compute, comm) / max(compute, comm)`.
- **Load balance factor**: `max(counts) / mean(counts)` over experts. 1.0 is perfect balance.
- **Timing**: warmup iterations before each measurement, `torch.cuda.synchronize()` before and after, CUDA events for GPU work, per-rank elapsed times gathered with `all_gather`.

## Limitations

- The MoE all-to-all benchmark measures the communication and expert MLP of a sparse MoE layer, not end-to-end model serving.
- T4 is `sm_75` and has no efficient bfloat16 tensor-core path, so 2x T4 collectives use float16 and float32, and the MoE benchmark uses float16.
- The overlap experiment is a microbenchmark designed to isolate bandwidth contention effects; real training overlap depends on the compute graph and framework scheduling.
- Roofline ceilings are theoretical; achieved numbers are as measured on the specific machine and run recorded in `results/`.
