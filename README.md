# uccl-compress-only-mr

Skipping RDMA memory registration for GPU buffers that only ever leave through
[UCCL](https://github.com/uccl-project/uccl)'s compression path.

**Upstream:** merged as [uccl-project/uccl#1058](https://github.com/uccl-project/uccl/pull/1058)
(+428 / −16 across 10 files in `p2p/`).
**This repo:** the change itself, the design notes, and the benchmark that measures what it saves.

| | Status |
|---|---|
| Change | Merged upstream, 2026-10-15 |
| Correctness | Checked on NVIDIA GH200 (see [What has been checked](#what-has-been-checked)) |
| Overhead timing | Benchmark written; **not yet run on GPU hardware, so there are no numbers here yet** |

---

## The problem

To send a GPU buffer over RDMA, UCCL first registers it with the NIC as a
memory region (MR). Registration pins memory and goes through the NIC driver,
so it is one of the slower calls in the P2P path.

UCCL can also compress a buffer before sending it. When a write is compressed,
what goes over the wire is a compressed copy that UCCL produces in its own
buffers, landing in the receiver's decompression buffer. But `reg()` registered the user buffer anyway: the NIC never touched
that MR, yet the caller paid for creating it and keeping it pinned.

For a buffer that is only ever sent compressed (for example a large bf16
tensor), that registration is pure overhead.

## What I changed

A second registration call, `Endpoint.reg_compress_only()`, that prepares the
compression context for a buffer **without** creating an MR for it. The
existing `reg()` path is untouched.

- **New API.** `reg_compress_only()` in the engine and its Python binding.
  The handle records that it is compression-only, plus the exact address and
  length it covers.
- **No silent fallback.** A compression-only handle has no MR, so if
  compression cannot be used (below the size threshold, no compressible dtype,
  not a write, or larger than the receiver's decompression buffer) the transfer
  is **rejected** rather than quietly
  falling back to an RDMA send that would fail later.
- **Every send path.** `write`, `write_async`, `writev` and related entry
  points all go through the same check.
- **Rules the handle enforces:** it cannot be a read destination, a write must
  use exactly the registered address and length, and only RDMA endpoints
  accept it (NCCL and CXI endpoints refuse it).
- **Regression test.** `p2p/tests/test_reg_compress_only.py` covers a
  successful compressed transfer and the rejection case.

![Where reg() and reg_compress_only() split](docs/call-paths.svg)

**[See the full architecture and design notes →](docs/design.md)**
Every step of both call paths, what each handle holds, how MR lifetime differs,
and how the benchmark is built.

The full diff is in [`upstream/pr-1058.patch`](upstream/pr-1058.patch).

## What has been checked

On an NVIDIA GH200:

- a 1 MiB bfloat16 compression-only transfer completes;
- a compression-only request below the compression threshold is rejected;
- with temporary instrumentation in the engine, the user buffer never reaches
  the MR registration path;
- the existing compression regression test still passes.

What this does **not** yet show is how much time or pinned memory the change
saves. That is what the benchmark below is for.

## Measuring the saving

[`bench/benchmark_reg_overhead.py`](bench/benchmark_reg_overhead.py) times
`reg()` (the baseline) against `reg_compress_only()` on identical buffers,
dtype and compression settings, in one process with one GPU.

**Scenarios**, each at 1 MiB, 64 MiB and 1 GiB:

| Scenario | What `reg()` hits | What it tells you |
|---|---|---|
| `cold-same` | MR cache miss every time, same address | full driver registration cost |
| `cold-fresh` | miss, new address every time | full cost with no address reuse in the driver |
| `warm` | MR cache hit every time | the floor: lookup and bookkeeping only |

**Metrics:** time in `reg`, in `dereg`, and the whole register-then-deregister
lifecycle, reported as p50, p95, mean, stdev, min and max. The headline figure
is the **p50 of `reg()` minus the p50 of `reg_compress_only()`**, per scenario
and size.

**Keeping it fair:** warm-up iterations are discarded (they also absorb engine
start-up), Python's garbage collector is off during timing, the order of the
two calls is shuffled every iteration, and the GPU is synchronized before each
sample.

**Proving the mechanism, not just the timing:** `--mode verify` lists the MRs
the NIC driver holds (`rdma resource show mr`) before and after
`reg_compress_only()`. A `reg()` call on the same buffer, before and after,
must show up in that list, so an empty list can never count as a pass. Exit
codes: `0` pass, `1` fail, `2` inconclusive.

### Limits of this measurement

- It measures registration only, not end-to-end transfer time. The saving
  matters most when buffers are registered often; for a buffer registered once
  and reused for hours it is a one-time cost.
- Timing is taken in Python around the binding call, so very small results
  include binding overhead.
- `cold-fresh` allocates a new buffer per sample, so at 1 GiB its sample count
  is capped by free GPU memory.
- It is single-GPU and single-process. It does not cover multi-NIC hosts with
  more than one RDMA context, where `reg()` registers once per context; the
  saving is expected to grow there but has not been measured.
- Pinned-memory savings are not measured yet; only latency is.

## Run it

You need a Linux host with an NVIDIA GPU, an RDMA NIC and UCCL's P2P engine at
or after the [#1058 merge](https://github.com/uccl-project/uccl/commit/2bee6869).

```bash
# 1. Build and install UCCL's P2P engine (see UCCL's p2p/README.md for dependencies)
git clone https://github.com/uccl-project/uccl.git
cd uccl && bash build.sh cu12 p2p --install && cd ..

# 2. Get this repo
git clone https://github.com/sarvesh-halbe/uccl-compress-only-mr.git
cd uccl-compress-only-mr

# UCCL reads these when it loads, so set them before Python starts
export UCCL_P2P_COMPRESS_STRATEGY=split_only
export UCCL_P2P_MIN_COMPRESS_BYTES=1048576

# 3. Check that no MR is created (exit code 0 = pass)
python bench/benchmark_reg_overhead.py --mode verify

# 4. Time both calls
python bench/benchmark_reg_overhead.py \
  --csv results/reg_overhead.csv --raw-csv results/reg_overhead_raw.csv

# 5. Plot (any machine, only needs matplotlib)
pip install -r requirements-plot.txt
python bench/plot_reg_overhead.py results/reg_overhead.csv \
  --raw-csv results/reg_overhead_raw.csv --out-dir results/figures
```

Every figure's footer records the GPU, host, dtype and run id from the CSV, so
a figure always says where its numbers came from. Run
`python bench/benchmark_reg_overhead.py --help` for sizes, iteration counts and
other options.

## Layout

```
bench/      benchmark and plotting scripts
docs/       design notes and diagrams (call paths, handle contents, MR lifetime, benchmark design)
upstream/   the merged change as a patch
results/    CSVs and figures from measured runs (empty until the first GPU run)
```

## License

Apache 2.0, the same as UCCL.
