"""Benchmark the registration overhead saved by Endpoint.reg_compress_only().

Compares reg() and reg_compress_only() on identical GPU buffers, dtype and
compression settings, in a single process with no peer. Both calls share
engine initialization, make_compress_ctx() and prepare_compress_ctx(); only
reg() additionally acquires a user-buffer MR (UCCL MR cache lookup and, on a
miss, ibv_reg_mr / ibv_reg_dmabuf_mr per unique NIC context).

Scenarios:
  cold-same   One buffer per size, registered and deregistered every
              iteration. dereg() drops the UCCL MR cache entry when its
              refcount reaches zero, so every reg() misses the cache.
  cold-fresh  A distinct pre-allocated buffer for every registration, so no
              address range is registered twice. Sample count is capped by
              free GPU memory.
  warm        An anchor reg() keeps the buffer's MR cached for the whole
              scenario, so timed reg() calls hit the UCCL MR cache.

Timed spans per sample (time.perf_counter_ns):
  reg        the ep.reg() / ep.reg_compress_only() call only
  dereg      the ep.dereg() call only
  lifecycle  from just before reg to just after dereg

Not timed: engine initialization (absorbed by a warm-up registration before
any measurement), tensor allocation and fill, torch.cuda.synchronize().

--mode verify checks, without timing, that reg_compress_only() creates no MR
for the user buffer, using `rdma -j resource show mr`. A reg() positive
control on the same buffer must be visible before and after the check;
otherwise the result is INCONCLUSIVE, never PASS.

UCCL_P2P_MIN_COMPRESS_BYTES and UCCL_P2P_COMPRESS_BUFFER_BYTES are read when
the UCCL library loads, so they must be set in the environment beforehand.

Usage (single GPU):
  UCCL_P2P_COMPRESS_STRATEGY=split_only UCCL_P2P_MIN_COMPRESS_BYTES=1048576 \\
  python bench/benchmark_reg_overhead.py --mode verify

  UCCL_P2P_COMPRESS_STRATEGY=split_only UCCL_P2P_MIN_COMPRESS_BYTES=1048576 \\
  python bench/benchmark_reg_overhead.py --csv reg_overhead.csv
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import random
import resource
import shutil
import socket
import statistics
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch

MiB = 1024 * 1024
GiB = 1024 * MiB

DEFAULT_SIZES = [1 * MiB, 64 * MiB, 1 * GiB]
DEFAULT_ITERS = {1 * MiB: 200, 64 * MiB: 100, 1 * GiB: 30}
FALLBACK_ITERS = 50
SCENARIOS = ("cold-same", "cold-fresh", "warm")
METRICS = ("reg", "dereg", "lifecycle")
COMPRESSIBLE_DTYPES = ("float16", "bfloat16", "float32")

# Mirrors get_compress_strategy_from_env() in p2p/rdma/compression.cc.
_NO_COMPRESS_STRATEGIES = ("", "none", "off", "0")

# (api, metric) -> per-sample latencies in nanoseconds.
Samples = Dict[Tuple[str, str], List[int]]


################################################################################
# Environment checks (must run before importing uccl.p2p)
################################################################################


def _env_bytes(name: str, default: int) -> int:
    # Same parsing as the C++ side: unset, unparsable or <= 0 -> default.
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        val = int(raw.strip())
    except ValueError:
        return default
    return val if val > 0 else default


def _check_compression_env(sizes: List[int]) -> Dict[str, str]:
    strategy = os.environ.get("UCCL_P2P_COMPRESS_STRATEGY", "")
    if strategy.strip().lower() in _NO_COMPRESS_STRATEGIES:
        sys.exit(
            "ERROR: UCCL_P2P_COMPRESS_STRATEGY is unset or disabled. Without "
            "it reg_compress_only() prepares no compression context and the "
            "comparison is meaningless. Set e.g. UCCL_P2P_COMPRESS_STRATEGY="
            "split_only."
        )
    min_bytes = _env_bytes("UCCL_P2P_MIN_COMPRESS_BYTES", 16 * MiB)
    buf_bytes = _env_bytes("UCCL_P2P_COMPRESS_BUFFER_BYTES", 2 * GiB)
    if min(sizes) < min_bytes:
        sys.exit(
            f"ERROR: smallest size {min(sizes)} B is below "
            f"UCCL_P2P_MIN_COMPRESS_BYTES={min_bytes}; prepare_compress_ctx() "
            f"would be a no-op for it. Set UCCL_P2P_MIN_COMPRESS_BYTES<="
            f"{min(sizes)}."
        )
    if max(sizes) > buf_bytes:
        sys.exit(
            f"ERROR: largest size {max(sizes)} B exceeds the compression "
            f"buffer ({buf_bytes} B); should_compress() would reject it."
        )
    return {
        "UCCL_P2P_COMPRESS_STRATEGY": strategy,
        "UCCL_P2P_MIN_COMPRESS_BYTES": str(min_bytes),
        "UCCL_P2P_COMPRESS_BUFFER_BYTES": str(buf_bytes),
    }


def _memlock_limit() -> str:
    soft, _ = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    return "unlimited" if soft == resource.RLIM_INFINITY else str(soft)


def _print_environment(args, compress_env: Dict[str, str]) -> None:
    free, total = torch.cuda.mem_get_info()
    print("=" * 72)
    print("Registration overhead benchmark: reg() vs reg_compress_only()")
    print(f"  host={socket.gethostname()} pid={os.getpid()}")
    print(
        f"  gpu={args.gpu} ({torch.cuda.get_device_name(args.gpu)}) "
        f"free={free / GiB:.1f} GiB total={total / GiB:.1f} GiB"
    )
    print(f"  torch={torch.__version__} RLIMIT_MEMLOCK={_memlock_limit()}")
    for k, v in compress_env.items():
        print(f"  {k}={v}")
    print(f"  dtype={args.dtype} sizes={args.sizes} seed={args.seed}")
    print("=" * 72)


################################################################################
# Timing
################################################################################


def _iters_for(size: int, args) -> int:
    if args.iters is not None:
        return args.iters
    return DEFAULT_ITERS.get(size, FALLBACK_ITERS)


def _time_one(api: str, reg_fn, float_type, ep, ptr: int, size: int):
    t0 = time.perf_counter_ns()
    ok, mr_id = reg_fn(ptr, size, float_type)
    t1 = time.perf_counter_ns()
    if not ok:
        raise RuntimeError(f"{api} failed for size {size}")
    ok = ep.dereg(mr_id)
    t2 = time.perf_counter_ns()
    if not ok:
        raise RuntimeError(f"dereg failed for mr_id {mr_id}")
    return t1 - t0, t2 - t1, t2 - t0


def _record(samples: Samples, api: str, sample: Tuple[int, int, int]) -> None:
    for metric, val in zip(METRICS, sample):
        samples.setdefault((api, metric), []).append(val)


def _fits(size: int, count: int, mem_fraction: float) -> bool:
    free, _ = torch.cuda.mem_get_info()
    return size * count <= free * mem_fraction


def _run_scenario(
    scenario: str, ep, apis, size: int, iters: int, warmup: int, args, rng
) -> Optional[Samples]:
    from benchmark_uccl_compression import _make_buffer

    torch_dtype = args.torch_dtype
    samples: Samples = {}

    if scenario == "cold-fresh":
        max_bufs = int(torch.cuda.mem_get_info()[0] * args.mem_fraction // size)
        per_api = max_bufs // len(apis)
        if per_api < 2:
            print(f"  [skip] cold-fresh {size} B: not enough free GPU memory")
            return None
        warmup = min(warmup, per_api - 1)
        n = min(iters, per_api - warmup)
        if n < iters:
            print(f"  [note] cold-fresh {size} B: n capped {iters} -> {n} by memory")
        iters = n
        bufs = [
            _make_buffer(size, torch_dtype) for _ in range(len(apis) * (warmup + iters))
        ]
    elif not _fits(size, 1, args.mem_fraction):
        print(f"  [skip] {scenario} {size} B: not enough free GPU memory")
        return None
    else:
        bufs = [_make_buffer(size, torch_dtype)]

    anchor_id = None
    if scenario == "warm":
        ok, anchor_id = ep.reg(bufs[0].data_ptr(), size, args.float_type)
        if not ok:
            raise RuntimeError("anchor reg() failed")

    next_buf = 0
    gc.disable()
    try:
        for i in range(warmup + iters):
            order = list(apis.items())
            rng.shuffle(order)
            for api, (reg_fn, float_type) in order:
                if scenario == "cold-fresh":
                    buf = bufs[next_buf]
                    next_buf += 1
                else:
                    buf = bufs[0]
                torch.cuda.synchronize()
                sample = _time_one(api, reg_fn, float_type, ep, buf.data_ptr(), size)
                if i >= warmup:
                    _record(samples, api, sample)
    finally:
        gc.enable()
        if anchor_id is not None:
            ep.dereg(anchor_id)
        del bufs
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    return samples


################################################################################
# Statistics and output
################################################################################


def _percentile(sorted_vals: List[int], pct: float) -> float:
    # Nearest-rank percentile; with small n, p95 is close to the max.
    k = max(1, math.ceil(pct / 100.0 * len(sorted_vals)))
    return float(sorted_vals[k - 1])


def _summarize(vals_ns: List[int]) -> Dict[str, float]:
    s = sorted(vals_ns)
    return {
        "n": len(s),
        "p50_us": statistics.median(s) / 1e3,
        "p95_us": _percentile(s, 95) / 1e3,
        "mean_us": statistics.fmean(s) / 1e3,
        "stdev_us": (statistics.stdev(s) if len(s) > 1 else 0.0) / 1e3,
        "min_us": s[0] / 1e3,
        "max_us": s[-1] / 1e3,
    }


def _print_scenario(scenario: str, size: int, samples: Samples, apis) -> None:
    from benchmark_uccl_compression import _pretty_size

    print(f"\n[{scenario}] size={_pretty_size(size)}")
    print(
        f"  {'api':<18} {'metric':<10} {'n':>5} {'p50_us':>11} {'p95_us':>11} "
        f"{'mean_us':>11} {'stdev_us':>10}"
    )
    for api in apis:
        for metric in METRICS:
            st = _summarize(samples[(api, metric)])
            print(
                f"  {api:<18} {metric:<10} {st['n']:>5} {st['p50_us']:>11.1f} "
                f"{st['p95_us']:>11.1f} {st['mean_us']:>11.1f} "
                f"{st['stdev_us']:>10.1f}"
            )
    for metric in ("reg", "lifecycle"):
        base = statistics.median(samples[("reg", metric)]) / 1e3
        co = statistics.median(samples[("reg_compress_only", metric)]) / 1e3
        pct = (base - co) / base * 100 if base > 0 else 0.0
        print(f"  saved ({metric}, p50): {base - co:.1f} us ({pct:.1f}%)")


def _write_csv(path: str, rows: List[Dict], fieldnames: List[str]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {path}")


################################################################################
# MR-avoidance verification
################################################################################


def _collect_mr_entries(node, out: List[Dict]) -> None:
    # iproute2 versions differ in JSON nesting; collect every object that
    # describes an MR.
    if isinstance(node, dict):
        if "mrn" in node:
            out.append(node)
            return
        for v in node.values():
            _collect_mr_entries(v, out)
    elif isinstance(node, list):
        for v in node:
            _collect_mr_entries(v, out)


def _as_int(val) -> Optional[int]:
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _rdma_mr_snapshot() -> Tuple[Optional[List[Dict]], str]:
    exe = shutil.which("rdma")
    if exe is None:
        return None, "`rdma` (iproute2) not found in PATH"
    try:
        proc = subprocess.run(
            [exe, "-j", "resource", "show", "mr"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, f"`rdma resource show mr` failed: {exc}"
    if proc.returncode != 0:
        return None, f"`rdma resource show mr` rc={proc.returncode}: {proc.stderr}"
    try:
        data = json.loads(proc.stdout) if proc.stdout.strip() else []
    except json.JSONDecodeError as exc:
        return None, f"unparsable `rdma -j` output: {exc}"
    entries: List[Dict] = []
    _collect_mr_entries(data, entries)
    return entries, ""


def _mr_key(e: Dict) -> Tuple:
    return (e.get("ifname"), e.get("mrn"))


def _new_mrs(before: List[Dict], after: List[Dict], size: Optional[int]):
    """MRs owned by this process that appear in `after` but not `before`,
    optionally restricted to length `size`."""
    seen = {_mr_key(e) for e in before}
    pid = os.getpid()
    return [
        e
        for e in after
        if _mr_key(e) not in seen
        and _as_int(e.get("pid")) == pid
        and (size is None or _as_int(e.get("mrlen")) == size)
    ]


def _require(cond: bool, msg: str) -> None:
    # Explicit check: API failures must abort verification, not be stripped
    # by `python -O` or reported as INCONCLUSIVE.
    if not cond:
        raise AssertionError(msg)


def _verify_size(ep, size: int, args) -> Tuple[str, str]:
    from benchmark_uccl_compression import _make_buffer

    buf = _make_buffer(size, args.torch_dtype)
    ptr = buf.data_ptr()
    torch.cuda.synchronize()

    def snap():
        entries, err = _rdma_mr_snapshot()
        if entries is None:
            raise RuntimeError(err)
        return entries

    def positive_control():
        before = snap()
        ok, mr_id = ep.reg(ptr, size, args.float_type)
        _require(ok, "reg() failed")
        added = _new_mrs(before, snap(), size)
        _require(ep.dereg(mr_id), "dereg() failed")
        still = {_mr_key(e) for e in snap()}
        leaked = [e for e in added if _mr_key(e) in still]
        return added, leaked

    try:
        pos1, leaked1 = positive_control()

        before = snap()
        ok, mr_id = ep.reg_compress_only(ptr, size, args.float_type)
        _require(ok, "reg_compress_only() failed")
        after = snap()
        neg_sized = _new_mrs(before, after, size)
        neg_any = _new_mrs(before, after, None)
        _require(ep.dereg(mr_id), "dereg() failed")

        pos2, leaked2 = positive_control()
    except RuntimeError as exc:
        return "INCONCLUSIVE", str(exc)
    finally:
        del buf
        torch.cuda.empty_cache()

    if not pos1 or not pos2:
        return (
            "INCONCLUSIVE",
            f"reg() positive control not visible (before={len(pos1)}, "
            f"after={len(pos2)} MRs of {size} B for pid {os.getpid()}). "
            "Check PID namespace, permissions and kernel restrack support; "
            "an empty MR list is not evidence.",
        )
    if neg_sized:
        return "FAIL", f"reg_compress_only() created {len(neg_sized)} user-size MR(s)"
    detail = (
        f"reg() created {len(pos1)}/{len(pos2)} MR(s) of {size} B "
        f"(one per unique NIC context); reg_compress_only() created 0 "
        f"user-size MRs and {len(neg_any)} MR(s) of any size"
    )
    if leaked1 or leaked2:
        detail += f"; WARNING: {len(leaked1) + len(leaked2)} MR(s) not released"
    return "PASS", detail


def _run_verify(ep, args) -> int:
    entries, err = _rdma_mr_snapshot()
    if entries is None:
        print(f"[verify] INCONCLUSIVE: {err}")
        return 2
    print(f"[verify] `rdma resource show mr` lists {len(entries)} MR(s)")
    verdicts = []
    for size in args.sizes:
        verdict, detail = _verify_size(ep, size, args)
        verdicts.append(verdict)
        print(f"[verify] size={size} {verdict}: {detail}")
    if "FAIL" in verdicts:
        return 1
    if "INCONCLUSIVE" in verdicts:
        return 2
    return 0


################################################################################
# Main
################################################################################


def _warm_up_engine(ep, args) -> None:
    from benchmark_uccl_compression import _make_buffer

    # The first registration initializes the engine, which allocates and
    # registers the compression buffers. Exercise both APIs once so neither
    # pays one-time costs inside the timed loops.
    size = min(args.sizes)
    buf = _make_buffer(size, args.torch_dtype)
    for api, reg_fn in (("reg", ep.reg), ("reg_compress_only", ep.reg_compress_only)):
        ok, mr_id = reg_fn(buf.data_ptr(), size, args.float_type)
        if not ok or not ep.dereg(mr_id):
            sys.exit(f"ERROR: warm-up {api} failed")
    del buf
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def main() -> int:
    p = argparse.ArgumentParser(
        description="Benchmark reg() vs reg_compress_only() registration latency"
    )
    p.add_argument("--mode", choices=["bench", "verify"], default="bench")
    p.add_argument(
        "--sizes",
        type=lambda v: [int(s) for s in v.split(",") if s],
        default=DEFAULT_SIZES,
        help="Comma-separated sizes in bytes (default: 1 MiB, 64 MiB, 1 GiB)",
    )
    p.add_argument(
        "--scenarios",
        type=lambda v: [s for s in v.split(",") if s],
        default=list(SCENARIOS),
        help=f"Comma-separated subset of {','.join(SCENARIOS)}",
    )
    p.add_argument(
        "--iters",
        type=int,
        default=None,
        help="Measured iterations per size (default: 200/100/30 for "
        "1 MiB/64 MiB/1 GiB)",
    )
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--dtype", choices=COMPRESSIBLE_DTYPES, default="bfloat16")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--mem-fraction",
        type=float,
        default=0.5,
        help="Max fraction of free GPU memory to allocate for buffers",
    )
    p.add_argument(
        "--with-reg-noctx",
        action="store_true",
        help="Also time reg() with FloatType.kUndefined (MR cost without "
        "compression-context preparation)",
    )
    p.add_argument("--run-id", default="0", help="Label stored in CSV rows")
    p.add_argument("--csv", metavar="FILE", default=None, help="Summary CSV")
    p.add_argument("--raw-csv", metavar="FILE", default=None, help="Per-sample CSV")
    args = p.parse_args()

    unknown = set(args.scenarios) - set(SCENARIOS)
    if unknown:
        p.error(f"unknown scenarios: {sorted(unknown)}")
    if not args.sizes or min(args.sizes) <= 0:
        p.error("sizes must be positive")
    if not torch.cuda.is_available():
        sys.exit("ERROR: CUDA is not available")

    compress_env = _check_compression_env(args.sizes)

    # Imported only after the environment check: the UCCL library reads the
    # compression thresholds once at load time.
    from uccl import p2p
    from benchmark_uccl_compression import _DTYPE_MAP, _P2P_FLOAT_TYPE

    args.torch_dtype = _DTYPE_MAP[args.dtype]
    args.float_type = _P2P_FLOAT_TYPE[args.dtype]

    torch.cuda.set_device(args.gpu)
    _print_environment(args, compress_env)
    ep = p2p.Endpoint(args.gpu)
    _warm_up_engine(ep, args)

    if args.mode == "verify":
        return _run_verify(ep, args)

    apis = {
        "reg": (ep.reg, args.float_type),
        "reg_compress_only": (ep.reg_compress_only, args.float_type),
    }
    if args.with_reg_noctx:
        apis["reg_noctx"] = (ep.reg, p2p.FloatType.kUndefined)

    rng = random.Random(args.seed)
    gpu_name = torch.cuda.get_device_name(args.gpu)
    summary_rows: List[Dict] = []
    raw_rows: List[Dict] = []
    for size in args.sizes:
        iters = _iters_for(size, args)
        for scenario in args.scenarios:
            samples = _run_scenario(
                scenario, ep, apis, size, iters, args.warmup, args, rng
            )
            if samples is None:
                continue
            _print_scenario(scenario, size, samples, apis)
            common = {
                "run_id": args.run_id,
                "host": socket.gethostname(),
                "gpu": gpu_name,
                "dtype": args.dtype,
                "scenario": scenario,
                "size_bytes": size,
            }
            for api in apis:
                for metric in METRICS:
                    st = _summarize(samples[(api, metric)])
                    summary_rows.append({**common, "api": api, "metric": metric, **st})
                for i, vals in enumerate(
                    zip(*(samples[(api, metric)] for metric in METRICS))
                ):
                    raw_rows.append(
                        {
                            **common,
                            "api": api,
                            "iter": i,
                            **{f"{m}_ns": v for m, v in zip(METRICS, vals)},
                        }
                    )

    if args.csv and summary_rows:
        _write_csv(args.csv, summary_rows, list(summary_rows[0].keys()))
    if args.raw_csv and raw_rows:
        _write_csv(args.raw_csv, raw_rows, list(raw_rows[0].keys()))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n[Interrupted] Benchmark aborted by user.")
        sys.exit(1)
