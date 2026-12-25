# Registration overhead: `reg()` vs `reg_compress_only()`

`Endpoint::reg_compress_only()` prepares the compression context for a GPU
buffer **without registering an RDMA memory region (MR) for it**. The handle it
returns can only be the exact source of a write. This page explains where the
two calls differ and how [`bench/benchmark_reg_overhead.py`](../bench/benchmark_reg_overhead.py) measures that
difference.

> These diagrams are derived from the UCCL source at the merge of
> [#1058](https://github.com/uccl-project/uccl/pull/1058). For how to run the
> benchmark and the current status of results, see the [README](../README.md).

![Where reg() and reg_compress_only() split](call-paths.svg)

The sections below show each part in full detail.

---

## 1. Call paths

Both calls share engine initialization, `make_compress_ctx()` and
`prepare_compress_ctx()`. Only `reg()` continues into the MR cache and, on a
cache miss, the NIC driver.

```mermaid
%%{init: {"themeVariables": {"fontSize": "12px"}, "flowchart": {"nodeSpacing": 18, "rankSpacing": 22, "padding": 6, "useMaxWidth": false}}}%%
flowchart TD
    A["reg() / reg_compress_only()"] --> B{"engine_initialized_?"}
    B -- no --> C["get_dev_idx, PCI bus id<br/>initialize_engine()"]
    C --> D
    B -- yes --> D["new P2PMhandle<br/>compress_ctx = make_compress_ctx(float_type)"]

    D --> E{"which API?"}

    E -- "reg_compress_only()" --> F["compress_only = true<br/>registered_addr / registered_len = buffer"]
    F --> G["uccl_prepare_compress_ctx()<br/>Compressor::prepare_split_context()"]
    G --> Z["store MR{mr_id, mhandle} in mr_id_to_mr_"]

    E -- "reg()" --> H["uccl_regmr()<br/>RDMAEndpoint::uccl_regmr()"]
    H --> I["prepare_compress_ctx()<br/>(same work as above)"]
    I --> J["for each NIC context slot"]
    J --> K{"RdmaContext already<br/>registered in this call?"}
    K -- yes --> L["reuse the same ibv_mr"]
    K -- no --> M["acquire_cached_mr(addr, len)"]
    M --> N{"cached MR covers<br/>[addr, addr+len)?"}
    N -- "hit" --> O["refs++"]
    N -- "miss" --> P["reg_mem_impl()<br/>ibv_reg_mr_iova2 or ibv_reg_dmabuf_mr"]
    P --> Q["insert MrCacheEntry, refs = 1"]
    L --> R["mr_array.set_key_by_context_id()"]
    O --> R
    Q --> R
    R --> S["cache_refs.push_back()"]
    S --> Z

    classDef extra fill:#fde2e1,stroke:#c0392b,color:#000;
    classDef shared fill:#e3eefc,stroke:#2c6fbb,color:#000;
    class H,J,K,L,M,N,O,P,Q,R,S extra;
    class A,B,C,D,G,I,Z shared;
```

In the full diagram, red nodes run **only in `reg()`**: that work is what `reg_compress_only()` saves.

---

## 2. What each handle holds

```mermaid
%%{init: {"themeVariables": {"fontSize": "12px"}, "class": {"useMaxWidth": false}}}%%
classDiagram
    class P2PMhandle {
        MRArray mr_array
        CompressCtx compress_ctx
        vector~MrCacheHandleRef~ cache_refs
        shared_ptr~CxiMemoryRegion~ cxi_region
        bool compress_only
        void* registered_addr
        size_t registered_len
    }
    class reg_handle["reg() handle"] {
        mr_array: one ibv_mr per unique NIC context
        cache_refs: one ref per unique NIC context
        compress_ctx: prepared
        compress_only = false
    }
    class compress_only_handle["reg_compress_only() handle"] {
        mr_array: empty
        cache_refs: empty
        compress_ctx: prepared
        compress_only = true
        registered_addr/len = source buffer
    }
    P2PMhandle <|-- reg_handle
    P2PMhandle <|-- compress_only_handle
```

Consequences for a `compress_only` handle, enforced in
`compress_only_send_rejected()` (`endpoint_wrapper.h`):

- it cannot be a **read destination**;
- a write must use **exactly** `registered_addr` and `registered_len`;
- it is supported on **RDMA endpoints only**: NCCL and CXI endpoints return `false`.

---

## 3. Deregistration and MR lifetime

```mermaid
%%{init: {"themeVariables": {"fontSize": "12px"}, "sequence": {"actorMargin": 24, "boxMargin": 6, "messageMargin": 18, "noteMargin": 6, "width": 120, "height": 40, "useMaxWidth": false}}}%%
sequenceDiagram
    autonumber
    participant App as Python caller
    participant EP as Endpoint
    participant Ctx as RdmaContext (per NIC)
    participant Drv as NIC driver

    Note over App,Drv: reg() on a buffer not yet in the MR cache
    App->>EP: reg(ptr, size)
    EP->>Ctx: acquire_cached_mr(ptr, size)
    Ctx->>Drv: ibv_reg_mr_iova2 / ibv_reg_dmabuf_mr
    Drv-->>Ctx: ibv_mr
    Ctx-->>EP: MrCacheEntry (refs = 1)
    EP-->>App: mr_id

    App->>EP: dereg(mr_id)
    EP->>Ctx: release_cached_mr(entry)
    Ctx->>Ctx: refs-- → 0, erase from cache
    Ctx->>Drv: ibv_dereg_mr
    EP-->>App: true

    Note over App,Drv: reg_compress_only(): no MR is created or destroyed
    App->>EP: reg_compress_only(ptr, size)
    EP->>EP: prepare_split_context()
    EP-->>App: mr_id
    App->>EP: dereg(mr_id)
    EP->>EP: compress_ctx.reset(), cache_refs empty, nothing to release
    EP-->>App: true
```

Because `dereg()` drops the cache entry once its refcount reaches zero, calling
`reg()` then `dereg()` in a loop on the **same** buffer pays for driver
registration every time. The benchmark's `cold-same` scenario relies on this.

---

## 4. Benchmark design

```mermaid
%%{init: {"themeVariables": {"fontSize": "12px"}, "flowchart": {"nodeSpacing": 18, "rankSpacing": 22, "padding": 6, "useMaxWidth": false}}}%%
flowchart LR
    subgraph setup["Setup (not timed)"]
        S1["check compression env<br/>STRATEGY, MIN_COMPRESS_BYTES,<br/>COMPRESS_BUFFER_BYTES"] --> S2["warm-up: one reg() and one<br/>reg_compress_only()<br/>initializes the engine"]
    end

    subgraph scen["Scenario per buffer size (1 MiB, 64 MiB, 1 GiB by default)"]
        C1["cold-same<br/>one buffer, reg+dereg every iteration<br/>reg() always misses the MR cache"]
        C2["cold-fresh<br/>new pre-allocated buffer every time<br/>no address range registered twice"]
        C3["warm<br/>anchor reg() held for the whole run<br/>reg() always hits the MR cache"]
    end

    subgraph loop["Each iteration"]
        L1["shuffle API order"] --> L2["torch.cuda.synchronize()"]
        L2 --> L3["t0 → reg_fn() → t1 → dereg() → t2"]
    end

    subgraph out["Reported per API and metric"]
        O1["reg = t1 − t0<br/>dereg = t2 − t1<br/>lifecycle = t2 − t0"]
        O2["n, p50, p95, mean, stdev, min, max<br/>saved = p50(reg) − p50(reg_compress_only)"]
        O1 --> O2
    end

    setup --> scen
    C1 & C2 & C3 --> loop
    loop --> out
```

| Scenario     | `reg()` MR-cache behaviour | What it shows                                    |
|--------------|----------------------------|--------------------------------------------------|
| `cold-same`  | miss every iteration       | full driver registration cost, same address      |
| `cold-fresh` | miss, fresh address        | full cost with no address reuse in the driver    |
| `warm`       | hit every iteration        | the floor: cache lookup plus bookkeeping only    |

Timing notes: `time.perf_counter_ns`, Python GC disabled during the loop, warm-up
iterations discarded, API order randomized per iteration to avoid ordering bias.

---

## 5. Verify mode: proving no MR is created

`--mode verify` uses `rdma -j resource show mr` to check, without timing, that
`reg_compress_only()` adds no MR for the user buffer. A positive control before
and after keeps an empty MR list from passing as evidence.

```mermaid
%%{init: {"themeVariables": {"fontSize": "12px"}, "flowchart": {"nodeSpacing": 18, "rankSpacing": 22, "padding": 6, "useMaxWidth": false}}}%%
flowchart TD
    V0["rdma resource show mr available?"] -- no --> INC["INCONCLUSIVE"]
    V0 -- yes --> V1["positive control #1<br/>reg(): new MRs of size bytes for this pid?"]
    V1 --> V2["snapshot → reg_compress_only() → snapshot<br/>count new MRs of size bytes"]
    V2 --> V3["positive control #2<br/>reg() again"]
    V3 --> D1{"both controls<br/>saw an MR?"}
    D1 -- no --> INC
    D1 -- yes --> D2{"reg_compress_only()<br/>created a user-size MR?"}
    D2 -- yes --> FAIL["FAIL"]
    D2 -- no --> PASS["PASS<br/>(warns if a control MR leaked)"]

    classDef ok fill:#dff5e1,stroke:#2e8b57,color:#000;
    classDef bad fill:#fde2e1,stroke:#c0392b,color:#000;
    classDef meh fill:#fff4d6,stroke:#c99a06,color:#000;
    class PASS ok; class FAIL bad; class INC meh;
```

Exit codes: `0` PASS, `1` FAIL, `2` INCONCLUSIVE.
