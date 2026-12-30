# MiniMind Attention Blocks — Architecture

Five attention blocks share the same `MiniMindBlock` wrapper (RMSNorm → attention → residual → MLP → residual).
Only the attention sub-block differs. `d` = hidden_size, `H` = heads, `H_kv` = KV heads, `d_k` = head dim, `T` = seq len.

## Standard Attention

```mermaid
flowchart LR
    x["Input x (B,T,d)"] --> qp["q_proj: d→H·d_k"]
    x --> kp["k_proj: d→H_kv·d_k"]
    x --> vp["v_proj: d→H_kv·d_k"]
    qp --> qn["q_norm: RMSNorm"]
    kp --> kn["k_norm: RMSNorm"]
    qn --> rope["RoPE"]
    kn --> rope
    rope --> scores["scores = q·kᵀ / √d_k"]
    scores --> mask["causal mask"]
    mask --> sm["softmax"]
    sm --> out1["· v"]
    out1 --> op["o_proj: H·d_k→d"]
    op --> out["Output (B,T,d)"]
```

## BA — BottleneckAttention

```mermaid
flowchart LR
    x["Input x (B,T,d)"] --> qp["q_proj: d→H·d_k"]
    x --> vp["v_proj: d→H_kv·d_k"]
    qp --> qn["q_norm: RMSNorm"]
    vp --> vn["v_norm: RMSNorm"]
    qn --> scores["scores = q·vᵀ / √d_k"]
    vn --> scores
    scores --> mask["causal mask"]
    mask --> act["act: nonlinearity"]
    act --> mean["masked mean over T"]
    mean --> sl["score_linear: 1→d_k"]
    sl --> op["o_proj: H·d_k→d"]
    op --> out["Output (B,T,d)"]
```

## WMB — WeightModulatedBlock

```mermaid
flowchart LR
    x["Input x (B,T,d)"] --> qp["q_proj: d→H·d_k"]
    x --> vp["v_proj: d→H_kv·d_k"]
    qp --> qn["q_norm: RMSNorm"]
    qn --> rope["RoPE"]
    vp --> scores["scores = q·vᵀ / √d_k"]
    rope --> scores
    scores --> mask["causal mask"]
    mask --> norm["norm: rms / max / l1"]
    norm --> out1["· v"]
    out1 --> op["o_proj: H·d_k→d"]
    op --> out["Output (B,T,d)"]
```

## NGLA

```mermaid
flowchart LR
    x["Input x (B,T,d)"] --> qp["q_proj: d→H·m"]
    x --> kp["k_proj: d→H·m"]
    x --> vp["v_proj: d→H·m"]
    x --> gp["gate_proj: d→H"]
    x --> rp["route_proj: d→H"]
    qp --> q["q (B,T,H,m)"]
    kp --> k["k (B,T,H,m)"]
    vp --> v["v (B,T,H,m)"]
    gp --> gate["gate = sigmoid"]
    rp --> route["route = softmax"]
    q --> loop["loop over t"]
    k --> loop
    v --> loop
    gate --> loop
    route --> loop
    loop --> state["state = gate·state + k_t·v_t"]
    state --> o["o = state·q_t / √mu"]
    o --> op["o_proj: H·m→d"]
    op --> out["Output (B,T,d)"]
```

## QK — QKAttention (new)

```mermaid
flowchart LR
    x["Input x (B,T,d)"] --> qp["q_proj: d→H·d_k/2"]
    x --> kp["k_proj: d→H_kv·d_k/2"]
    qp --> qn["q_norm: RMSNorm(d_k/2)"]
    kp --> kn["k_norm: RMSNorm(d_k/2)"]
    qn --> ct["compress T: avg adjacent pairs → T/2"]
    kn --> ct
    ct --> scores["scores = q·kᵀ / √(d_k/2)"]
    scores --> act["act: nonlinearity (no softmax)"]
    act --> dk["d_k_proj: d_k/2→d_k"]
    dk --> rep["repeat_interleave: T/2→T"]
    rep --> op["o_proj: H·d_k→d"]
    op --> out["Output (B,T,d)"]
```

## Key differences

| | standard | ba | wmb | ngla | qk |
|---|---|---|---|---|---|
| projections | q, k, v | q, v | q, v | q, k, v | q, k |
| value source | v | v | v | v | **k (k = v)** |
| softmax | yes | no (act) | no (norm) | no (state) | **no (act)** |
| causal mask | yes | yes | yes | no | **no** |
| RoPE | yes | no | yes | no | **no** |
| T compression | no | mean→d_k | no | state (O(T)) | **avg pairs → T/2** |
| d_k compression | no | no | no | no | **d_k/2** |
| cache | (k, v) | v | v | (state, mu) | **k (compressed)** |
