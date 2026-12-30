# WMB 架构示意图

WMB（WeightModulatedBlock）是 MiniMind 中替代标准 Attention 的轻量注意力模块。核心思想：用 value `v` 同时充当 key 和 value，并用归一化（Norm）替代 softmax，从而减少参数并避免 exp 运算。

## 1. MiniMindBlock 集成（顶层）

```mermaid
flowchart LR
    subgraph Block["MiniMindBlock"]
        X["hidden_states"] --> LN1["input_layernorm (RMSNorm)"]
        LN1 --> BR{"config.use_wmb ?"}
        BR -->|True| WMB["WMB(x, past_value, use_cache)"]
        BR -->|False| ATT["Attention(x, pos_emb, past_kv, use_cache, mask)"]
        WMB --> H1["hidden_states"]
        ATT --> H1
        H1 --> RES[+ residual]
        RES --> LN2["post_attention_layernorm (RMSNorm)"]
        LN2 --> MLP["MLP / MOEFeedForward"]
        MLP --> OUT["hidden_states (out)"]
    end
    WMB -. "present_value = xv" .-> CACHE["past_key_values[i]"]
    ATT -. "present_kv = (xk, xv)" .-> CACHE
```

## 2. WMB 前向

```mermaid
flowchart TB
    X["x : (B, T, d)"] --> QP["q_proj : d → H·m"]
    X --> VP["v_proj : d → H_kv·m"]

    QP --> Q["q : (B, H, T, m)"]
    VP --> V["v : (B, H_kv, T, m)"]

    Q --> QROPE["RoPE (仅 q)"]
    QROPE --> Q2["q : (B, H, T, m)"]

    V --> VREP["repeat_kv → (B, H, T, m)"]

    Q2 --> SCORES["scores = q·vᵀ / √m : (B, H, T, T)"]
    VREP --> SCORES

    SCORES --> MASK["scores = scores · mask<br/>(置零未来位置)"]
    MASK --> NORM["Norm(scores) over valid positions<br/>rms / max / l1"]
    NORM --> MATMUL["output = scores · v : (B, H, T, m)"]
    VREP --> MATMUL

    MATMUL --> CONCAT["concat → (B, T, H·m)"]
    CONCAT --> OP["o_proj : H·m → d"]
    OP --> OUT["out : (B, T, d)"]

    VREP -. "past_value" .-> CACHE["past_key_values[i] = v"]
```

## 3. 状态缓存与解码

```mermaid
flowchart LR
    subgraph Prefill["Prefill (T tokens)"]
        P1["token 1"] --> P2["token 2"] --> P3["token 3"] --> PT["token T"]
    end
    PT --> V1["v_T : (B, T, H_kv, m)"]
    V1 --> CACHE["past_key_values[i] = v"]

    subgraph Decode["Decode (1 token/step)"]
        D1["new token"] --> D2["WMB(x, v, use_cache)"]
        D2 --> D3["v_{t+1}"]
    end
    CACHE --> D1
    D3 --> CACHE
```

## 4. 关键设计要点

| 项目 | 说明 |
|------|------|
| 投影 | 只有 `q_proj` 和 `v_proj`，没有 `k_proj` / `k_norm`（v 兼作 key 和 value）|
| 归一化 | `Norm(scores)` 替代 softmax（rms / max / l1，由 `config.wmb_norm` 控制）|
| 位置编码 | 仅 q 应用 RoPE，v 无位置编码 |
| 缓存 | 只缓存 v（past_value），不缓存 key |
| 默认 | `wmb_norm = "rms"`，`use_compile = False` |
| 注意 | 非标准 softmax attention，无法使用 flash attention；未编译时比标准 attention 慢，`torch.compile` 后可追平 |
