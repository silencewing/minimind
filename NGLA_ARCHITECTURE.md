# NGLA 架构示意图

## 1. MiniMindBlock 集成（顶层）

```mermaid
flowchart LR
    subgraph Block["MiniMindBlock"]
        X["hidden_states"] --> LN1["input_layernorm (RMSNorm)"]
        LN1 --> BR{"config.use_ngla ?"}
        BR -->|True| NGLA["NGLA(x, past_state, use_cache)"]
        BR -->|False| ATT["Attention(x, pos_emb, past_kv, use_cache, mask)"]
        NGLA --> H1["hidden_states"]
        ATT --> H1
        H1 --> RES[+ residual]
        RES --> LN2["post_attention_layernorm (RMSNorm)"]
        LN2 --> MLP["MLP / MOEFeedForward"]
        MLP --> OUT["hidden_states (out)"]
    end
    NGLA -. "present_state = (S, mu)" .-> CACHE["past_key_values[i]"]
    ATT -. "present_kv = (xk, xv)" .-> CACHE
```

## 2. NGLA 前向（单 token 循环）

```mermaid
flowchart TB
    X["x_t : (B, d)"] --> QP["q_proj : d → H·m"]
    X --> KP["k_proj : d → H·m"]
    X --> VP["v_proj : d → H·m"]
    X --> GP["gate_proj : d → H  (+bias)"]
    X --> RP["route_proj : d → H  (no bias)"]

    QP --> Q["q_t : (B, H, m)"]
    KP --> K["k_t : (B, H, m)"]
    VP --> V["v_t : (B, H, m)"]
    GP --> G["g_t = σ(W_g x_t + b) : (B, H)"]
    RP --> R["r_t = softmax(W_r x_t) : (B, H)"]

    subgraph State["Recurrent State (per head)"]
        S["S_h : (B, H, m, m)"]
        MU["mu_h : (B, H)"]
    end

    G -->|decay| S
    K -->|outer| S
    V -->|outer| S
    S -->|S ← g·S + k⊗v| S
    G -->|mu ← g·mu + 1| MU

    S --> OQ["o_h = S_h @ q_t : (B, H, m)"]
    MU --> OQ
    OQ -->|÷ √mu_h| ON["o_h : (B, H, m)"]
    R -->|× r_t| ON
    ON --> CAT["concat → (B, H·m)"]
    CAT --> NORM["RMSNorm (H·m)"]
    NORM --> OP["o_proj : H·m → d"]
    OP --> OUT["out_t : (B, d)"]
```

## 3. 状态缓存与解码

```mermaid
flowchart LR
    subgraph Prefill["Prefill (T tokens)"]
        P1["token 1"] --> P2["token 2"] --> P3["token 3"] --> PT["token T"]
    end
    PT --> S1["S_T : (B, H, m, m)"]
    PT --> M1["mu_T : (B, H)"]
    S1 --> CACHE["past_key_values[i] = (S, mu)"]
    M1 --> CACHE

    subgraph Decode["Decode (1 token/step)"]
        D1["new token"] --> D2["NGLA(x, (S, mu), use_cache)"]
        D2 --> D3["S_{t+1}, mu_{t+1}"]
    end
    CACHE --> D1
    D3 --> CACHE
```

## 4. 关键设计要点

| 项目 | 说明 |
|------|------|
| 状态 | `S_h ∈ ℝ^{m×m}`（rank-1 写入 + 输入门控衰减），`mu_h` 为 running mass |
| 门控 | `g_{h,t} = σ(W_g x_t + b_h)`，`r = softmax(W_r x_t)` |
| 归一化 | per-head 除以 `√mu_h`，最终 RMSNorm |
| 位置编码 | NGLA 不需要 RoPE / attention_mask |
| 缓存 | `(S, mu)` 替代 KV cache，decode 状态 O(H·m²) 与 T 无关 |
| 默认 | `ngla_state_dim = head_dim`（total = hidden_size） |
