# BA 架构示意图

BA（BottleneckAttention）是 MiniMind 中替代标准 Attention 的轻量注意力模块。核心思想：把输入分别投影到 query `q` 和 value `v`（**没有单独的 key**），`v` 同时充当 key 和 value，注意力分数计算为 `q·vᵀ`。用**非线性**替代 softmax，再用**T 无关的 masked mean 池化**把序列维度归约到标量，接一个 `Linear(1, d_k)` 回到 `d_k`，最后 `o_proj` 回到输入维度。相比标准 MHA：没有 softmax、没有单独的 key 投影、没有与 v 的矩阵乘，因此参数更轻。

> 注意：归约采用 T 无关的 masked mean 池化 + `Linear(1, d_k)`，因此**没有固定序列长度上限**，任意总长度（past + current）都支持。

## 1. MiniMindBlock 集成（顶层）

```mermaid
flowchart LR
    subgraph Block["MiniMindBlock"]
        X["hidden_states"] --> LN1["input_layernorm (RMSNorm)"]
        LN1 --> BR{"config.use_ngla ?"}
        BR -->|True| NGLA["NGLA(x, past_state, use_cache)"]
        BR -->|False| BR2{"config.use_wmb ?"}
        BR2 -->|True| WMB["WMB(x, past_value, use_cache)"]
        BR2 -->|False| BR3{"config.use_ba ?"}
        BR3 -->|True| BA["BA(x, pos_emb, past_value, use_cache, mask)"]
        BR3 -->|False| ATT["Attention(x, pos_emb, past_kv, use_cache, mask)"]
        NGLA --> H1["hidden_states"]
        WMB --> H1
        BA --> H1
        ATT --> H1
        H1 --> RES[+ residual]
        RES --> LN2["post_attention_layernorm (RMSNorm)"]
        LN2 --> MLP["MLP / MOEFeedForward"]
        MLP --> OUT["hidden_states (out)"]
    end
    NGLA -. "present_state = (S, mu)" .-> CACHE["past_key_values[i]"]
    WMB -. "present_value = xv" .-> CACHE
    BA -. "present_value = xv" .-> CACHE
    ATT -. "present_kv = (xk, xv)" .-> CACHE
```

## 2. BA 前向

```mermaid
flowchart TB
    X["x : (B, T, d)"] --> QP["q_proj : d → H·d_k"]
    X --> VP["v_proj : d → H_kv·d_k"]

    QP --> Q["q : (B, H, T, d_k)"]
    VP --> V["v : (B, H_kv, T, d_k)"]

    V --> VN["v_norm (RMSNorm d_k)"]
    VN --> V2["v : (B, H_kv, T, d_k)"]
    V2 --> CAT["cat [past_value, v] → (B, H_kv, T_total, d_k)"]
    CAT --> VREP["repeat_kv → (B, H, T_total, d_k)"]
    Q --> QREP["q : (B, H, T, d_k)"]

    QREP --> SCORES["scores = q·vᵀ / √d_k : (B, H, T, T_total)"]
    VREP --> SCORES
    SCORES --> MASK["scores = scores · mask<br/>(因果 + attention_mask)"]
    MASK --> ACT["scores = act_fn(scores)<br/>(非线性, 默认 silu)"]
    ACT --> VC["valid_count = mask.sum(-1) + ε : (B, H, T, 1)"]
    ACT --> POOL["masked mean = scores.sum(-1) / valid_count : (B, H, T, 1)"]
    POOL --> LIN["score_linear : 1 → d_k"]
    LIN --> CONCAT["concat → (B, T, H·d_k)"]
    CONCAT --> OP["o_proj : H·d_k → d"]
    OP --> OUT["out : (B, T, d)"]

    V2 -. "past_value" .-> CACHE["past_key_values[i] = xv"]
```

## 3. 状态缓存与解码

```mermaid
flowchart LR
    subgraph Prefill["Prefill (T tokens)"]
        P1["token 1"] --> P2["token 2"] --> P3["token 3"] --> PT["token T"]
    end
    PT --> V1["xv_T : (B, T, H_kv, d_k)"]
    V1 --> CACHE["past_key_values[i] = xv"]

    subgraph Decode["Decode (1 token/step)"]
        D1["new token"] --> D2["BA(x, pos_emb, past_value, use_cache)"]
        D2 --> D3["xv_{t+1}"]
    end
    CACHE --> D1
    D3 --> CACHE
```

## 4. 关键设计要点

| 项目 | 说明 |
|------|------|
| 投影 | `q_proj` (d→H·d_k) + `v_proj` (d→H_kv·d_k) + `score_linear` (1→d_k) + `o_proj` (H·d_k→d)，共 4 个线性层 |
| 注意力 | `q·vᵀ`（v 兼作 key 与 value），非线性替代 softmax，masked mean 池化 + `Linear(1, d_k)` 归约到 d_k；无单独的 key 投影、无与 v 的矩阵乘 |
| 位置编码 | 无 RoPE（位置信息仅来自因果 mask） |
| 缓存 | 仅缓存 `xv`（past_value），比标准 MHA 的 KV cache 更轻 |
| 默认 | `ba_dim = hidden_size // 2`，`ba_heads = num_attention_heads`，`ba_kv_heads = num_key_value_heads` |
| 约束 | 无固定序列长度上限（T 无关归约）；`score_linear` 参数与序列长度无关 |
