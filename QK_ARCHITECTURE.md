# QK Attention Block — Architecture

QK attention: standard attention with **q/k only (no v)**, **T and d_k compressed 2x**,
**full (non-causal) attention**, and a **nonlinearity in place of softmax**.

The key `k` serves as both the key and the value, so the attention is:

    o = W_o · ( act( q·kᵀ / √(d_k/2) ) · k )

## Data flow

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

## Projections

| layer | shape |
|---|---|
| `q_proj` | `d → H·d_k/2` |
| `k_proj` | `d → H_kv·d_k/2` |
| `o_proj` | `H·d_k → d` |
| `d_k_proj` | `d_k/2 → d_k` |
| `q_norm` / `k_norm` | `RMSNorm(d_k/2)` |

where `d_k = qk_dim // qk_heads`, `d_k/2 = d_k // 2`.

## Design notes

- **No value projection** — `k` is used as both key and value.
- **T compressed 2x** — adjacent pairs averaged (`_compress_t`); odd `T` is padded by repeating the last token.
- **d_k compressed 2x** — projections output `d_k/2`; restored to `d_k` via `d_k_proj` after the nonlinearity.
- **No softmax** — `act_fn` (e.g. silu) replaces it.
- **No causal mask, no RoPE** — full attention, position-agnostic (consistent with BA).
- **Cache** — only the compressed key `xk` (no value). Prefill compresses; decode does not re-compress.
- **Odd-length handling** — after `repeat_interleave` the output is truncated back to `seq_len`.
