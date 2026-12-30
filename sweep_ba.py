import time
import torch
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

torch.manual_seed(0)

# (name, ba_dim, ba_heads, ba_kv_heads, use_compile)
BLOCKS = [
    ("standard", None, None, None, False),
    ("standard-compile", None, None, None, True),
    ("ba-128-4", 128, 4, 2, False),
    ("ba-128-4-c", 128, 4, 2, True),
    ("ba-128-2", 128, 2, 1, False),
    ("ba-128-2-c", 128, 2, 1, True),
]

HIDDEN = 256
LAYERS = 4
HEADS = 4
KV_HEADS = 2
VOCAB = 100
SEQ = 128
BATCH = 2
ITERS = 10


def make_config(ba_dim, ba_heads, ba_kv_heads, use_compile):
    return MiniMindConfig(
        hidden_size=HIDDEN,
        num_hidden_layers=LAYERS,
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        vocab_size=VOCAB,
        use_ba=ba_dim is not None,
        ba_dim=ba_dim,
        ba_heads=ba_heads,
        ba_kv_heads=ba_kv_heads,
        use_compile=use_compile,
    )


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def bench(model, x):
    with torch.no_grad():
        for _ in range(3):
            model(x, use_cache=True)
        past = model(x, use_cache=True).past_key_values
        for _ in range(3):
            model(x[:, -1:], past_key_values=past, use_cache=True)
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(ITERS):
            model(x, use_cache=True)
    t_prefill = (time.perf_counter() - t0) / ITERS * 1000
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(ITERS):
            model(x[:, -1:], past_key_values=past, use_cache=True)
    t_decode = (time.perf_counter() - t0) / ITERS * 1000
    return t_prefill, t_decode


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}  (hidden={HIDDEN}, layers={LAYERS}, seq={SEQ}, batch={BATCH})")
    x = torch.randint(0, VOCAB, (BATCH, SEQ), device=device)

    results = {}
    for name, ba_dim, ba_heads, ba_kv_heads, use_compile in BLOCKS:
        model = MiniMindForCausalLM(make_config(ba_dim, ba_heads, ba_kv_heads, use_compile)).to(device)
        model.eval()
        params = count_params(model)
        t_prefill, t_decode = bench(model, x)
        results[name] = (params, t_prefill, t_decode)
        hd = (ba_dim // ba_heads) if ba_dim is not None else None
        print(f"{name:16s}: params={params:>9,}  prefill={t_prefill:7.2f}ms  decode={t_decode:7.2f}ms  head_dim_k={hd}")

    s = results["standard"]
    sc = results["standard-compile"]
    print("\n--- vs standard (uncompiled) ---")
    for name in ["ba-128-4", "ba-128-2"]:
        p, tp, td = results[name]
        print(f"{name:16s}: params {(1 - p / s[0]) * 100:+5.1f}%  prefill {tp / s[1]:.2f}x  decode {td / s[2]:.2f}x")
    print("\n--- vs standard-compile (compiled vs compiled) ---")
    for name in ["ba-128-4-c", "ba-128-2-c"]:
        p, tp, td = results[name]
        print(f"{name:16s}: params {(1 - p / sc[0]) * 100:+5.1f}%  prefill {tp / sc[1]:.2f}x  decode {td / sc[2]:.2f}x")


if __name__ == "__main__":
    main()
