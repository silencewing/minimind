import time
import torch
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

torch.manual_seed(0)

# (name, use_wmb, use_compile)
BLOCKS = [
    ("standard", False, False),
    ("wmb", True, False),
    ("wmb-compile", True, True),
]

HIDDEN = 256
LAYERS = 4
HEADS = 4
KV_HEADS = 2
VOCAB = 100
SEQ = 128
BATCH = 2
WMB_STATE_DIM = 64
ITERS = 10


def make_config(use_wmb, use_compile):
    return MiniMindConfig(
        hidden_size=HIDDEN,
        num_hidden_layers=LAYERS,
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        vocab_size=VOCAB,
        use_wmb=use_wmb,
        wmb_state_dim=WMB_STATE_DIM,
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
    labels = torch.randint(0, VOCAB, (BATCH, SEQ), device=device)

    results = {}
    for name, use_wmb, use_compile in BLOCKS:
        model = MiniMindForCausalLM(make_config(use_wmb, use_compile)).to(device)
        model.eval()
        params = count_params(model)
        t_prefill, t_decode = bench(model, x)
        loss = model(x, labels=labels).loss.item()
        results[name] = (params, t_prefill, t_decode, loss)
        print(f"{name:12s}: params={params:>9,}  prefill={t_prefill:7.2f}ms  "
              f"decode={t_decode:7.2f}ms  loss={loss:.4f}")

    s = results["standard"]
    w = results["wmb"]
    wc = results["wmb-compile"]
    print("\n--- wmb vs standard ---")
    print(f"params : {w[0]:>9,} vs {s[0]:>9,}   (wmb {(1 - w[0] / s[0]) * 100:.1f}% lighter)")
    print(f"prefill: {w[1]:7.2f}ms vs {s[1]:7.2f}ms   (wmb {w[1] / s[1]:.2f}x)")
    print(f"decode : {w[2]:7.2f}ms vs {s[2]:7.2f}ms   (wmb {w[2] / s[2]:.2f}x)")
    print("\n--- wmb-compile vs standard ---")
    print(f"prefill: {wc[1]:7.2f}ms vs {s[1]:7.2f}ms   (wmb-compile {wc[1] / s[1]:.2f}x)")
    print(f"decode : {wc[2]:7.2f}ms vs {s[2]:7.2f}ms   (wmb-compile {wc[2] / s[2]:.2f}x)")
    print(f"loss   : {wc[3]:.4f} vs {s[3]:.4f}")


if __name__ == "__main__":
    main()
