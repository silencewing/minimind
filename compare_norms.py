import time
import torch
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

torch.manual_seed(0)

# (name, use_wmb, wmb_norm, use_compile)
BLOCKS = [
    ("standard", False, None, False),
    ("standard-compile", False, None, True),
    ("wmb-rms", True, "rms", False),
    ("wmb-max", True, "max", False),
    ("wmb-l1", True, "l1", False),
    ("wmb-rms-compile", True, "rms", True),
    ("wmb-max-compile", True, "max", True),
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


def make_config(use_wmb, wmb_norm, use_compile):
    return MiniMindConfig(
        hidden_size=HIDDEN,
        num_hidden_layers=LAYERS,
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        vocab_size=VOCAB,
        use_wmb=use_wmb,
        wmb_state_dim=WMB_STATE_DIM,
        wmb_norm=wmb_norm,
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


def check_correctness(model, x):
    with torch.no_grad():
        out = model(x, use_cache=True)
        out_prefix = model(x[:, :7], use_cache=True)
        out_last = model(x[:, 7:], past_key_values=out_prefix.past_key_values, use_cache=True)
    return (out.logits[:, -1, :] - out_last.logits[:, -1, :]).abs().max().item()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}  (hidden={HIDDEN}, layers={LAYERS}, seq={SEQ}, batch={BATCH})")
    x = torch.randint(0, VOCAB, (BATCH, SEQ), device=device)
    labels = torch.randint(0, VOCAB, (BATCH, SEQ), device=device)

    results = {}
    for name, use_wmb, wmb_norm, use_compile in BLOCKS:
        model = MiniMindForCausalLM(make_config(use_wmb, wmb_norm, use_compile)).to(device)
        model.eval()
        params = count_params(model)
        t_prefill, t_decode = bench(model, x)
        loss = model(x, labels=labels).loss.item()
        diff = check_correctness(model, x)
        results[name] = (params, t_prefill, t_decode, loss, diff)
        print(f"{name:16s}: params={params:>9,}  prefill={t_prefill:7.2f}ms  "
              f"decode={t_decode:7.2f}ms  loss={loss:.4f}  corr_diff={diff:.2e}")

    s = results["standard"]
    sc = results["standard-compile"]
    print("\n--- vs standard (uncompiled) ---")
    for name in ["wmb-rms", "wmb-max", "wmb-l1", "wmb-rms-compile", "wmb-max-compile"]:
        p, tp, td, loss, diff = results[name]
        print(f"{name:16s}: params {(1 - p / s[0]) * 100:+5.1f}%  "
              f"prefill {tp / s[1]:.2f}x  decode {td / s[2]:.2f}x  loss {loss:.4f}  corr_diff {diff:.2e}")
    print("\n--- vs standard-compile (compiled vs compiled) ---")
    for name in ["wmb-rms", "wmb-max", "wmb-l1", "wmb-rms-compile", "wmb-max-compile"]:
        p, tp, td, loss, diff = results[name]
        print(f"{name:16s}: params {(1 - p / sc[0]) * 100:+5.1f}%  "
              f"prefill {tp / sc[1]:.2f}x  decode {td / sc[2]:.2f}x  loss {loss:.4f}  corr_diff {diff:.2e}")


if __name__ == "__main__":
    main()
