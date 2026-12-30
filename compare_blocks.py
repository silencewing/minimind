import time
import argparse
import torch
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

torch.manual_seed(0)

# (name, extra config kwargs)
BLOCKS = [
    ("standard", {}),
    ("ba",       {"use_ba": True}),
    ("wmb",      {"use_wmb": True}),
    ("ngla",     {"use_ngla": True}),
    ("qk",       {"use_qk": True}),
]


def make_config(args, extra):
    cfg = dict(
        hidden_size=args.hidden_size,
        num_hidden_layers=args.layers,
        num_attention_heads=args.heads,
        num_key_value_heads=args.kv_heads,
        vocab_size=args.vocab,
    )
    cfg.update(extra)
    return MiniMindConfig(**cfg)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def bench(model, x, iters):
    with torch.no_grad():
        for _ in range(3):
            model(x, use_cache=True)
        past = model(x, use_cache=True).past_key_values
        for _ in range(3):
            model(x[:, -1:], past_key_values=past, use_cache=True)
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(iters):
            model(x, use_cache=True)
    t_prefill = (time.perf_counter() - t0) / iters * 1000
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(iters):
            model(x[:, -1:], past_key_values=past, use_cache=True)
    t_decode = (time.perf_counter() - t0) / iters * 1000
    return t_prefill, t_decode


def main():
    parser = argparse.ArgumentParser(description="Compare all attention blocks (benchmark)")
    parser.add_argument("--hidden_size", type=int, default=256, help="隐藏层维度")
    parser.add_argument("--layers", type=int, default=4, help="隐藏层数量")
    parser.add_argument("--heads", type=int, default=4, help="注意力头数")
    parser.add_argument("--kv_heads", type=int, default=2, help="KV头数")
    parser.add_argument("--vocab", type=int, default=100, help="词表大小")
    parser.add_argument("--seq", type=int, default=128, help="序列长度")
    parser.add_argument("--batch", type=int, default=2, help="batch size")
    parser.add_argument("--iters", type=int, default=10, help="基准迭代次数")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}  (hidden={args.hidden_size}, layers={args.layers}, seq={args.seq}, "
          f"batch={args.batch}, heads={args.heads}, kv_heads={args.kv_heads})")
    x = torch.randint(0, args.vocab, (args.batch, args.seq), device=device)
    labels = torch.randint(0, args.vocab, (args.batch, args.seq), device=device)

    results = {}
    for name, extra in BLOCKS:
        model = MiniMindForCausalLM(make_config(args, extra)).to(device)
        model.eval()
        params = count_params(model)
        t_prefill, t_decode = bench(model, x, args.iters)
        loss = model(x, labels=labels).loss.item()
        results[name] = (params, t_prefill, t_decode, loss)
        print(f"{name:10s}: params={params:>9,}  prefill={t_prefill:8.2f}ms  "
              f"decode={t_decode:8.2f}ms  loss={loss:.4f}")

    s = results["standard"]
    print("\n--- vs standard (uncompiled) ---")
    for name in ["ba", "wmb", "ngla", "qk"]:
        p, tp, td, loss = results[name]
        print(f"{name:10s}: params {(1 - p / s[0]) * 100:+5.1f}%  "
              f"prefill {tp / s[1]:.2f}x  decode {td / s[2]:.2f}x  loss {loss:.4f}")


if __name__ == "__main__":
    main()
