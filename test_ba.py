import torch
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

torch.manual_seed(0)

# ---------------------------------------------------------------------------
# BottleneckAttention block: small config, verify it runs inside the MiniMind framework
# ---------------------------------------------------------------------------
config = MiniMindConfig(
    hidden_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=100,
    use_ba=True,
    ba_dim=64,
)
model = MiniMindForCausalLM(config)
model.eval()

# 1. prefill forward
x = torch.randint(0, 100, (2, 8))
with torch.no_grad():
    out = model(x, use_cache=True)
assert out.logits.shape == (2, 8, 100), out.logits.shape
assert torch.isfinite(out.logits).all()
print("1. BA prefill OK, logits:", tuple(out.logits.shape))

# 2. decode step with cached state
with torch.no_grad():
    out2 = model(x[:, -1:], past_key_values=out.past_key_values, use_cache=True)
assert out2.logits.shape == (2, 1, 100), out2.logits.shape
assert torch.isfinite(out2.logits).all()
print("2. BA decode OK, logits:", tuple(out2.logits.shape))

# 3. loss (training mode, no cache)
labels = torch.randint(0, 100, (2, 8))
out3 = model(x, labels=labels)
assert out3.loss is not None and torch.isfinite(out3.loss)
print("3. BA loss OK:", out3.loss.item())

# 4. generate (no early stop)
ids = model.generate(x, max_new_tokens=10, do_sample=False, eos_token_id=None)
assert ids.shape == (2, 18), ids.shape
print("4. BA generate OK:", tuple(ids.shape))

# 5. correctness: cached decode of last token matches prefill output
with torch.no_grad():
    out_prefix = model(x[:, :7], use_cache=True)
    out_last = model(x[:, 7:], past_key_values=out_prefix.past_key_values, use_cache=True)
diff = (out.logits[:, -1, :] - out_last.logits[:, -1, :]).abs().max().item()
assert diff < 1e-4, f"state mismatch! diff={diff}"
print(f"5. BA correctness OK (max diff={diff:.2e})")

# 6. multi-step decode
with torch.no_grad():
    state = out.past_key_values
    for _ in range(3):
        nxt = torch.randint(0, 100, (2, 1))
        o = model(nxt, past_key_values=state, use_cache=True)
        assert torch.isfinite(o.logits).all()
        state = o.past_key_values
print("6. BA multi-step decode OK")

# 7. standard attention path is unaffected
config2 = MiniMindConfig(
    hidden_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=100,
)
model2 = MiniMindForCausalLM(config2)
model2.eval()
with torch.no_grad():
    out4 = model2(x, use_cache=True)
assert out4.logits.shape == (2, 8, 100)
print("7. standard attention OK")

# 8. BA is lighter than standard attention (param count)
n_ba = sum(p.numel() for p in model.parameters())
n_std = sum(p.numel() for p in model2.parameters())
assert n_ba < n_std, f"BA not lighter: ba={n_ba} std={n_std}"
print(f"8. params: BA={n_ba:,} standard={n_std:,} (BA lighter)")

print("ALL BA SMOKE TESTS PASSED")
