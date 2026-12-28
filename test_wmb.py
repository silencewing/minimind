import torch
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from model import WeightModulatedBlock, LogLinearLoss

torch.manual_seed(0)

# ---------------------------------------------------------------------------
# WMB block: small config, verify it runs inside the MiniMind framework
# ---------------------------------------------------------------------------
config = MiniMindConfig(
    hidden_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=100,
    use_wmb=True,
    wmb_state_dim=32,
)
model = MiniMindForCausalLM(config)
model.eval()

# 1. prefill forward
x = torch.randint(0, 100, (2, 8))
with torch.no_grad():
    out = model(x, use_cache=True)
assert out.logits.shape == (2, 8, 100), out.logits.shape
assert torch.isfinite(out.logits).all()
print("1. WMB prefill OK, logits:", tuple(out.logits.shape))

# 2. decode step with cached state
with torch.no_grad():
    out2 = model(x[:, -1:], past_key_values=out.past_key_values, use_cache=True)
assert out2.logits.shape == (2, 1, 100), out2.logits.shape
assert torch.isfinite(out2.logits).all()
print("2. WMB decode OK, logits:", tuple(out2.logits.shape))

# 3. loss (training mode, no cache)
labels = torch.randint(0, 100, (2, 8))
out3 = model(x, labels=labels)
assert out3.loss is not None and torch.isfinite(out3.loss)
print("3. WMB loss OK:", out3.loss.item())

# 4. generate (no early stop)
ids = model.generate(x, max_new_tokens=10, do_sample=False, eos_token_id=None)
assert ids.shape == (2, 18), ids.shape
print("4. WMB generate OK:", tuple(ids.shape))

# 5. correctness: cached decode of last token matches prefill output
with torch.no_grad():
    out_prefix = model(x[:, :7], use_cache=True)
    out_last = model(x[:, 7:], past_key_values=out_prefix.past_key_values, use_cache=True)
diff = (out.logits[:, -1, :] - out_last.logits[:, -1, :]).abs().max().item()
assert diff < 1e-4, f"state mismatch! diff={diff}"
print(f"5. WMB correctness OK (max diff={diff:.2e})")

# 6. multi-step decode
with torch.no_grad():
    state = out.past_key_values
    for _ in range(3):
        nxt = torch.randint(0, 100, (2, 1))
        o = model(nxt, past_key_values=state, use_cache=True)
        assert torch.isfinite(o.logits).all()
        state = o.past_key_values
print("6. WMB multi-step decode OK")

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

# 8. WMB is lighter than standard attention (param count)
n_wmb = sum(p.numel() for p in model.parameters())
n_std = sum(p.numel() for p in model2.parameters())
assert n_wmb < n_std, f"WMB not lighter: wmb={n_wmb} std={n_std}"
print(f"8. params: WMB={n_wmb:,} standard={n_std:,} (WMB lighter)")

# ---------------------------------------------------------------------------
# LogLinearLoss: verify the mathematical properties
# ---------------------------------------------------------------------------
loss_fn = LogLinearLoss()

# 9. linear for small errors
small = torch.tensor([0.01, 0.05, 0.1])
l_small = loss_fn(small, torch.zeros_like(small))
# log(1+x) ~= x for small x
assert torch.allclose(l_small, torch.log1p(small).mean(), atol=1e-6)
# check it's close to the linear |e|
linear = small.abs().mean()
assert abs(l_small.item() - linear.item()) < 0.05, "should be ~linear for small errors"
print(f"9. LogLinearLoss small-error OK (loss={l_small.item():.4f}, linear={linear.item():.4f})")

# 10. logarithmic for large errors
large = torch.tensor([100.0, 1000.0, 10000.0])
l_large = loss_fn(large, torch.zeros_like(large))
import math
log_ref = torch.tensor([math.log(1 + v) for v in large]).mean()
assert torch.allclose(l_large, log_ref, atol=1e-6)
# check it grows much slower than linear
linear_large = large.abs().mean()
assert l_large.item() < linear_large.item() * 0.5, "should be sub-linear for large errors"
print(f"10. LogLinearLoss large-error OK (loss={l_large.item():.4f}, linear={linear_large.item():.4f})")

# 11. bounded gradient: |L'(e)| = 1/(1+|e|) <= 1 (the .mean() scales by 1/n)
e = torch.tensor([0.1, 1.0, 10.0, 100.0, 1000.0], requires_grad=True)
l = loss_fn(e, torch.zeros_like(e))
l.backward()
assert e.grad.abs().max().item() <= 1.0 + 1e-6, f"gradient not bounded: {e.grad.abs().max().item()}"
expected = (1.0 / (1.0 + e.abs())) / e.numel()
assert torch.allclose(e.grad.abs(), expected, atol=1e-5), "gradient mismatch"
print(f"11. LogLinearLoss bounded gradient OK (max grad={e.grad.abs().max().item():.4f})")

# 12. loss_type integration into the model
config3 = MiniMindConfig(
    hidden_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=100,
    loss_type="log_linear",
)
model3 = MiniMindForCausalLM(config3)
out5 = model3(x, labels=labels)
assert out5.loss is not None and torch.isfinite(out5.loss)
print(f"12. LogLinearLoss integration OK (loss={out5.loss.item():.4f})")

print("ALL WMB + LOSS SMOKE TESTS PASSED")
