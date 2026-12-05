import torch
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from model import NGLA

torch.manual_seed(0)

# 小配置，验证 NGLA 能在当前框架里跑起来
config = MiniMindConfig(
    hidden_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=100,
    use_ngla=True,
    ngla_state_dim=32,
)
model = MiniMindForCausalLM(config)
model.eval()

# 1. prefill 前向
x = torch.randint(0, 100, (2, 8))
with torch.no_grad():
    out = model(x, use_cache=True)
assert out.logits.shape == (2, 8, 100), out.logits.shape
assert torch.isfinite(out.logits).all()
print("1. prefill OK, logits:", tuple(out.logits.shape))

# 2. 带缓存状态的解码步
with torch.no_grad():
    out2 = model(x[:, -1:], past_key_values=out.past_key_values, use_cache=True)
assert out2.logits.shape == (2, 1, 100), out2.logits.shape
assert torch.isfinite(out2.logits).all()
print("2. decode OK, logits:", tuple(out2.logits.shape))

# 3. loss（训练模式，无缓存）
labels = torch.randint(0, 100, (2, 8))
out3 = model(x, labels=labels)
assert out3.loss is not None and torch.isfinite(out3.loss)
print("3. loss OK:", out3.loss.item())

# 4. generate（关闭早停）
ids = model.generate(x, max_new_tokens=10, do_sample=False, eos_token_id=None)
assert ids.shape == (2, 18), ids.shape
print("4. generate OK:", tuple(ids.shape))

# 5. 标准 Attention 路径不受影响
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
print("5. standard attention OK")

# 6. 正确性：缓存状态解码的最后 token 应与 prefill 输出一致
with torch.no_grad():
    out_prefix = model(x[:, :7], use_cache=True)
    out_last = model(x[:, 7:], past_key_values=out_prefix.past_key_values, use_cache=True)
diff = (out.logits[:, -1, :] - out_last.logits[:, -1, :]).abs().max().item()
assert diff < 1e-4, f"state mismatch! diff={diff}"
print(f"6. correctness OK (max diff={diff:.2e})")

# 7. 多步解码
with torch.no_grad():
    state = out.past_key_values
    for _ in range(3):
        nxt = torch.randint(0, 100, (2, 1))
        o = model(nxt, past_key_values=state, use_cache=True)
        assert torch.isfinite(o.logits).all()
        state = o.past_key_values
print("7. multi-step decode OK")

n_ngla = sum(p.numel() for p in model.parameters())
n_std = sum(p.numel() for p in model2.parameters())
print(f"8. params: NGLA={n_ngla:,} standard={n_std:,}")

print("ALL SMOKE TESTS PASSED")
