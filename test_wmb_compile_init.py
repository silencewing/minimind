import torch
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

torch.manual_seed(0)

config = MiniMindConfig(
    hidden_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=100,
    use_wmb=True,
    wmb_state_dim=32,
    use_compile=True,
)
model = MiniMindForCausalLM(config)
model.eval()

x = torch.randint(0, 100, (2, 8))
labels = torch.randint(0, 100, (2, 8))

# prefill
out = model(x, use_cache=True)
assert out.logits.shape == (2, 8, 100), out.logits.shape
assert torch.isfinite(out.logits).all()
print("1. compiled prefill OK")

# decode
out2 = model(x[:, -1:], past_key_values=out.past_key_values, use_cache=True)
assert out2.logits.shape == (2, 1, 100), out2.logits.shape
print("2. compiled decode OK")

# loss
out3 = model(x, labels=labels)
assert out3.loss is not None and torch.isfinite(out3.loss)
print("3. compiled loss OK:", out3.loss.item())

# generate
out4 = model.generate(x, max_new_tokens=10)
assert out4.shape == (2, 18), out4.shape
print("4. compiled generate OK:", tuple(out4.shape))

print("ALL COMPILED-INIT TESTS PASSED")
