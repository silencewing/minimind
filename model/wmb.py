import math
import torch
import torch.nn.functional as F
from torch import nn
from .model_minimind import RMSNorm, apply_rotary_pos_emb, repeat_kv


class WeightModulatedBlock(nn.Module):
    """
    A lightweight, attention-like block in which the input directly modulates
    the network's weights.

    Design: the input x is projected to a query q and a value v (no separate
    key). The value v serves as both the key and the value, so the attention
    is computed as:

        o = W_o * softmax(q v^T / sqrt(d)) v

    This is lighter than standard attention because there is no separate key
    projection (W_k) and no key normalization. The block caches only the value
    (past_value), analogous to standard attention's past_key_value but without
    the key.

    The forward pass uses the standard attention computation (no Python loop
    over the sequence), so it is as fast as standard attention.
    """

    def __init__(self, config):
        super().__init__()
        d = config.hidden_size
        self.num_key_value_heads = config.num_attention_heads if config.num_key_value_heads is None else config.num_key_value_heads
        self.n_local_heads = config.num_attention_heads
        self.n_local_kv_heads = self.num_key_value_heads
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        self.head_dim = config.head_dim
        self.is_causal = True
        self.q_proj = nn.Linear(d, self.n_local_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d, self.n_local_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_local_heads * self.head_dim, d, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.dropout = config.dropout
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention') and config.flash_attn

    def forward(self, x, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        bsz, seq_len, _ = x.shape
        xq, xv = self.q_proj(x), self.v_proj(x)
        xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)
        xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xq = self.q_norm(xq)
        cos, sin = position_embeddings
        xq = apply_rotary_pos_emb(xq, xq, cos, sin)[0]
        if past_key_value is not None:
            xv = torch.cat([past_key_value, xv], dim=1)
        past_value = xv if use_cache else None
        xq = xq.transpose(1, 2)
        xv = repeat_kv(xv, self.n_rep).transpose(1, 2)
        if self.flash and (seq_len > 1) and (not self.is_causal or past_key_value is None) and (attention_mask is None or torch.all(attention_mask == 1)):
            output = F.scaled_dot_product_attention(xq, xv, xv, dropout_p=self.dropout if self.training else 0.0, is_causal=self.is_causal)
        else:
            scores = (xq @ xv.transpose(-2, -1)).float() / math.sqrt(self.head_dim)
            if self.is_causal: scores[:, :, :, -seq_len:] += torch.full((seq_len, seq_len), float("-inf"), device=scores.device).triu(1)
            if attention_mask is not None: scores += (1.0 - attention_mask.unsqueeze(1).unsqueeze(2)) * -1e9
            output = self.attn_dropout(F.softmax(scores, dim=-1).type_as(xq)) @ xv
        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)
        output = self.resid_dropout(self.o_proj(output))
        return output, past_value
