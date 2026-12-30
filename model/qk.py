import math
import torch
import torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN
from .model_minimind import RMSNorm, repeat_kv


class QKAttention(nn.Module):
    """QK attention block: standard attention with q/k only (no v), T and d_k
    compressed by 2x, full (non-causal) attention, and a nonlinearity in place
    of softmax.

    Design: the input x is projected to a query q and a key k (no value). The
    key k serves as both the key and the value, so the attention is computed as:

        o = W_o * (act(q k^T / sqrt(d_k/2)) @ k)

    where the sequence dimension T and the head dimension d_k are each
    compressed by 2x during q/k generation (T via averaging adjacent pairs,
    d_k via projecting to d_k/2). After the nonlinearity, the dimensions are
    restored to their original values (d_k/2 -> d_k via a linear layer, T/2 -> T
    via repeat_interleave). There is no causal mask (full attention). The block
    caches only the (compressed) key (past_key), analogous to standard
    attention's past_key_value but without the value.

    Note: no RoPE (consistent with BA); position information is not used.
    """
    def __init__(self, config):
        super().__init__()
        self.n_local_heads = config.qk_heads
        self.n_local_kv_heads = config.qk_kv_heads if config.qk_kv_heads is not None else config.qk_heads
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        self.head_dim = config.qk_dim // self.n_local_heads
        self.head_dim_half = self.head_dim // 2
        self.is_causal = False
        self.q_proj = nn.Linear(config.hidden_size, self.n_local_heads * self.head_dim_half, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.n_local_kv_heads * self.head_dim_half, bias=False)
        self.o_proj = nn.Linear(self.n_local_heads * self.head_dim, config.hidden_size, bias=False)
        self.d_k_proj = nn.Linear(self.head_dim_half, self.head_dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim_half, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim_half, eps=config.rms_norm_eps)
        self.act_fn = ACT2FN[config.hidden_act]
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.dropout = config.dropout

    def _compress_t(self, x):
        # x: (B, T, H, D) -> (B, T//2, H, D); average adjacent pairs
        T = x.shape[1]
        if T % 2 == 1:
            x = torch.cat([x, x[:, -1:, :, :]], dim=1)
        T = x.shape[1]
        return x.view(x.shape[0], T // 2, 2, x.shape[2], x.shape[3]).mean(dim=2)

    def _compress_mask(self, mask):
        # mask: (B, T) -> (B, T//2); max over adjacent pairs
        T = mask.shape[1]
        if T % 2 == 1:
            mask = torch.cat([mask, mask[:, -1:]], dim=1)
        T = mask.shape[1]
        return mask.view(mask.shape[0], T // 2, 2).max(dim=1).values

    def forward(self, x, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        bsz, seq_len, _ = x.shape
        xq = self.q_proj(x).view(bsz, seq_len, self.n_local_heads, self.head_dim_half)
        xk = self.k_proj(x).view(bsz, seq_len, self.n_local_kv_heads, self.head_dim_half)
        xq = self.q_norm(xq)
        xk = self.k_norm(xk)
        if seq_len > 1:
            xq = self._compress_t(xq)
            xk = self._compress_t(xk)
            if attention_mask is not None:
                attention_mask = self._compress_mask(attention_mask)
        if past_key_value is not None:
            xk = torch.cat([past_key_value, xk], dim=1)
        past_key = xk if use_cache else None
        xq = xq.transpose(1, 2)
        xk = repeat_kv(xk, self.n_rep).transpose(1, 2)
        scores = (xq @ xk.transpose(-2, -1)).float() / math.sqrt(self.head_dim_half)
        if attention_mask is not None:
            scores += (1.0 - attention_mask.unsqueeze(1).unsqueeze(2)) * -1e9
        scores = self.act_fn(scores)
        output = self.attn_dropout(scores.type_as(xq)) @ xk
        output = self.d_k_proj(output)
        if seq_len > 1:
            output = torch.repeat_interleave(output, 2, dim=2)
            output = output[:, :, :seq_len, :]
        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)
        output = self.resid_dropout(self.o_proj(output))
        return output, past_key
