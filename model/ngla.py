import torch
import torch.nn.functional as F
from torch import nn
from .model_minimind import RMSNorm


class NGLA(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.hidden_size
        H = config.num_attention_heads
        m = config.ngla_state_dim
        self.H = H
        self.m = m
        self.q_proj = nn.Linear(d, H * m, bias=False)
        self.k_proj = nn.Linear(d, H * m, bias=False)
        self.v_proj = nn.Linear(d, H * m, bias=False)
        self.o_proj = nn.Linear(H * m, d, bias=False)
        self.gate_proj = nn.Linear(d, H)
        self.route_proj = nn.Linear(d, H, bias=False)
        self.out_norm = RMSNorm(d, eps=config.rms_norm_eps)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x, past_state=None, use_cache=False):
        bsz, seq_len, _ = x.shape
        if past_state is None:
            state = torch.zeros(bsz, self.H, self.m, self.m, device=x.device, dtype=x.dtype)
            mu = torch.ones(bsz, self.H, device=x.device, dtype=x.dtype)
        else:
            state, mu = past_state
        xq = self.q_proj(x).view(bsz, seq_len, self.H, self.m)
        xk = self.k_proj(x).view(bsz, seq_len, self.H, self.m)
        xv = self.v_proj(x).view(bsz, seq_len, self.H, self.m)
        gate = torch.sigmoid(self.gate_proj(x))
        route = F.softmax(self.route_proj(x), dim=-1)
        outs = []
        for t in range(seq_len):
            state = gate[:, t].view(bsz, self.H, 1, 1) * state + xk[:, t].unsqueeze(-1) * xv[:, t].unsqueeze(2)
            mu = mu * gate[:, t] + 1
            o = torch.matmul(state, xq[:, t].unsqueeze(-1)).squeeze(-1) / mu.sqrt().view(bsz, self.H, 1)
            out = self.o_proj((o * route[:, t].view(bsz, self.H, 1)).reshape(bsz, -1))
            outs.append(out)
        output = torch.stack(outs, dim=1)
        output = self.resid_dropout(self.out_norm(output))
        present_state = (state, mu) if use_cache else None
        return output, present_state
