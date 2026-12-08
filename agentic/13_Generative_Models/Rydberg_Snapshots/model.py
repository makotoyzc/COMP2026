"""Conditional autoregressive transformer for photos: p(x | Delta) = prod_i p(x_i | x_<i, Delta).

Input sequence for N atoms: [START, x_1, ..., x_{N-1}]. Output i is the logit of
p(x_i = 1 | x_<i, Delta). Delta goes through a small MLP and is added to every position.
Written out by hand: causal self-attention, pre-LayerNorm blocks.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

START = 2            # token id; 0 and 1 are the atom values
D_SHIFT, D_SCALE = 1.5, 1.5   # Delta enters as (Delta - 1.5) / 1.5, about [-1.7, 1.7]


class CausalSelfAttention(nn.Module):
    def __init__(self, d, heads, N):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.register_buffer("mask", torch.tril(torch.ones(N, N, dtype=torch.bool)))

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=-1)
        # (B, heads, T, d/heads)
        q, k, v = (t.view(B, T, self.h, d // self.h).transpose(1, 2) for t in (q, k, v))
        att = (q @ k.transpose(-2, -1)) / math.sqrt(d // self.h)
        att = att.masked_fill(~self.mask[:T, :T], float("-inf"))   # atom i sees only atoms < i
        y = F.softmax(att, dim=-1) @ v
        return self.out(y.transpose(1, 2).reshape(B, T, d))


class Block(nn.Module):
    def __init__(self, d, heads, N):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = CausalSelfAttention(d, heads, N)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        x = x + self.att(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class PhotoTransformer(nn.Module):
    def __init__(self, N, d=64, layers=2, heads=4):
        super().__init__()
        self.N = N
        self.tok = nn.Embedding(3, d)
        self.pos = nn.Parameter(torch.zeros(N, d))
        self.cond = nn.Sequential(nn.Linear(1, d), nn.GELU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([Block(d, heads, N) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)
        nn.init.normal_(self.pos, std=0.02)

    def logits(self, x, delta):
        """x: (B, N) 0/1 long tensor, delta: (B,) float. Returns (B, N) logits."""
        B = x.shape[0]
        inp = torch.cat([torch.full((B, 1), START, device=x.device, dtype=x.dtype), x[:, :-1]], 1)
        c = self.cond(((delta - D_SHIFT) / D_SCALE)[:, None])          # (B, d)
        h = self.tok(inp) + self.pos[None] + c[:, None, :]
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.ln(h)).squeeze(-1)

    def log_prob(self, x, delta):
        """log p(x | Delta) for each row, (B,)."""
        z = self.logits(x, delta)
        return -F.binary_cross_entropy_with_logits(z, x.float(), reduction="none").sum(1)

    @torch.no_grad()
    def logq(self, occ, delta):
        """log p(x | Delta) for every row of the 0/1 numpy array occ, as float64 numpy."""
        dev = self.pos.device
        x = torch.tensor(occ, dtype=torch.long, device=dev)
        out = [self.log_prob(x[i:i + 65536], torch.full((len(x[i:i + 65536]),), float(delta), device=dev))
               for i in range(0, len(x), 65536)]
        return torch.cat(out).cpu().double().numpy()

    @torch.no_grad()
    def sample(self, delta, n, generator=None):
        """n photos at one Delta, drawn atom by atom (exact samples of the model)."""
        dev = self.pos.device
        x = torch.zeros(n, self.N, dtype=torch.long, device=dev)
        d = torch.full((n,), float(delta), device=dev)
        for i in range(self.N):
            p1 = torch.sigmoid(self.logits(x, d)[:, i])
            x[:, i] = (torch.rand(n, device=dev, generator=generator) < p1).long()
        return x


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    a = ck["args"]
    m = PhotoTransformer(a["N"], d=a["d"], layers=a["layers"]).to(device)
    m.load_state_dict(ck["state"])
    return m.eval()
