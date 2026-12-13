import math

import torch
from torch import nn
from torch.nn import functional as F


def norm(cfg):
    cls = nn.RMSNorm if cfg["norm"] == "rms" else nn.LayerNorm
    return cls(cfg["width"], eps=1e-5)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg["width"]
        self.heads = cfg["heads"]
        self.qk_norm = cfg["qk_norm"]
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)

    def forward(self, x, stats):
        b, t, d = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        if self.qk_norm:
            q = F.rms_norm(q, (q.size(-1),), eps=1e-5)
            k = F.rms_norm(k, (k.size(-1),), eps=1e-5)
        if stats is not None:
            with torch.no_grad():
                dots = q[0] @ k[0].transpose(-1, -2) / math.sqrt(q.size(-1))
                mask = torch.ones(t, t, device=x.device, dtype=torch.bool).tril()
                stats["logit_ms"].append(dots.float().square().masked_fill(~mask, 0).sum()
                                         / (self.heads * t * (t + 1) // 2))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(a.transpose(1, 2).reshape(b, t, d))


class FFN(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gated = cfg["activation"] == "swiglu"
        d, h = cfg["width"], cfg["ffn"]
        self.up = nn.Linear(d, 2 * h if self.gated else h, bias=False)
        self.down = nn.Linear(h, d, bias=False)

    def forward(self, x):
        x = self.up(x)
        if self.gated:
            gate, value = x.chunk(2, dim=-1)
            x = F.silu(gate) * value
        else:
            x = F.relu(x).square()
        return self.down(x)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.pre = cfg["pre_norm"]
        self.attn = Attention(cfg)
        self.ffn = FFN(cfg)
        self.n1, self.n2 = norm(cfg), norm(cfg)

    def forward(self, x, stats):
        if self.pre:
            x = x + self.attn(self.n1(x), stats)
            x = x + self.ffn(self.n2(x))
        else:
            x = self.n1(x + self.attn(x, stats))
            x = self.n2(x + self.ffn(x))
        if stats is not None:
            stats["activation_ms"].append(x[0].detach().float().square().mean())
        return x


class Transformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.embedding = nn.Embedding(cfg["vocab"], cfg["width"])
        self.position = nn.Embedding(cfg["context"], cfg["width"])
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg["layers"]))
        self.final = norm(cfg) if cfg["pre_norm"] else nn.Identity()
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, tokens, stats=None):
        x = self.embedding(tokens) + self.position.weight[:tokens.size(1)]
        for block in self.blocks:
            x = block(x, stats)
        return F.linear(self.final(x), self.embedding.weight)
