import torch
import triton
import triton.language as tl
from torch import nn
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm


@triton.jit
def _linear(x, weight, scale, out, rows, n: tl.constexpr, k: tl.constexpr):
    # размер плитки и порядок суммирования одинаковы для одного токена и блока
    r = 16 * tl.program_id(0) + tl.arange(0, 16)
    c = 32 * tl.program_id(1) + tl.arange(0, 32)
    acc = tl.zeros((16, 32), dtype=tl.float32)
    for i in range(0, k, 64):
        j = i + tl.arange(0, 64)
        a = tl.load(x + r[:, None] * k + j[None, :], r[:, None] < rows, 0)
        b = tl.load(weight + c[:, None] * k + j[None, :]).to(tl.float16)
        acc = tl.dot(a, tl.trans(b), acc)
    if scale is not None:
        acc *= tl.load(scale + c)[None, :]
    tl.store(out + r[:, None] * n + c[None, :], acc, r[:, None] < rows)


class Linear(nn.Module):
    def __init__(self, layer, quantize=True):
        super().__init__()
        n, k = layer.weight.shape
        if layer.bias is not None or n % 32 or k % 64:
            raise ValueError("expected a bias-free Qwen3 projection with aligned dimensions")
        if quantize:
            # один масштаб на выходной канал
            w = layer.weight.detach().cuda().float()
            scale = w.abs().amax(dim=1).clamp(min=1e-5) / 127
            self.register_buffer("scale", scale)
            self.register_buffer("weight", w.div_(scale[:, None]).round_().to(torch.int8))
        else:
            self.scale = None
            self.weight = layer.weight

    def forward(self, x):
        n, k = self.weight.shape
        rows = x.numel() // k
        out = x.new_empty((*x.shape[:-1], n))
        grid = (triton.cdiv(rows, 16), n // 32)
        _linear[grid](x.contiguous(), self.weight, self.scale, out, rows, n, k,
                      num_warps=2, num_stages=3)
        return out


def prepare_target(model):
    for name, layer in list(model.model.named_modules()):
        if isinstance(layer, nn.Linear):
            model.model.set_submodule(name, Linear(layer))
        elif isinstance(layer, Qwen3RMSNorm):
            norm = nn.RMSNorm(layer.weight.shape, eps=layer.variance_epsilon)
            norm.weight = layer.weight
            model.model.set_submodule(name, norm)

    # выходная проекция делит веса с эмбеддингом
    model.to(device="cuda", dtype=torch.float16)
    model.tie_weights()
    model.lm_head = Linear(model.lm_head, quantize=False)
    return model.eval()
