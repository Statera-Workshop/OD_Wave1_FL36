"""
Parameter-efficient adaptation for the CNN detector: LoRA, QLoRA (LoRA over a frozen 4-bit base), BitFit.

LoRA for a k x k convolution (as in loralib's ConvLoRA idea): delta(x) = B(A(x)) * alpha / r with
A = Conv2d(in, r, k, same stride / padding), B = Conv2d(r, out, 1), B initialised to zero, so training starts
from the base model exactly. Applied to every nn.Conv2d (backbone, heads); the DCN and transposed convolutions
stay frozen. QLoRA here = the frozen base weights are replaced by simulated 4-bit (symmetric, per output channel)
weights before LoRA is added; it is not the NF4 / double-quantisation of the QLoRA paper (recorded as such).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from quant import fq_weight


class LoRAConv2d(nn.Module):
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base = base
        self.scale = alpha / r
        self.A = nn.Conv2d(base.in_channels, r, base.kernel_size, base.stride, base.padding, base.dilation, bias=False)
        self.B = nn.Conv2d(r, base.out_channels, 1, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)

    def forward(self, x):
        return self.base(x) + self.B(self.A(x)) * self.scale


def apply_lora(model, r=8, alpha=16, base_bits=None):
    """Freeze everything, wrap every groups==1 Conv2d with LoRA. base_bits=4 -> QLoRA-style frozen 4-bit base."""
    for p in model.parameters():
        p.requires_grad_(False)
    n = 0

    def visit(mod):
        nonlocal n
        for name, child in list(mod.named_children()):
            if isinstance(child, nn.Conv2d) and child.groups == 1:
                if base_bits:
                    with torch.no_grad():
                        child.weight.copy_(fq_weight(child.weight, base_bits, 0))
                setattr(mod, name, LoRAConv2d(child, r, alpha))
                n += 1
            else:
                visit(child)
    visit(model)
    if base_bits:   # the DCN / transposed conv weights are also stored at 4 bit in the frozen base
        for m in model.modules():
            if type(m).__name__ == "DCN":
                with torch.no_grad():
                    m.weight.copy_(fq_weight(m.weight, base_bits, 0))
            elif isinstance(m, nn.ConvTranspose2d):
                with torch.no_grad():
                    m.weight.copy_(fq_weight(m.weight, base_bits, 1))
    trainable = [p for n_, p in model.named_parameters() if ".A." in n_ or ".B." in n_]
    for p in trainable:
        p.requires_grad_(True)
    return n, trainable


def apply_bitfit(model):
    """Only bias terms are trained (conv biases and BN shifts); BN statistics stay frozen."""
    for name, p in model.named_parameters():
        p.requires_grad_(name.endswith(".bias"))
    return [p for p in model.parameters() if p.requires_grad]


def freeze_bn_stats(model):
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()
