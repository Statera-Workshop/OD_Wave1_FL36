"""
Fake quantization (simulated INT8 / INT4) for PTQ and QAT on the CenterNet of the OD repository.

- Weights: symmetric, per output channel (Conv2d / DCN axis 0, ConvTranspose2d axis 1).
- Activations: asymmetric uint8, per tensor, on the input of every Conv2d / ConvTranspose2d / DCN.
  Ranges come from a min/max observer (EMA 0.99 in QAT, running min/max in calibration).
- torch.fake_quantize_* passes the gradient straight through (STE), so the same wrapper serves QAT.
- Not done (recorded as a limitation): BN folding, integer kernels, TensorRT export. This simulates the accuracy
  of an INT8 model; it does not measure INT8 speed.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import deform_conv2d


def fq_weight(w, bits, axis):
    qmax = 2 ** (bits - 1) - 1
    dims = [d for d in range(w.dim()) if d != axis]
    amax = w.detach().abs().amax(dim=dims).clamp(min=1e-8)
    scale = (amax / qmax).float()
    zp = torch.zeros_like(scale, dtype=torch.int32)
    return torch.fake_quantize_per_channel_affine(w, scale, zp, axis, -qmax, qmax)


class ActQ(nn.Module):
    def __init__(self, bits=8, momentum=0.99):
        super().__init__()
        self.bits, self.momentum = bits, momentum
        self.register_buffer("lo", torch.tensor(float("inf")))
        self.register_buffer("hi", torch.tensor(float("-inf")))
        self.mode = "off"            # off | calib | quant | qat

    def forward(self, x):
        if self.mode in ("calib", "qat") and self.training or self.mode == "calib":
            lo, hi = x.detach().min().float(), x.detach().max().float()
            if self.mode == "calib" or not torch.isfinite(self.lo):
                self.lo.copy_(torch.minimum(self.lo, lo))
                self.hi.copy_(torch.maximum(self.hi, hi))
            else:
                self.lo.mul_(self.momentum).add_((1 - self.momentum) * lo)
                self.hi.mul_(self.momentum).add_((1 - self.momentum) * hi)
        if self.mode in ("quant", "qat") and torch.isfinite(self.lo):
            qmax = 2 ** self.bits - 1
            lo, hi = torch.clamp(self.lo, max=0.0), torch.clamp(self.hi, min=1e-6)
            scale = float((hi - lo) / qmax)
            zp = int(torch.round(-lo / max(scale, 1e-12)).clamp(0, qmax))
            x = torch.fake_quantize_per_tensor_affine(x, max(scale, 1e-8), zp, 0, qmax)
        return x


class QWrap(nn.Module):
    """Wraps Conv2d / ConvTranspose2d / DCN. Weight fake-quant is computed every forward (STE in QAT)."""

    def __init__(self, mod, wbits=8, abits=8):
        super().__init__()
        self.mod, self.wbits = mod, wbits
        self.act = ActQ(abits) if abits else None
        self.wq_on = False

    def forward(self, x):
        if self.act is not None:
            x = self.act(x)
        m = self.mod
        if isinstance(m, nn.ConvTranspose2d):
            w = fq_weight(m.weight, self.wbits, 1) if self.wq_on else m.weight
            return F.conv_transpose2d(x, w, m.bias, m.stride, m.padding, m.output_padding, m.groups, m.dilation)
        if isinstance(m, nn.Conv2d):
            w = fq_weight(m.weight, self.wbits, 0) if self.wq_on else m.weight
            return F.conv2d(x, w, m.bias, m.stride, m.padding, m.dilation, m.groups)
        # DCN (detectors/centernet/build.py): offset conv kept in float, main weight quantized
        out = F.conv2d(x, m.offset_weight, m.offset_bias, m.stride, m.padding, m.dilation)
        o1, o2, mask = torch.chunk(out, 3, dim=1)
        w = fq_weight(m.weight, self.wbits, 0) if self.wq_on else m.weight
        return deform_conv2d(x, torch.cat((o1, o2), 1), w, m.bias, stride=m.stride, padding=m.padding,
                             dilation=m.dilation, mask=torch.sigmoid(mask))


def _is_target(m):
    return isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)) or type(m).__name__ == "DCN"


def apply_quant(model, wbits=8, abits=8):
    n = 0
    for name, child in list(model.named_children()):
        if _is_target(child):
            setattr(model, name, QWrap(child, wbits, abits))
            n += 1
        else:
            n += apply_quant(child, wbits, abits)
    return n


def set_mode(model, mode):
    """calib: observe activations, float math. quant: fake-quant weights + activations (frozen ranges).
    qat: fake-quant with EMA range update while training."""
    for m in model.modules():
        if isinstance(m, QWrap):
            m.wq_on = mode in ("quant", "qat")
            if m.act is not None:
                m.act.mode = mode


@torch.no_grad()
def calibrate(model, loader, device, n_images):
    set_mode(model, "calib")
    model.eval()
    seen = 0
    for _, images, _ in loader:
        model(images.to(device))
        seen += images.shape[0]
        if seen >= n_images:
            break
    return seen
