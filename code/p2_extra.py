"""
Phase 2 items that extend the D1 CenterNet code (same data, loss, evaluation, seed handling):

  shared   Shared_Visual_Encoder (17_Heterogeneous_AI_Computing): one ResNet-18 + deconv trunk feeds the CenterNet
           heads AND a semantic-segmentation head (37 classes, FL36_SemSeg masks) -> one encoder pass for two tasks.
           Loss = detection + 1.0 x CE. Geometric augmentation off (masks must stay aligned); joint horizontal flip.
           Pass: loss decrease, mAP50 >= 0.05 and mIoU37 >= 0.10.
  pnn      ProgressiveNeuralNetworks (15_Continual): column 1 = frozen stage-A model (cl_a_fashion, classes 0-9);
           column 2 = new ResNet-18 trunk with lateral 1x1 adapters from every column-1 stage, trained on the letters
           (10-35) for 20 epochs. Inference: heat-map channels 0-9 from column 1, 10-35 from column 2, size / offset
           from the column with the larger peak at each cell. Old classes cannot be forgotten by construction.
  dann     SimToReal_Adaptation (15_Continual): DANN (Ganin & Lempitsky 2015) - gradient-reversal domain classifier on
           the ResNet layer4 features; labelled source = FL36, unlabelled target = FL36-C train images (labels unused),
           30 epochs from scratch, GRL weight 2/(1+exp(-10p))-1. Value = FL36-C test mAP50 (no adaptation: 0.000).
  adaptive AdaptiveInference (16_Model_Optimization): the multi-resolution model (dynscale_ms) first runs at 416 px;
           an image is run again at 608 px only if it has a confident (>= 0.3) detection smaller than 48 px. Value =
           mAP50; also the fraction of images re-run and the relative compute (pixels) against always-608.
           Pass: mAP50 >= mAP50@416 of the same weights (no training, S-run).
"""

import argparse
import copy
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

import p2common as P
import det_train as D
from common.datasets.voc import VOCDetection            # noqa: E402
from common.utils import set_seed                         # noqa: E402
from detectors.centernet.build import BasicBlock, CenterNet, PoseResNet   # noqa: E402

NC_SEG = 37


# ----------------------------------------------------------------------------- shared encoder
class JointMask(Dataset):
    collate_fn = None

    def __init__(self, base, train):
        self.base, self.train = base, train

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        idx, img, t = self.base[i]
        m = cv2.imread(str(P.FL36_SEMSEG / "SegmentationClass" / f"{self.base.ids[i]}.png"), cv2.IMREAD_GRAYSCALE)
        s = img.shape[-1]
        if m.shape[0] != s:
            m = cv2.resize(m, (s, s), interpolation=cv2.INTER_NEAREST)
        m = torch.from_numpy(m).long()
        if self.train and np.random.rand() < 0.5:
            img, m = torch.flip(img, [-1]), torch.flip(m, [-1])
            if t.numel():
                t = t.clone()
                t[:, 2] = 1.0 - t[:, 2]
        return idx, img, t, m

    @staticmethod
    def collate(batch):
        idx, img, t, m = zip(*batch)
        _, images, targets = VOCDetection.collate_fn(list(zip(idx, img, t)))
        return list(idx), images, targets, torch.stack(m)


class SharedNet(CenterNet):
    def __init__(self, num_classes):
        super().__init__(num_classes)
        self.seg_head = nn.Sequential(nn.Conv2d(64, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
                                      nn.Conv2d(64, NC_SEG, 1))
        self._feat = {}
        self.net.deconv_layers.register_forward_hook(lambda m, i, o: self._feat.__setitem__("f", o))

    def seg_logits(self):
        return self.seg_head(self._feat["f"])


@torch.no_grad()
def seg_miou(model, ds, dev, bs=4):
    model.eval()
    cm = torch.zeros(NC_SEG, NC_SEG, dtype=torch.long, device=dev)
    dl = torch.utils.data.DataLoader(ds, bs, shuffle=False, num_workers=4, collate_fn=JointMask.collate)
    for _, x, _, m in dl:
        x, m = x.to(dev), m.to(dev)
        model(x)
        p = F.interpolate(model.seg_logits(), size=m.shape[-2:], mode="bilinear", align_corners=False).argmax(1)
        k = m < NC_SEG
        cm += torch.bincount(m[k] * NC_SEG + p[k], minlength=NC_SEG ** 2).view(NC_SEG, NC_SEG)
    iou = cm.diag().float() / (cm.sum(0) + cm.sum(1) - cm.diag()).float().clamp(min=1)
    present = cm.sum(1) > 0
    model.train()
    return float(iou[present].mean())


def m_shared(ctx, job):
    a = ctx.a
    if not (P.FL36_SEMSEG / "SegmentationClass").is_dir():
        raise FileNotFoundError(str(P.FL36_SEMSEG / "SegmentationClass"))
    model = SharedNet(len(ctx.names))
    model.apply(D.weights_init_normal)
    model.to(ctx.dev)
    tr_det = VOCDetection(P.FL36, "trainval", a.img, ctx.names, train=True, hflip_prob=0.0, max_samples=a.max_train,
                          aug=None)
    tr = JointMask(tr_det, True)
    te = JointMask(VOCDetection(P.FL36, "test", a.img, ctx.names, train=False, max_samples=a.max_test), False)
    g = torch.Generator()
    g.manual_seed(P.SEED)
    dl = torch.utils.data.DataLoader(tr, a.bs, shuffle=True, num_workers=a.workers, collate_fn=JointMask.collate,
                                     worker_init_fn=D.seed_worker, generator=g, persistent_workers=a.workers > 0)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    job.extra(params=D.n_params(model), seg_head_params=sum(p.numel() for p in model.seg_head.parameters()),
              note="geometric jitter off (mask alignment); joint hflip")
    step, t0 = 0, time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        pend, tot, n = 0, 0.0, 0
        for bi, (_, x, t, m) in enumerate(dl, 1):
            x, t, m = x.to(ctx.dev), t.to(ctx.dev), m.to(ctx.dev)
            det, _ = model(x, t)
            seg = model.seg_logits()
            ce = F.cross_entropy(seg, F.interpolate(m[:, None].float(), size=seg.shape[-2:], mode="nearest")[:, 0].long(),
                                 ignore_index=255)
            loss = det + ce
            if not torch.isfinite(loss):
                continue
            (loss / a.accum).backward()
            pend += 1
            if pend == a.accum or bi == len(dl):
                opt.step()
                opt.zero_grad(set_to_none=True)
                pend = 0
            job.log_step(step, ep, float(loss), det=float(det), ce=float(ce))
            step, tot, n = step + 1, tot + float(loss), n + 1
        print(f"epoch {ep:02d}/{a.epochs} loss {tot / max(n, 1):.4f} ETA "
              f"{(time.time() - t0) / ep * (a.epochs - ep) / 60:.0f} min", flush=True)
    ctx.precise_bn(model, tr_det)
    D.save(job, model, method="shared")
    res = ctx.evaluate(model)
    miou = seg_miou(model, te, ctx.dev)
    job.extra(miou37=miou, recall=res["summary"]["recall"], train_min=round((time.time() - t0) / 60, 1))
    if miou < 0.10:
        job.extra(seg_fail=True)
        job.finish(res["summary"]["mAP"], "fail", f"seg_mIoU {miou:.3f} < 0.10")
        return None
    return res["summary"]["mAP"]


# ----------------------------------------------------------------------------- progressive networks
class PNNNet(nn.Module):
    def __init__(self, col1_net, num_classes):
        super().__init__()
        self.c1 = col1_net
        for p in self.c1.parameters():
            p.requires_grad_(False)
        self.c2 = PoseResNet(BasicBlock, [2, 2, 2, 2], {"hm": num_classes, "wh": 2, "reg": 2}, head_conv=64)
        self.lat = nn.ModuleList([nn.Conv2d(c, c, 1, bias=False) for c in (64, 128, 256, 512)])
        for l in self.lat:
            nn.init.normal_(l.weight, std=0.01)

    @staticmethod
    def stem(n, x):
        return n.maxpool(n.relu(n.bn1(n.conv1(x))))

    def forward(self, x):
        self.c1.eval()
        with torch.no_grad():
            h1 = self.stem(self.c1, x)
            feats1 = []
            for L in (self.c1.layer1, self.c1.layer2, self.c1.layer3, self.c1.layer4):
                h1 = L(h1)
                feats1.append(h1)
            out1 = {k: getattr(self.c1, k)(self.c1.deconv_layers(h1)) for k in self.c1.heads}
        h2 = self.stem(self.c2, x)
        for L, f1, lat in zip((self.c2.layer1, self.c2.layer2, self.c2.layer3, self.c2.layer4), feats1, self.lat):
            h2 = L(h2) + lat(f1)
        d2 = self.c2.deconv_layers(h2)
        out2 = {k: getattr(self.c2, k)(d2) for k in self.c2.heads}
        if self.training:
            return out2
        hm = torch.cat([out1["hm"][:, :10], out2["hm"][:, 10:]], 1)
        use1 = (out1["hm"][:, :10].max(1, keepdim=True).values > out2["hm"][:, 10:].max(1, keepdim=True).values).float()
        return {"hm": hm, "wh": use1 * out1["wh"] + (1 - use1) * out2["wh"],
                "reg": use1 * out1["reg"] + (1 - use1) * out2["reg"]}


def m_pnn(ctx, job):
    a = ctx.a
    old = D.load(ctx, a.init)
    model = CenterNet(len(ctx.names))
    model.net = PNNNet(copy.deepcopy(old.net), len(ctx.names))
    model.net.c2.apply(D.weights_init_normal)
    model.to(ctx.dev)
    res0 = ctx.evaluate(old, tag="column 1 (after A)")
    old_before = ctx.subset_map(res0, D.OLD)
    full = ctx.voc(P.FL36, "trainval", True)
    ds = D.Filter(full, keep=D.NEW)
    params = [p for n, p in model.named_parameters() if not n.startswith("net.c1.")]
    job.extra(params_total=D.n_params(model), params_trainable=sum(p.numel() for p in params))
    D.train_loop(ctx, job, model, ds, a.epochs, a.lr, params=params)
    # PreciseBN resets every BN it finds. Column 1 must keep its statistics WHILE column 2 is re-estimated (column 2
    # sees column-1 features through the laterals), so column-1 BNs are hidden from it (track_running_stats=False;
    # in eval mode they still use their stored statistics). v1 restored column 1 only afterwards -> column-2 BN
    # statistics were estimated on broken laterals (new-class mAP50 0.023, fixed 2026-12-16).
    keep1 = copy.deepcopy(model.net.c1.state_dict())
    c1_bns = [m for m in model.net.c1.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    for m in c1_bns:
        m.track_running_stats = False
    try:
        ctx.precise_bn(model, D.Filter(full, keep=None))
    finally:
        for m in c1_bns:
            m.track_running_stats = True
    model.net.c1.load_state_dict(keep1)
    D.save(job, model, method="pnn")
    res = ctx.evaluate(model, tag="PNN merged")
    old_after, new_after = ctx.subset_map(res, D.OLD), ctx.subset_map(res, D.NEW)
    job.extra(map50_old_after_A=old_before, map50_old=old_after, map50_new=new_after,
              forgetting=round(old_before - old_after, 4))
    return res["summary"]["mAP"]


# ----------------------------------------------------------------------------- DANN
class GradRev(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def m_dann(ctx, job):
    a = ctx.a
    if not (P.FL36C / "ImageSets" / "Main" / "trainval.txt").is_file():
        raise FileNotFoundError(str(P.FL36C / "ImageSets/Main/trainval.txt"))
    model = D.new_model(ctx)
    dom = nn.Sequential(nn.Linear(512, 256), nn.ReLU(inplace=True), nn.Linear(256, 1)).to(ctx.dev)
    feat = {}
    h = model.net.layer4.register_forward_hook(lambda m, i, o: feat.__setitem__("f", o))
    src = ctx.voc(P.FL36, "trainval", True)
    tgt = ctx.voc(P.FL36C, "trainval", True)
    ls = D.make_loader(src, a.bs, a.workers, True, P.SEED)
    lt = D.make_loader(tgt, a.bs, a.workers, True, P.SEED + 1)
    opt = torch.optim.Adam(list(model.parameters()) + list(dom.parameters()), lr=a.lr)
    total = a.epochs * len(ls)
    step, t0 = 0, time.time()
    job.extra(params=D.n_params(model), target_images=len(tgt))
    for ep in range(1, a.epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        it_t = iter(lt)
        pend, tot, n = 0, 0.0, 0
        for bi, (_, xs, ts) in enumerate(ls, 1):
            try:
                _, xt, _ = next(it_t)
            except StopIteration:
                it_t = iter(lt)
                _, xt, _ = next(it_t)
            p = step / max(total, 1)
            lam = 2.0 / (1.0 + np.exp(-10 * p)) - 1.0
            det, _ = model(xs.to(ctx.dev), ts.to(ctx.dev))
            fs = feat["f"].mean((2, 3))
            model.net(xt.to(ctx.dev))
            ft = feat["f"].mean((2, 3))
            logit = dom(GradRev.apply(torch.cat([fs, ft]), lam)).squeeze(1)
            lab = torch.cat([torch.zeros(len(fs)), torch.ones(len(ft))]).to(ctx.dev)
            dl = F.binary_cross_entropy_with_logits(logit, lab)
            loss = det + dl
            if not torch.isfinite(loss):
                continue
            (loss / a.accum).backward()
            pend += 1
            if pend == a.accum or bi == len(ls):
                opt.step()
                opt.zero_grad(set_to_none=True)
                pend = 0
            job.log_step(step, ep, float(det), domain=float(dl), lam=lam)
            step, tot, n = step + 1, tot + float(det), n + 1
        print(f"epoch {ep:02d}/{a.epochs} det {tot / max(n, 1):.4f} ETA {(time.time() - t0) / ep * (a.epochs - ep) / 60:.0f} min",
              flush=True)
    h.remove()
    # v2 (2026-12-18): BN statistics per domain. v1 re-estimated BN on the source only and evaluated the target with
    # them (FL36-C mAP50 0.000 for every seed): the target needs its own statistics, as in AdaBN. The target images
    # are unlabelled, so this uses no target labels.
    ctx.precise_bn(model, src)
    D.save(job, model, method="dann", bn="source")
    clean = ctx.evaluate(model, tag="FL36")["summary"]["mAP"]
    c_src = ctx.evaluate(model, root=P.FL36C, tag="FL36-C source BN")["summary"]["mAP"]
    ctx.precise_bn(model, tgt)
    D.save(job, model, fname="model_targetBN.pth", method="dann", bn="target")
    c = ctx.evaluate(model, root=P.FL36C, tag="FL36-C target BN")["summary"]["mAP"]
    job.extra(map50_fl36_clean=clean, map50_fl36c_source_bn=c_src, map50_fl36c_target_bn=c,
              note="loss logged = detection loss on the labelled source; reference without DANN: base + target BN "
                   "(AdaBN) = tent job map50_fl36c_bn_adapt")
    return c


# ----------------------------------------------------------------------------- adaptive inference
class Adaptive(nn.Module):
    def __init__(self, model, lo=416, hi=608, conf=0.3, small=48):
        super().__init__()
        self.m, self.lo, self.hi, self.conf, self.small = model, lo, hi, conf, small
        self.n = self.n_hi = 0

    def forward(self, x, targets=None):
        s = x.shape[-1] / self.lo
        raw = self.m(F.interpolate(x, size=(self.lo, self.lo), mode="bilinear", align_corners=False)).clone()
        raw[..., :4] *= s
        score = raw[..., 4:5] * raw[..., 5:]
        conf = score.max(-1).values
        small = (raw[..., 2:4].min(-1).values < self.small) & (conf >= self.conf)
        redo = small.any(1)
        self.n += x.shape[0]
        self.n_hi += int(redo.sum())
        if not redo.any():
            return raw
        hi = self.m(x[redo])                       # more cells at 608: pad the 416 rows with zero score
        out = raw.new_zeros(raw.shape[0], hi.shape[1], raw.shape[2])
        out[~redo, :raw.shape[1]] = raw[~redo]
        out[redo] = hi
        return out


def m_adaptive(ctx, job):
    a = ctx.a
    model = D.load(ctx, a.init).eval()
    m416 = ctx.evaluate(model, img=416, tag="@416")["summary"]["mAP"]
    m608 = ctx.evaluate(model, img=608, tag="@608")["summary"]["mAP"]
    ad = Adaptive(model)
    v = ctx.evaluate(ad, img=608, tag="adaptive")["summary"]["mAP"]
    frac = ad.n_hi / max(ad.n, 1)
    job.extra(map50_416=m416, map50_608=m608, frac_rerun_608=round(frac, 4),
              rel_compute=round((416 ** 2 + frac * 608 ** 2) / 608 ** 2, 4))
    job.res["criteria"]["metric_min"] = round(m416, 4)
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["shared", "pnn", "dann", "adaptive"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--img", type=int, default=608)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--eval-bs", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--init", default=None)
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--max-test", type=int, default=None)
    ap.add_argument("--pbn-images", type=int, default=1600)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    a.method_extra = a.method
    set_seed(P.SEED)
    group = {"shared": "HET", "pnn": "CL", "dann": "CL", "adaptive": "OPT"}[a.method]
    metric = {"dann": "mAP50_FL36C"}.get(a.method, "mAP50_FL36_36cls")
    stage = "S-run" if a.method == "adaptive" else "S-train"

    def body(job):
        ctx = D.Ctx(a)
        job.extra(method=a.method, args={k: v for k, v in vars(a).items() if v is not None})
        v = {"shared": m_shared, "pnn": m_pnn, "dann": m_dann, "adaptive": m_adaptive}[a.method](ctx, job)
        if v is not None:
            job.finish(v)

    P.run_guarded(lambda: P.Job(a.name, group, stage, metric, baseline=0.0,
                                criteria={"loss_drop": 0.8, "metric_min": 0.05}), body)


if __name__ == "__main__":
    main()
