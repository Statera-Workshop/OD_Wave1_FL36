"""
Phase 2 S-verification on the OD repository's CenterNet (FashionLetters36, 36 classes, 608 px, seed 777).

One script, one --method per Phase 2 item. The detector, data, loss, post-processing and mAP50 evaluation are the
OD repository's (OD_Image_1-Stage_CenterNet, unmodified); this file adds only the method under test and a
per-step loss log for the S verdict.

methods
  base       CenterNet fp32, 30 ep from scratch (reference; teacher / init for the others)
  amp        MixedPrecision: same as base with fp16 autocast + GradScaler
  student    small CenterNet (ResNet-10-style [1,1,1,1]) trained on labels only (KD reference)
  kd         KnowledgeDistillation: student + teacher heat map as soft focal target + wh/offset at teacher peaks
  dynscale   DynamicModelScaling: one model trained at random input sizes {416, 512, 608}, evaluated at all three
  prune      StructuredPruning: L1 filter pruning of 30 % of the inner BasicBlock channels (physically removed),
             fine-tune 10 ep
  ptq        PostTrainingQuantization: INT8 weights (per channel) + INT8 activations, 256-image min/max calibration
  qat        QuantizationAwareTraining: same fake-quant with STE, fine-tune 10 ep (lr 1e-5)
  lora       LoRA r=8 on every Conv2d, base frozen, adapt FL36 -> FL36-C (corrupted), 10 ep
  qlora      QLoRA-style: LoRA over a frozen simulated 4-bit base, FL36 -> FL36-C, 10 ep
  bitfit     PEFT (BitFit): bias terms only, FL36 -> FL36-C, 10 ep
  cl_a       Continual learning stage A: Fashion classes (0-9) only, 20 ep
  cl_ft      stage B (letters 10-35) plain fine-tuning from cl_a (forgetting reference), 20 ep
  cl_ewc     ElasticWeightConsolidation: stage B + EWC penalty (empirical Fisher on 256 stage-A images)
  cl_lwf     LearningWithoutForgetting: stage B + distillation of the old classes from the frozen stage-A model
  cl_er      ExperienceReplay: stage B + 256 replayed stage-A images with their old labels
  tent       TestTimeAdaptation (TENT): entropy minimisation of the BN affine parameters on the FL36-C test stream
  dr         DomainRandomization: base training with random gamma / colour gains / background patterns,
             evaluated on clean FL36 and on the held-out FL36-C corruption (blur + noise + contrast + JPEG)
"""

import argparse
import copy
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset

import p2common as P
from common import config as C                     # noqa: E402  (OD repository)
from common.darknet import weights_init_normal      # noqa: E402
from common.datasets.voc import VOCDetection        # noqa: E402
from common.precise_bn import recompute_bn_stats    # noqa: E402
from common.utils import seed_worker, set_seed      # noqa: E402
from detectors.centernet.build import (BasicBlock, CenterNet, PoseResNet, _neg_loss, _sigmoid,  # noqa: E402
                                       _transpose_and_gather_feat)
from tasks.image_task import ImageTask              # noqa: E402

import quant
import peft_conv

OLD = list(range(10))          # Fashion-MNIST classes
NEW = list(range(10, 36))      # EMNIST letters

GROUP = {"base": "OPT", "amp": "OPT", "student": "OPT", "kd": "OPT", "dynscale": "OPT", "prune": "OPT",
         "ptq": "OPT", "qat": "OPT", "lora": "OPT", "qlora": "OPT", "bitfit": "OPT",
         "cl_a": "CL", "cl_ft": "CL", "cl_ewc": "CL", "cl_lwf": "CL", "cl_er": "CL", "tent": "CL", "dr": "CL"}


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--method", required=True, choices=list(GROUP))
    p.add_argument("--name", required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--img", type=int, default=608)
    p.add_argument("--bs", type=int, default=2)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--eval-bs", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--init", default=None, help="checkpoint to start from (results/<job>/model.pth)")
    p.add_argument("--teacher", default=None)
    p.add_argument("--max-train", type=int, default=None)
    p.add_argument("--max-test", type=int, default=None)
    p.add_argument("--pbn-images", type=int, default=1600)
    p.add_argument("--calib-images", type=int, default=256)
    p.add_argument("--prune-ratio", type=float, default=0.3)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=float, default=16)
    p.add_argument("--base-quant", default="int4ch", choices=["int4ch", "nf4"],
                   help="qlora frozen-base quantisation: int4ch (v1, per output channel) or nf4 (v2, blocks of 64)")
    p.add_argument("--ewc-lambda", type=float, default=0.01)
    p.add_argument("--ewc-images", type=int, default=256)
    p.add_argument("--lwf-lambda", type=float, default=1.0)
    p.add_argument("--kd-lambda", type=float, default=1.0)
    p.add_argument("--buffer", type=int, default=256)
    p.add_argument("--sizes", default="416,512,608")
    p.add_argument("--device", default=None)
    return p.parse_args()


# ----------------------------------------------------------------------------- data
class Filter(Dataset):
    """Keep only some classes in the targets (others become background) and/or a subset of images."""

    collate_fn = staticmethod(VOCDetection.collate_fn)

    def __init__(self, base, keep=None, indices=None):
        self.base, self.indices = base, list(indices) if indices is not None else list(range(len(base)))
        self.keep = torch.tensor(sorted(keep)) if keep is not None else None

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, j):
        idx, img, t = self.base[self.indices[j]]
        if self.keep is not None and t.numel():
            t = t[torch.isin(t[:, 1].long(), self.keep)]
        return idx, img, t


class DRAug(Dataset):
    """Domain randomisation on the letterboxed image tensor (gamma, per-channel gain, low-frequency background
    pattern, background brightness). Blur / noise / contrast / JPEG are NOT used: they form the held-out FL36-C."""

    collate_fn = staticmethod(VOCDetection.collate_fn)

    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        idx, img, t = self.base[i]
        img = img.clamp(0, 1) ** float(np.random.uniform(0.6, 1.6))
        img = img * torch.from_numpy(np.random.uniform(0.6, 1.4, (3, 1, 1)).astype(np.float32))
        s = img.shape[-1]
        pat = F.interpolate(torch.from_numpy(np.random.rand(1, 3, 4, 4).astype(np.float32)), size=(s, s),
                            mode="bilinear", align_corners=False)[0]
        img = img + float(np.random.uniform(0, 0.35)) * pat + float(np.random.uniform(0, 0.15))
        return idx, img.clamp(0, 1), t


def make_loader(ds, bs, workers, shuffle, seed):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=workers, collate_fn=VOCDetection.collate_fn,
                      worker_init_fn=seed_worker, generator=g, pin_memory=torch.cuda.is_available(),
                      persistent_workers=workers > 0 and shuffle)


class Ctx:
    def __init__(self, a):
        self.a = a
        self.dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.task = ImageTask()
        self.names = self.task.class_names
        if not (P.FL36 / "ImageSets" / "Main" / "trainval.txt").is_file():
            raise FileNotFoundError(str(P.FL36 / "ImageSets/Main/trainval.txt"))

    def voc(self, root, split, train, img=None):
        n = self.a.max_train if train else self.a.max_test
        return VOCDetection(root, split, img or self.a.img, self.names, train=train,
                            hflip_prob=C.PROFILE["hflip_prob"] if train else 0.0, max_samples=n,
                            aug=C.PROFILE["image_aug"] if train else None)

    def evaluate(self, model, root=None, img=None, tag="test"):
        root = root or P.FL36
        if not (Path(root) / "ImageSets" / "Main" / "test.txt").is_file():
            raise FileNotFoundError(str(Path(root) / "ImageSets/Main/test.txt"))
        ds = self.voc(root, "test", False, img)
        ns = argparse.Namespace(batch_size=self.a.eval_bs, workers=self.a.workers, seed=P.SEED,
                                run_name=f"{self.a.name} {tag}", img_size=img or self.a.img)
        res = self.task.evaluate(model, ds, ns, self.dev)["ap50"]
        model.train()
        return res

    def subset_map(self, res, ids):
        aps = [res["per_class"][self.names[i]]["AP"] for i in ids if res["per_class"][self.names[i]]["num_gt"] > 0]
        return float(np.mean(aps)) if aps else 0.0

    def precise_bn(self, model, ds):
        recompute_bn_stats(model, ds, self.dev, n_images=self.a.pbn_images, workers=self.a.workers, seed=P.SEED)


# ----------------------------------------------------------------------------- models
class StudentCenterNet(CenterNet):
    """Same head / loss / decode as CenterNet, ResNet-10-style backbone ([1, 1, 1, 1] BasicBlocks)."""

    def __init__(self, num_classes):
        super().__init__(num_classes)
        self.net = PoseResNet(BasicBlock, [1, 1, 1, 1], {"hm": num_classes, "wh": 2, "reg": 2}, head_conv=64)


def new_model(ctx, student=False):
    m = (StudentCenterNet if student else CenterNet)(len(ctx.names))
    m.apply(weights_init_normal)           # common init of the OD repository (runner.py)
    return m.to(ctx.dev)


def load(ctx, path, student=False):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(str(path))
    m = new_model(ctx, student)
    sd = torch.load(path, map_location=ctx.dev, weights_only=False)
    m.load_state_dict(sd.get("model_state_dict", sd), strict=True)
    return m


def save(job, model, fname="model.pth", **meta):
    torch.save({"model_state_dict": model.state_dict(), **meta}, job.dir / fname)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ----------------------------------------------------------------------------- losses for KD / LwF
def teacher_soft_loss(s_out, t_out, channels=None, peak_thr=0.3):
    """CenterNet focal loss with the teacher heat map as target: teacher 3x3 peaks above peak_thr become 1 (positives),
    other cells keep the teacher probability (focal negative weight (1 - t)^4). wh / offset: L1 to the teacher at those
    peaks (weights 0.1 / 1 like the label loss)."""
    s_hm, t_hm = s_out["hm"], t_out["hm"].detach()
    if channels is not None:
        s_hm, t_hm = s_hm[:, channels], t_hm[:, channels]
    t = t_hm.float().sigmoid()
    peak = (F.max_pool2d(t, 3, 1, 1) == t) & (t > peak_thr)
    tgt = torch.where(peak, torch.ones_like(t), t.clamp(max=0.999))
    hm_l = _neg_loss(_sigmoid(s_hm.float().clone()), tgt)
    pk = peak.any(1, keepdim=True).float()                       # [B,1,H,W] peak of any kept class
    npk = pk.sum().clamp(min=1.0)
    wh_l = (F.l1_loss(s_out["wh"].float(), t_out["wh"].detach().float(), reduction="none") * pk).sum() / npk
    off_l = (F.l1_loss(s_out["reg"].float(), t_out["reg"].detach().float(), reduction="none") * pk).sum() / npk
    return hm_l + 0.1 * wh_l + off_l


# ----------------------------------------------------------------------------- training loop
def train_loop(ctx, job, model, ds, epochs, lr, params=None, extra=None, amp=False, sizes=None, bn_frozen=False):
    a = ctx.a
    loader = make_loader(ds, a.bs, a.workers, True, P.SEED)
    params = [p for p in (params if params is not None else model.parameters()) if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    use_amp = amp and ctx.dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    store = {}

    def hook(_m, _i, o):
        if use_amp:                              # losses (log near 0 / 1) in fp32 even under autocast
            o = {k: v.float() for k, v in o.items()}
        store["out"] = o
        return o
    h = model.net.register_forward_hook(hook)
    rng = random.Random(P.SEED)
    print(f"Train images {len(ds)}  batches/epoch {len(loader)}  trainable {sum(p.numel() for p in params):,}  "
          f"lr {lr}  amp {use_amp}")
    step, t_start = 0, time.time()
    try:
        for ep in range(1, epochs + 1):
            model.train()
            if bn_frozen:
                peft_conv.freeze_bn_stats(model)
            opt.zero_grad(set_to_none=True)
            pending, tot, n, t0 = 0, 0.0, 0, time.time()
            size = None
            for bi, (_, images, targets) in enumerate(loader, 1):
                images = images.to(ctx.dev, non_blocking=True)
                targets = targets.to(ctx.dev)
                if sizes and pending == 0:
                    size = rng.choice(sizes)       # one size per optimiser step
                if sizes and size != images.shape[-1]:
                    images = F.interpolate(images, size=(size, size), mode="bilinear", align_corners=False)
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    det, _ = model(images, targets)
                    parts = {"det": float(det.detach())}
                    loss = det
                    if extra is not None:
                        e, ep_parts = extra(images, store["out"])
                        loss = loss + e
                        parts.update(ep_parts)
                if not torch.isfinite(loss):
                    print(f"  WARNING non-finite loss at step {step}, skipped")
                    continue
                scaler.scale(loss / a.accum).backward()
                pending += 1
                if pending == a.accum or bi == len(loader):
                    if use_amp:
                        scaler.step(opt)
                        scaler.update()
                    elif all(p.grad is None or torch.isfinite(p.grad).all() for p in params):
                        opt.step()
                    opt.zero_grad(set_to_none=True)
                    pending = 0
                lv = float(loss.detach())
                job.log_step(step, ep, lv, **parts)
                tot, n, step = tot + lv, n + 1, step + 1
            el = time.time() - t_start
            print(f"epoch {ep:02d}/{epochs} loss {tot / max(n, 1):.4f} {time.time() - t0:.0f}s  "
                  f"ETA {el / ep * (epochs - ep) / 60:.0f} min", flush=True)
    finally:
        h.remove()
    job.extra(train_min=round((time.time() - t_start) / 60, 1),
              sec_per_epoch=round((time.time() - t_start) / max(epochs, 1), 1))


# ----------------------------------------------------------------------------- pruning
@torch.no_grad()
def prune_blocks(model, ratio):
    """L1-norm filter pruning of conv1 in every BasicBlock (conv1 out, bn1, conv2 in shrink together)."""
    removed = 0
    for layer in (model.net.layer1, model.net.layer2, model.net.layer3, model.net.layer4):
        for blk in layer:
            w = blk.conv1.weight
            keep_n = max(1, int(round(w.shape[0] * (1 - ratio))))
            keep = w.abs().sum((1, 2, 3)).argsort(descending=True)[:keep_n].sort().values
            c1 = nn.Conv2d(w.shape[1], keep_n, 3, blk.conv1.stride, 1, bias=False).to(w.device)
            c1.weight.copy_(w[keep])
            bn = nn.BatchNorm2d(keep_n, momentum=blk.bn1.momentum).to(w.device)
            for k in ("weight", "bias", "running_mean", "running_var"):
                getattr(bn, k).copy_(getattr(blk.bn1, k)[keep])
            w2 = blk.conv2.weight
            c2 = nn.Conv2d(keep_n, w2.shape[0], 3, 1, 1, bias=False).to(w.device)
            c2.weight.copy_(w2[:, keep])
            removed += (w.shape[0] - keep_n)
            blk.conv1, blk.bn1, blk.conv2 = c1, bn, c2
    return removed


# ----------------------------------------------------------------------------- methods
def m_scratch(ctx, job, student=False, amp=False, sizes=None, dr=False):
    a = ctx.a
    model = new_model(ctx, student)
    train = ctx.voc(P.FL36, "trainval", True)
    ds = DRAug(train) if dr else train
    job.extra(params=n_params(model))
    train_loop(ctx, job, model, ds, a.epochs, a.lr, amp=amp, sizes=sizes)
    ctx.precise_bn(model, train)
    save(job, model, epochs=a.epochs, method=a.method)
    if sizes:
        maps = {s: ctx.evaluate(model, img=s, tag=f"test@{s}")["summary"]["mAP"] for s in sizes}
        job.extra(map50_by_size=maps)
        return maps[max(sizes)]
    res = ctx.evaluate(model)
    if dr:
        resc = ctx.evaluate(model, root=P.FL36C, tag="FL36-C")
        job.extra(map50_fl36c=resc["summary"]["mAP"])
    job.extra(recall=res["summary"]["recall"])
    return res["summary"]["mAP"]


def m_kd(ctx, job):
    a = ctx.a
    teacher = load(ctx, a.teacher).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    model = new_model(ctx, student=True)
    job.extra(params=n_params(model), teacher_params=n_params(teacher))

    def extra(images, s_out):
        with torch.no_grad():
            t_out = teacher.net(images)
        kd = teacher_soft_loss(s_out, t_out)
        return a.kd_lambda * kd, {"kd": float(kd.detach())}
    train = ctx.voc(P.FL36, "trainval", True)
    train_loop(ctx, job, model, train, a.epochs, a.lr, extra=extra)
    ctx.precise_bn(model, train)
    save(job, model, epochs=a.epochs, method="kd")
    return ctx.evaluate(model)["summary"]["mAP"]


def m_prune(ctx, job):
    a = ctx.a
    model = load(ctx, a.init)
    before = ctx.evaluate(model, tag="before")["summary"]["mAP"]
    p0 = n_params(model)
    removed = prune_blocks(model, a.prune_ratio)
    after = ctx.evaluate(model, tag="pruned")["summary"]["mAP"]
    job.extra(map50_base=before, map50_pruned_no_ft=after, params_before=p0, params_after=n_params(model),
              channels_removed=removed)
    train = ctx.voc(P.FL36, "trainval", True)
    train_loop(ctx, job, model, train, a.epochs, a.lr)
    ctx.precise_bn(model, train)
    torch.save(model, job.dir / "model_pruned_full.pt")      # architecture changed: whole module saved
    return ctx.evaluate(model)["summary"]["mAP"]


def m_ptq(ctx, job):
    a = ctx.a
    model = load(ctx, a.init)
    fp32 = ctx.evaluate(model, tag="fp32")["summary"]["mAP"]
    n = quant.apply_quant(model, 8, 8)
    model.to(ctx.dev)
    calib = make_loader(ctx.voc(P.FL36, "trainval", False), a.eval_bs, a.workers, True, P.SEED)
    seen = quant.calibrate(model, calib, ctx.dev, a.calib_images)
    quant.set_mode(model, "quant")
    q = ctx.evaluate(model, tag="int8")["summary"]["mAP"]
    job.extra(map50_fp32=fp32, quantized_layers=n, calib_images=seen, drop=round(fp32 - q, 4),
              note="simulated W8A8 per-channel weights, per-tensor activations; no BN folding")
    job.res["criteria"]["metric_min"] = round(0.5 * fp32, 4)
    return q


def m_qat(ctx, job):
    a = ctx.a
    model = load(ctx, a.init)
    fp32 = ctx.evaluate(model, tag="fp32")["summary"]["mAP"]
    quant.apply_quant(model, 8, 8)
    model.to(ctx.dev)
    calib = make_loader(ctx.voc(P.FL36, "trainval", False), a.eval_bs, a.workers, True, P.SEED)
    quant.calibrate(model, calib, ctx.dev, min(64, a.calib_images))
    quant.set_mode(model, "quant")
    start = ctx.evaluate(model, tag="int8 start")["summary"]["mAP"]
    quant.set_mode(model, "qat")
    train = ctx.voc(P.FL36, "trainval", True)
    train_loop(ctx, job, model, train, a.epochs, a.lr)
    quant.set_mode(model, "quant")
    end = ctx.evaluate(model, tag="int8 after QAT")["summary"]["mAP"]
    job.extra(map50_fp32=fp32, map50_int8_start=start)
    job.res["criteria"]["metric_min"] = round(0.5 * fp32, 4)
    torch.save(model.state_dict(), job.dir / "model_qat_state.pth")
    return end


def m_peft(ctx, job, kind):
    a = ctx.a
    model = load(ctx, a.init)
    zs = ctx.evaluate(model, root=P.FL36C, tag="FL36-C zero-shot")["summary"]["mAP"]
    clean0 = ctx.evaluate(model, tag="FL36 clean before")["summary"]["mAP"]
    total = n_params(model)
    if kind == "bitfit":
        params = peft_conv.apply_bitfit(model)
        n = 0
    else:
        n, params = peft_conv.apply_lora(model, a.rank, a.alpha, base_bits=(("nf4" if a.base_quant == "nf4" else 4) if kind == "qlora" else None))
        model.to(ctx.dev)
    if kind == "qlora":
        zs4 = ctx.evaluate(model, root=P.FL36C, tag="FL36-C 4-bit base")["summary"]["mAP"]
        job.extra(map50_fl36c_4bit_base=zs4, base_quant=a.base_quant,
                  map50_fl36_4bit_base_clean=ctx.evaluate(model, tag="FL36 clean 4-bit base")["summary"]["mAP"])
    ntr = sum(p.numel() for p in params)
    job.extra(map50_fl36c_zero_shot=zs, map50_fl36_clean_before=clean0, lora_layers=n, trainable=ntr,
              trainable_pct=round(100 * ntr / total, 3))
    job.res["criteria"]["metric_min"] = round(zs + 0.01, 4)
    train = ctx.voc(P.FL36C, "trainval", True)
    train_loop(ctx, job, model, train, a.epochs, a.lr, params=params, bn_frozen=True)
    out = ctx.evaluate(model, root=P.FL36C, tag="FL36-C adapted")["summary"]["mAP"]
    job.extra(map50_fl36_clean_after=ctx.evaluate(model, tag="FL36 clean after")["summary"]["mAP"])
    torch.save({k: v for k, v in model.state_dict().items() if ".A." in k or ".B." in k or k.endswith(".bias")},
               job.dir / "adapter.pth")
    return out


def m_cl_a(ctx, job):
    a = ctx.a
    model = new_model(ctx)
    full = ctx.voc(P.FL36, "trainval", True)
    ds = Filter(full, keep=OLD)
    train_loop(ctx, job, model, ds, a.epochs, a.lr)
    ctx.precise_bn(model, ds)
    save(job, model, stage="A", classes=OLD)
    res = ctx.evaluate(model)
    job.extra(map50_old=ctx.subset_map(res, OLD))
    return ctx.subset_map(res, OLD)


def ewc_fisher(ctx, model, ds, n_img):
    fisher = {n: torch.zeros_like(p) for n, p in model.named_parameters() if p.requires_grad}
    model.train()
    loader = make_loader(ds, ctx.a.bs, ctx.a.workers, True, P.SEED + 1)
    seen, batches = 0, 0
    for _, images, targets in loader:
        model.zero_grad(set_to_none=True)
        loss, _ = model(images.to(ctx.dev), targets.to(ctx.dev))
        loss.backward()
        for n, p in model.named_parameters():
            if p.grad is not None:
                fisher[n] += p.grad.detach() ** 2
        seen += images.shape[0]
        batches += 1
        if seen >= n_img:
            break
    mean = torch.cat([f.flatten() for f in fisher.values()]).mean().clamp(min=1e-20)
    return {n: f / batches / (mean / batches) for n, f in fisher.items()}   # normalised: mean Fisher = 1


def m_cl_b(ctx, job, kind):
    a = ctx.a
    model = load(ctx, a.init)
    full = ctx.voc(P.FL36, "trainval", True)
    res0 = ctx.evaluate(model, tag="after A")
    old_before = ctx.subset_map(res0, OLD)
    extra, ds = None, Filter(full, keep=NEW)
    if kind == "cl_ewc":
        fisher = ewc_fisher(ctx, model, Filter(full, keep=OLD), a.ewc_images)
        star = {n: p.detach().clone() for n, p in model.named_parameters()}

        def extra(images, out):
            pen = sum((fisher[n] * (p - star[n]) ** 2).sum() for n, p in model.named_parameters() if n in fisher)
            return 0.5 * a.ewc_lambda * pen, {"ewc": float(pen.detach())}
    elif kind == "cl_lwf":
        old = copy.deepcopy(model).eval()
        for p in old.parameters():
            p.requires_grad_(False)

        def extra(images, out):
            with torch.no_grad():
                t_out = old.net(images)
            l = teacher_soft_loss(out, t_out, channels=OLD)
            return a.lwf_lambda * l, {"lwf": float(l.detach())}
    elif kind == "cl_er":
        rng = np.random.RandomState(P.SEED)
        buf = sorted(rng.choice(len(full), size=min(a.buffer, len(full) // 4), replace=False).tolist())
        rest = sorted(set(range(len(full))) - set(buf))
        ds = ConcatDataset([Filter(full, keep=NEW, indices=rest), Filter(full, keep=None, indices=buf)])
        job.extra(buffer_images=len(buf))
    train_loop(ctx, job, model, ds, a.epochs, a.lr, extra=extra)
    ctx.precise_bn(model, Filter(full, keep=None))
    save(job, model, stage="B", method=kind)
    res = ctx.evaluate(model, tag="after B")
    old_after, new_after = ctx.subset_map(res, OLD), ctx.subset_map(res, NEW)
    job.extra(map50_old_after_A=old_before, map50_old=old_after, map50_new=new_after,
              forgetting=round(old_before - old_after, 4))
    return res["summary"]["mAP"]


def m_tent(ctx, job):
    a = ctx.a
    base = load(ctx, a.init)
    test_c = ctx.voc(P.FL36C, "test", False)
    noadapt = ctx.evaluate(base, root=P.FL36C, tag="FL36-C no adapt")["summary"]["mAP"]
    bn_only = copy.deepcopy(base)
    recompute_bn_stats(bn_only, test_c, ctx.dev, n_images=len(test_c), workers=a.workers, seed=P.SEED)
    bn_map = ctx.evaluate(bn_only, root=P.FL36C, tag="FL36-C BN adapt")["summary"]["mAP"]
    del bn_only
    model = base
    params = []
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.requires_grad_(True)
            params += [m.weight, m.bias]
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=a.lr)
    loader = make_loader(test_c, a.bs, a.workers, True, P.SEED)
    step = 0
    for ep in range(1, a.epochs + 1):
        model.train()                      # TENT: batch statistics + affine update
        for _, images, _ in loader:
            out = model.net(images.to(ctx.dev))
            B, Cc, H, W = out["hm"].shape
            logits = out["hm"].permute(0, 2, 3, 1).reshape(B, H * W, Cc)
            top = logits.max(-1).values.topk(min(100, H * W), dim=1).indices
            sel = logits.gather(1, top.unsqueeze(-1).expand(-1, -1, Cc))
            q = sel.softmax(-1)
            ent = -(q * q.clamp(min=1e-8).log()).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            ent.backward()
            opt.step()
            job.log_step(step, ep, float(ent))
            step += 1
    recompute_bn_stats(model, test_c, ctx.dev, n_images=len(test_c), workers=a.workers, seed=P.SEED)
    out = ctx.evaluate(model, root=P.FL36C, tag="FL36-C TENT")["summary"]["mAP"]
    job.extra(map50_fl36c_no_adapt=noadapt, map50_fl36c_bn_adapt=bn_map,
              note="offline TENT: 1 pass over the unlabeled FL36-C test images, then evaluation with BN statistics "
                   "re-estimated on the same images")
    job.res["criteria"]["metric_min"] = round(noadapt - 0.02, 4)
    return out


# ----------------------------------------------------------------------------- main
STAGE = {"ptq": "S-run"}
METRIC = {"cl_a": "mAP50_old10", "lora": "mAP50_FL36C", "qlora": "mAP50_FL36C", "bitfit": "mAP50_FL36C",
          "tent": "mAP50_FL36C", "dynscale": "mAP50@608"}
LOSS_DROP = {"prune": 1.05, "qat": 1.05, "lora": 0.95, "qlora": 0.95, "bitfit": 0.98, "tent": 1.0, "ptq": None}


def main():
    a = parse()
    set_seed(P.SEED)
    crit = {"loss_drop": LOSS_DROP.get(a.method, 0.8), "metric_min": 0.05}
    job_factory = lambda: P.Job(a.name, GROUP[a.method], STAGE.get(a.method, "S-train"),  # noqa: E731
                                METRIC.get(a.method, "mAP50_FL36_36cls"), baseline=0.0, criteria=crit)

    def body(job):
        ctx = Ctx(a)
        job.extra(method=a.method, args={k: v for k, v in vars(a).items() if v is not None})
        sizes = [int(s) for s in a.sizes.split(",")]
        fn = {"base": lambda: m_scratch(ctx, job), "amp": lambda: m_scratch(ctx, job, amp=True),
              "student": lambda: m_scratch(ctx, job, student=True), "kd": lambda: m_kd(ctx, job),
              "dynscale": lambda: m_scratch(ctx, job, sizes=sizes), "dr": lambda: m_scratch(ctx, job, dr=True),
              "prune": lambda: m_prune(ctx, job), "ptq": lambda: m_ptq(ctx, job), "qat": lambda: m_qat(ctx, job),
              "lora": lambda: m_peft(ctx, job, "lora"), "qlora": lambda: m_peft(ctx, job, "qlora"),
              "bitfit": lambda: m_peft(ctx, job, "bitfit"), "cl_a": lambda: m_cl_a(ctx, job),
              "cl_ft": lambda: m_cl_b(ctx, job, "cl_ft"), "cl_ewc": lambda: m_cl_b(ctx, job, "cl_ewc"),
              "cl_lwf": lambda: m_cl_b(ctx, job, "cl_lwf"), "cl_er": lambda: m_cl_b(ctx, job, "cl_er"),
              "tent": lambda: m_tent(ctx, job)}[a.method]
        job.finish(fn())
    P.run_guarded(job_factory, body)


if __name__ == "__main__":
    main()
