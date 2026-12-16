"""使用固定或混合降质训练 SRResNet，按完整 epoch 保存和恢复。"""

import argparse
import glob
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import srlib as S

SEED = 0
LAYOUT = torch.channels_last


class Patches(Dataset):
    def __init__(self, npy, crop=0):
        self.npy = npy
        self.mm = np.load(npy, mmap_mode="r")
        if self.mm.dtype != np.uint8 or self.mm.ndim != 4 or self.mm.shape[-1] != 3:
            raise ValueError(f"{npy}: expected NHWC uint8 patches")
        self.shape = self.mm.shape
        self.crop = crop
        if not 0 <= crop <= min(self.shape[1:3]):
            raise ValueError("Invalid patch crop size")
        self.flips = self.offsets = None

    def __getstate__(self):
        return {**self.__dict__, "mm": None}  # spawn 的 worker 单独打开 memmap

    def __len__(self):
        return self.shape[0]

    def prepare_epoch(self, rng):
        self.flips = rng.integers(0, 2, size=(len(self), 2), dtype=np.uint8)
        if self.crop:
            limits = np.array(self.shape[1:3]) - self.crop + 1
            self.offsets = rng.integers(0, limits, size=(len(self), 2))

    def __getitem__(self, index):
        if self.mm is None:
            self.mm = np.load(self.npy, mmap_mode="r")
        patch = self.mm[index]
        if self.crop:
            y, x = self.offsets[index]
            patch = patch[y:y + self.crop, x:x + self.crop]
        if self.flips[index, 0]:
            patch = patch[:, ::-1]
        if self.flips[index, 1]:
            patch = patch[::-1, :]
        return torch.from_numpy(patch.copy())


def configure_cuda(gpu):
    torch.cuda.set_device(gpu)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if hasattr(torch.backends, "fp32_precision"):
        torch.backends.fp32_precision = "ieee"
        torch.backends.cudnn.fp32_precision = "ieee"
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    else:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    return torch.device("cuda", gpu)


def create_model(scale, dev):
    return S.SRResNet(scale=scale).to(device=dev, memory_format=LAYOUT)


def train_step(net, opt, hr, degrade, scale):
    lr = S.degrade(degrade, hr, scale).contiguous(memory_format=LAYOUT)
    opt.zero_grad(set_to_none=True)
    loss = F.l1_loss(net(lr), hr)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
    opt.step()
    return loss.detach()


@torch.inference_mode()
def validation_batches(paths, crop, scale, degrade, dev):
    """缓存 CPU 上的固定验证对，避免每轮重复读 PNG 和计算降质。"""
    batches = []
    # 相同大小才可合并，兼容自定义验证集。
    imgs = (S.load_hr_crop(path, crop, scale) for path in paths)
    for _, group in itertools.groupby(imgs, key=lambda image: image.shape):
        while batch := list(itertools.islice(group, 4)):
            hr = torch.stack(batch).to(device=dev, dtype=torch.float32).div_(255.0)
            lr = S.degrade(degrade, hr, scale)
            batches.append((S.rgb_to_y(hr).cpu(), lr.cpu()))
    return batches


@torch.inference_mode()
def evaluate(net, batches, scale, dev):
    net.eval()
    values = []
    for yh, lr in batches:
        sr = net(lr.to(device=dev, memory_format=LAYOUT)).clamp_(0, 1)
        ys = S.rgb_to_y(sr)
        yh = yh.to(dev)
        values.append(torch.stack((S.psnr_per_image(yh, ys, scale),
                                   S.ssim_per_image(yh, ys, scale)), dim=1))
    net.train()
    return torch.cat(values).double().mean(0).tolist()


def atomic_text(path, text):
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def atomic_save(path, value):
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(value, temp)
    temp.replace(path)


def export_epoch(outdir, history, best, write_best):
    if write_best:
        atomic_save(outdir / "best.pt", best)
    atomic_text(outdir / "log.jsonl", "".join(
        json.dumps(record, allow_nan=False) + "\n" for record in history
    ))


def train(a):
    dev = configure_cuda(a.gpu)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    order = torch.Generator().manual_seed(SEED)
    augmentation = np.random.default_rng(SEED)
    mix = np.random.default_rng(SEED)
    worker_rng = torch.Generator().manual_seed(SEED)
    net = create_model(a.scale, dev)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs,
                                                       eta_min=a.lr * 0.05)

    paths = sorted(glob.glob(os.path.join(a.val_dir, "*.png")))
    if not paths:
        raise ValueError(f"No validation images in {a.val_dir}")
    ds = Patches(a.npy, a.patch_crop)
    samples_per_epoch = a.batch * a.steps_per_epoch
    if len(ds) < samples_per_epoch:
        raise ValueError(f"Requested {samples_per_epoch} samples per epoch, only {len(ds)} available")
    validation_degrade = "bicubic" if a.degrade == "mix" else a.degrade
    config = {k: v for k, v in vars(a).items() if k not in ("resume", "stop_after_epoch")}
    config.update(seed=SEED, dtype="FP32", layout="channels_last",
                  validation_degrade=validation_degrade, validation_images=len(paths),
                  patch_shape=list(ds.shape[1:]), steps_total=a.epochs * a.steps_per_epoch,
                  samples_total=a.epochs * samples_per_epoch)
    outdir = Path("exp") / a.exp
    state_path = outdir / "last.pt"
    start, step, history, best = 0, 0, [], None

    if a.resume:
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        if state["args"] != config:
            raise ValueError("Resume settings differ from the saved training configuration")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        order.set_state(state["order_rng"])
        worker_rng.set_state(state["worker_rng"])
        augmentation.bit_generator.state = state["augmentation_rng"]
        mix.bit_generator.state = state["mix_rng"]
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"], dev)
        start, step = state["epoch"] + 1, state["step"]
        history, best = state["history"], state["best"]
        # last.pt 先提交，恢复时从它修复可能尚未导出的日志和最佳权重。
        export_epoch(outdir, history, best, write_best=True)
    elif outdir.exists() and any(outdir.iterdir()):
        args_path = outdir / "args.json"
        fresh_retry = (args_path.is_file() and json.loads(args_path.read_text()) == config
                       and not any((outdir / name).exists()
                                   for name in ("last.pt", "best.pt", "log.jsonl")))
        if not fresh_retry:
            raise FileExistsError(f"{outdir} already contains a run; use --resume or a new --exp")

    outdir.mkdir(parents=True, exist_ok=True)
    atomic_text(outdir / "args.json", json.dumps(config, indent=2) + "\n")
    end = a.stop_after_epoch if a.stop_after_epoch is not None else a.epochs
    if end < start:
        raise ValueError("--stop-after-epoch precedes the saved epoch")
    print(f"START {a.exp} batch={a.batch} epoch={start + 1}..{end} "
          f"step={step}/{config['steps_total']} val={len(paths)} ({validation_degrade})", flush=True)
    batches = validation_batches(paths, a.eval_crop, a.scale, validation_degrade, dev) if start < end else []
    for ep in range(start, end):
        t0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(dev)
        epoch_lr = opt.param_groups[0]["lr"]
        indices = torch.randperm(len(ds), generator=order)[:samples_per_epoch].numpy()
        ds.prepare_epoch(augmentation)
        digest = hashlib.sha256(indices.tobytes() + ds.flips[indices].tobytes())
        if ds.offsets is not None:
            digest.update(ds.offsets[indices].tobytes())
        dl = DataLoader(ds, batch_size=a.batch, sampler=indices.tolist(),
                        num_workers=a.workers, pin_memory=True, generator=worker_rng)
        if a.degrade == "mix":
            choices = [S.FIXED_DEGRADATIONS[i] for i in mix.integers(0, 3, size=len(dl))]
        else:
            choices = [a.degrade] * len(dl)
        counts = {name: choices.count(name) for name in S.FIXED_DEGRADATIONS}
        losses = torch.zeros((), device=dev)
        for nb, (hr, name) in enumerate(zip(dl, choices, strict=True), start=1):
            hr = hr.to(device=dev, dtype=torch.float32, non_blocking=True).div_(255.0)
            hr = hr.permute(0, 3, 1, 2)
            losses.add_(train_step(net, opt, hr, name, a.scale))
            step += 1
            if nb % 50 == 0 or nb == len(dl):
                loss_avg = losses.item() / nb
                if not math.isfinite(loss_avg):
                    raise FloatingPointError(f"non-finite training loss at step {step}")
                ms = (time.perf_counter() - t0) / nb * 1000
                print(f"STEP {a.exp} epoch={ep + 1}/{a.epochs} {nb}/{len(dl)} "
                      f"total={step}/{config['steps_total']} loss={loss_avg:.5f} {ms:.0f}ms/step",
                      flush=True)
        sched.step()
        vp, vs = evaluate(net, batches, a.scale, dev)
        if not (math.isfinite(vp) and math.isfinite(vs)):
            raise FloatingPointError(f"non-finite validation metric at step {step}")
        record = dict(epoch=ep, step=step, steps_this_epoch=len(dl), samples=step * a.batch,
                      lr=epoch_lr, next_lr=opt.param_groups[0]["lr"],
                      loss=loss_avg, val_psnr=vp, val_ssim=vs, degrade_counts=counts,
                      batch_order_sha256=digest.hexdigest(),
                      degrade_sequence_sha256=hashlib.sha256(",".join(choices).encode()).hexdigest(),
                      peak_GiB=round(torch.cuda.max_memory_allocated(dev) / 1024**3, 3),
                      sec=round(time.perf_counter() - t0, 2))
        history.append(record)
        improved = best is None or vp > best["val_psnr"]
        if improved:
            best = dict(model={k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
                        args=config, epoch=ep, step=step, val_psnr=vp)
        atomic_save(state_path, dict(model=net.state_dict(), optimizer=opt.state_dict(),
                                     scheduler=sched.state_dict(), args=config, epoch=ep, step=step,
                                     history=history, best=best, order_rng=order.get_state(),
                                     worker_rng=worker_rng.get_state(),
                                     augmentation_rng=augmentation.bit_generator.state,
                                     mix_rng=mix.bit_generator.state, torch_rng=torch.get_rng_state(),
                                     cuda_rng=torch.cuda.get_rng_state(dev)))
        export_epoch(outdir, history, best, write_best=improved)
        print("EPOCH", json.dumps(record), flush=True)

    print(f"{'DONE' if end == a.epochs else 'PAUSED'} {a.exp} step={step} "
          f"best_val_psnr={best['val_psnr']:.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--degrade", default="bicubic", choices=list(S.DEGRADE))
    ap.add_argument("--npy", default="exp/patches_192.npy")
    ap.add_argument("--val_dir", default="data/DIV2K_valid_HR")
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--eval_crop", type=int, default=256)
    ap.add_argument("--patch_crop", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=int, default=36)
    ap.add_argument("--steps_per_epoch", type=int, default=500)
    ap.add_argument("--workers", type=int, default=0 if os.name == "nt" else 4)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--stop-after-epoch", type=int)
    a = ap.parse_args()
    if min(a.batch, a.epochs, a.steps_per_epoch) < 1 or a.workers < 0 or a.lr <= 0:
        ap.error("batch, epochs, steps and lr must be positive; workers must be nonnegative")
    if a.stop_after_epoch is not None and not 1 <= a.stop_after_epoch <= a.epochs:
        ap.error("--stop-after-epoch must be between 1 and --epochs")
    if a.scale < 1 or a.scale & (a.scale - 1):
        ap.error("--scale must be a power of two")
    train(a)


if __name__ == "__main__":
    main()
