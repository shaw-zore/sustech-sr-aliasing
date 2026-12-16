"""交叉评测。保留原有汇总，并在同一 JSON 中保存逐图指标。"""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch

import srlib as S
from train import LAYOUT, atomic_text, configure_cuda, create_model


def load_net(tag, dev, scale=4, exp_root=Path("exp")):
    path = exp_root / tag / "best.pt"
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("args", {}).get("scale", scale) != scale:
        raise ValueError(f"{path}: checkpoint scale does not match x{scale}")
    net = create_model(scale, dev)
    net.load_state_dict(ck["model"])
    return net.eval(), ck["epoch"], ck["val_psnr"]


def list_images(directory):
    extensions = {".png", ".jpg", ".jpeg", ".bmp"}
    return sorted(p for p in Path(directory).iterdir() if p.is_file() and p.suffix.lower() in extensions)


def save_png(x, path):
    rgb = (x.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    Image.fromarray(rgb).save(path)


def image_batches(paths, crop, scale, batch=4):
    images = ((path, S.load_hr_crop(path, crop, scale)) for path in paths)
    for _, group in itertools.groupby(images, key=lambda item: item[1].shape):
        while items := list(itertools.islice(group, batch)):
            yield [item[0] for item in items], torch.stack([item[1] for item in items])


def reconstruct(hr, degrade, nets, scale):
    lr = S.degrade(degrade, hr, scale).contiguous(memory_format=LAYOUT)
    outputs = {"bicubic_up": S.up_bicubic(lr, scale).clamp_(0, 1)}
    outputs.update({f"sr_{tag}": net(lr).clamp_(0, 1) for tag, net in nets.items()})
    return lr, outputs


@torch.inference_mode()
def eval_set(paths, degrade, nets, dev, scale=4, crop=256, save_dir=None, n_save=0,
             require_full_crop=False):
    per_image = {}
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
    for names, hr in image_batches(paths, crop, scale):
        if require_full_crop and hr.shape[-2:] != (crop, crop):
            raise ValueError(f"{names[0]}: image is smaller than the required {crop}x{crop} crop")
        hr = hr.to(device=dev, dtype=torch.float32).div_(255.0)
        lr, outputs = reconstruct(hr, degrade, nets, scale)
        yh = S.rgb_to_y(hr)
        results = {}
        for method, sr in outputs.items():
            y = S.rgb_to_y(sr)
            results[method] = torch.stack((S.psnr_per_image(yh, y, scale),
                                            S.ssim_per_image(yh, y, scale)), dim=1).cpu().tolist()
        for index, path in enumerate(names):
            if path.name in per_image:
                raise ValueError(f"Duplicate image name: {path.name}")
            per_image[path.name] = {
                method: dict(psnr=values[index][0], ssim=values[index][1])
                for method, values in results.items()
            }
            if save_dir is not None and len(per_image) <= n_save:
                save_png(hr[index], save_dir / f"{path.stem}_HR.png")
                save_png(lr[index], save_dir / f"{path.stem}_LR_{degrade}.png")
                for method, sr in outputs.items():
                    save_png(sr[index], save_dir / f"{path.stem}_{method}.png")
    first = next(iter(per_image.values()))
    summary = {}
    for method in first:
        summary[method] = {}
        for metric, decimals in (("psnr", 3), ("ssim", 4)):
            scores = [entry[method][metric] for entry in per_image.values()]
            if not all(math.isfinite(value) for value in scores):
                raise ValueError(f"Non-finite {metric} for {method}")
            summary[method][metric] = round(float(np.mean(scores)), decimals)
    return summary, per_image


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--degrade", required=True, choices=list(S.DEGRADE))
    ap.add_argument("--tags", required=True, help="Comma-separated experiment names")
    ap.add_argument("--val_dir", default="data/DIV2K_valid_HR")
    ap.add_argument("--test_dir", default="data/BSDS500_test")
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--save", type=int, default=0)
    ap.add_argument("--exp-root", type=Path, default=Path("exp"))
    ap.add_argument("--formal", action="store_true", help="Require the full x4 protocol")
    a = ap.parse_args()
    tags = [t.strip() for t in a.tags.split(",")]
    if not all(tags) or len(tags) != len(set(tags)):
        ap.error("--tags must contain unique nonempty experiment names")
    missing = [str(a.exp_root / tag / "best.pt") for tag in tags
               if not (a.exp_root / tag / "best.pt").is_file()]
    if missing:
        ap.error("Missing requested checkpoint(s): " + ", ".join(missing))
    if a.scale < 1 or a.scale & (a.scale - 1) or a.crop <= 2 * a.scale or a.save < 0:
        ap.error("Invalid scale, crop or number of images to save")

    splits = {"val": list_images(a.val_dir), "test": list_images(a.test_dir)}
    if not all(splits.values()):
        ap.error("Both validation and test directories must contain images")
    if a.formal and (a.degrade not in S.FIXED_DEGRADATIONS or a.scale != 4 or a.crop != 256
                     or set(tags) != {"bicubic", "kaiser", "mix"}
                     or [len(splits[s]) for s in ("val", "test")] != [100, 200]):
        ap.error("Formal evaluation requires x4, crop=256, 100 validation and 200 test images, "
                 "and checkpoints bicubic, kaiser, mix")

    dev = configure_cuda(a.gpu)
    torch.manual_seed(0)
    nets, meta = {}, {}
    for tag in tags:
        nets[tag], epoch, vp = load_net(tag, dev, a.scale, a.exp_root)
        checkpoint = a.exp_root / tag / "best.pt"
        meta[tag] = dict(best_epoch=epoch, best_val_psnr=round(vp, 3),
                         sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    res = {"degrade": a.degrade, "scale": a.scale, "crop": a.crop, "models": meta,
           "splits": {}, "per_image": {}, "counts": {}}
    for split, paths in splits.items():
        save_dir = None
        if split == "test" and a.save:
            save_dir = a.exp_root / f"samples_{a.degrade}_x{a.scale}"
        summary, details = eval_set(paths, a.degrade, nets, dev, a.scale, a.crop,
                                    save_dir, a.save, require_full_crop=a.formal)
        res["splits"][split] = summary
        res["per_image"][split] = details
        res["counts"][split] = len(details)
        print(f"\n[{a.degrade} / {split}] n={len(details)}", flush=True)
        for method, metrics in summary.items():
            print(f"  {method:20s} PSNR={metrics['psnr']:7.3f} SSIM={metrics['ssim']:.4f}", flush=True)
    path = a.exp_root / f"eval_{a.degrade}_x{a.scale}.json"
    atomic_text(path, json.dumps(res, indent=2, allow_nan=False) + "\n")
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
