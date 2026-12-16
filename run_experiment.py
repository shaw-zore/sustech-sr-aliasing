"""执行三种 x4 训练、三列交叉评测及图表生成，可从已提交的轮次恢复。"""

import argparse
from contextlib import contextmanager
import gc
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image
import torch

import srlib as S
from train import LAYOUT, atomic_text, configure_cuda, create_model, train_step

ROOT = Path("exp")
TAGS = ("bicubic", "kaiser", "mix")
BATCH_SIZES = (64, 32, 16, 8, 4, 2, 1)
DATASETS = (
    ("DIV2K_train_HR", ".png", 800, 192),
    ("DIV2K_valid_HR", ".png", 100, 256),
    ("BSDS500_test", ".jpg", 200, 256),
)


def run(script, *args):
    command = [sys.executable, "-u", script, *map(str, args)]
    print("RUN", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, check=True)


@contextmanager
def experiment_lock():
    ROOT.mkdir(exist_ok=True)
    with (ROOT / ".run.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError("An experiment is already running") from error
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield


def prepare_data():
    result = {}
    for name, suffix, count, min_size in DATASETS:
        images = sorted(Path("data", name).glob(f"*{suffix}"))
        if len(images) != count:
            raise ValueError(f"{name}: expected {count} {suffix} images, found {len(images)}")
        for path in images:
            with Image.open(path) as image:
                image.load()
                if min(image.size) < min_size:
                    raise ValueError(f"{path}: expected both dimensions >= {min_size}, got {image.size}")
        result[name] = {"count": len(images), "names": [path.name for path in images]}
        print(f"DATA {name}: decoded {len(images)} images", flush=True)
    patch_path = ROOT / "patches_192.npy"
    if not patch_path.exists():
        run("prep_patches.py")
    patches = np.load(patch_path, mmap_mode="r")
    if patches.shape != (32000, 192, 192, 3) or patches.dtype != np.uint8:
        raise ValueError(f"{patch_path}: expected uint8 (32000, 192, 192, 3)")
    result["patches"] = {"shape": list(patches.shape), "dtype": str(patches.dtype), "seed": 0}
    atomic_text(ROOT / "data_manifest.json", json.dumps(result, indent=2) + "\n")
    print(f"PATCH {patch_path}: {patches.shape}, {patches.dtype}", flush=True)


def trial(batch, degrade, dev):
    torch.manual_seed(0)
    net = create_model(4, dev)
    opt = torch.optim.Adam(net.parameters(), lr=2e-4)
    hr = torch.rand(batch, 3, 192, 192, device=dev).contiguous(memory_format=LAYOUT)
    # 预热包括首次 Adam 状态分配和 cuDNN 算法初始化。
    for _ in range(4):
        loss = train_step(net, opt, hr, degrade, 4)
    torch.cuda.synchronize(dev)
    start = time.perf_counter()
    iterations = 8
    for _ in range(iterations):
        loss = train_step(net, opt, hr, degrade, 4)
    torch.cuda.synchronize(dev)
    if not math.isfinite(loss.item()):
        raise FloatingPointError("Non-finite loss during batch-size preflight")
    return {"ms_per_step": (time.perf_counter() - start) * 1000 / iterations,
            "peak_reserved_MiB": torch.cuda.max_memory_reserved(dev) / 1024**2,
            "free_after_MiB": torch.cuda.mem_get_info(dev)[0] / 1024**2}


def select_batch():
    dev = configure_cuda(0)
    trials = []
    for batch in BATCH_SIZES:
        successful = True
        for degrade in S.FIXED_DEGRADATIONS:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            record = {"batch": batch, "degrade": degrade,
                      "free_before_MiB": torch.cuda.mem_get_info(dev)[0] / 1024**2}
            try:
                record.update(trial(batch, degrade, dev))
                record["status"] = "ok" if record["free_after_MiB"] >= 512 else "low_headroom"
            except torch.cuda.OutOfMemoryError:
                record["status"] = "oom"
            trials.append(record)
            print("PREFLIGHT", json.dumps(record), flush=True)
            if record["status"] != "ok":
                successful = False
                break
        if successful:
            gc.collect()
            torch.cuda.empty_cache()
            result = {"batch": batch, "trials": trials, "precision": "FP32",
                      "torch": torch.__version__, "cuda": torch.version.cuda,
                      "device": torch.cuda.get_device_name(dev), "min_free_MiB": 512}
            atomic_text(ROOT / "preflight.json", json.dumps(result, indent=2) + "\n")
            return result
    raise RuntimeError("No batch size completed all three degradations with 512 MiB headroom")


def records(tag):
    return [json.loads(line) for line in (ROOT / tag / "log.jsonl").read_text().splitlines()]


def verify_resume():
    with tempfile.TemporaryDirectory(prefix="_smoke_", dir=ROOT) as temp:
        work = Path(temp)
        val = work / "val"
        val.mkdir()
        for path in sorted(Path("data/DIV2K_valid_HR").glob("*.png"))[:2]:
            shutil.copyfile(path, val / path.name)
        full, interrupted = (str(work.relative_to(ROOT.resolve()) / name) for name in ("full", "resume"))
        options = ("--degrade", "mix", "--batch", 1, "--workers", 0, "--epochs", 2,
                   "--steps_per_epoch", 3, "--val_dir", val)
        run("train.py", "--exp", full, *options)
        run("train.py", "--exp", interrupted, *options, "--stop-after-epoch", 1)
        run("train.py", "--exp", interrupted, *options, "--resume")
        fields = ("step", "lr", "next_lr", "loss", "val_psnr", "val_ssim", "degrade_counts",
                  "batch_order_sha256", "degrade_sequence_sha256")
        expected, resumed = records(full), records(interrupted)
        if [r["step"] for r in resumed] != [3, 6] or any(
            any(left[k] != right[k] for k in fields)
            for left, right in zip(expected, resumed, strict=True)
        ):
            raise ValueError("Resume changed the learning rate, data, degradation or metrics")
        ends = [torch.load(ROOT / tag / "last.pt", map_location="cpu", weights_only=False)
                for tag in (full, interrupted)]
        if any(not torch.equal(left, ends[1]["model"][key]) for key, left in ends[0]["model"].items()):
            raise ValueError("Resume changed model weights")
    atomic_text(ROOT / "resume_check.json", json.dumps({"steps": [3, 6], "matched": list(fields),
                                                       "weights_equal": True}, indent=2) + "\n")
    print("VERIFIED resume: identical LR, data order, degradations, metrics and weights", flush=True)


def verify_training(batch):
    histories = {}
    configs = {}
    for tag in TAGS:
        folder = ROOT / tag
        cfg = json.loads((folder / "args.json").read_text())
        configs[tag] = {k: v for k, v in cfg.items() if k not in ("exp", "degrade", "validation_degrade")}
        expected_settings = {"batch": batch, "scale": 4, "epochs": 36, "steps_per_epoch": 500,
                             "workers": 0, "seed": 0, "patch_shape": [192, 192, 3],
                             "validation_images": 100, "lr": 2e-4}
        if (cfg["degrade"] != tag or cfg["exp"] != tag
                or cfg["validation_degrade"] != ("kaiser" if tag == "kaiser" else "bicubic")
                or any(cfg.get(k) != v for k, v in expected_settings.items())):
            raise ValueError(f"{tag}: unexpected training settings")
        history = records(tag)
        histories[tag] = history
        if ([r["step"] for r in history] != list(range(500, 18001, 500))
                or any(r["samples"] != r["step"] * batch or r["steps_this_epoch"] != 500
                       or sum(r["degrade_counts"].values()) != 500 for r in history)
                or any(r["degrade_counts"][tag] != 500 for r in history if tag != "mix")):
            raise ValueError(f"{tag}: training did not complete exactly 18,000 updates")
        best_rec = max(history, key=lambda record: record["val_psnr"])
        best = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        if (best["epoch"], best["val_psnr"], best["step"], best["args"]) != (
                best_rec["epoch"], best_rec["val_psnr"], best_rec["step"], cfg):
            raise ValueError(f"{tag}: best checkpoint does not match validation history")
        print(f"VERIFIED {tag}: steps=18000 best_epoch={best['epoch'] + 1} "
              f"best_val_psnr={best['val_psnr']:.6f}", flush=True)
    for tag in TAGS[1:]:
        if configs[tag] != configs[TAGS[0]]:
            raise ValueError(f"{tag}: models do not share the same training settings")
        fields = ("lr", "next_lr", "batch_order_sha256")
        for reference, compared in zip(histories[TAGS[0]], histories[tag], strict=True):
            if any(reference[k] != compared[k] for k in fields):
                raise ValueError(f"{tag}: learning rate or data sequence differs")
    if any(sum(r["degrade_counts"][name] for r in histories["mix"]) == 0
           for name in S.FIXED_DEGRADATIONS):
        raise ValueError("mix did not use all three degradations")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--probe-gpu", action="store_true", help=argparse.SUPPRESS)
    a = parser.parse_args()
    if a.probe_gpu:
        select_batch()
        return
    with experiment_lock():
        if not (ROOT / "data_manifest.json").exists():
            prepare_data()
        path = ROOT / "preflight.json"
        if not path.exists():
            run("run_experiment.py", "--probe-gpu")
        preflight = json.loads(path.read_text())
        batch = preflight["batch"]
        if not (ROOT / "resume_check.json").exists():
            verify_resume()
        if a.preflight_only:
            return
        for tag in TAGS:
            resume = ["--resume"] if (ROOT / tag / "last.pt").is_file() else []
            run("train.py", "--exp", tag, "--degrade", tag, "--batch", batch, "--workers", 0,
                "--epochs", 36, "--steps_per_epoch", 500, *resume)
        verify_training(batch)
        for degrade in S.FIXED_DEGRADATIONS:
            run("eval_sr.py", "--degrade", degrade, "--tags", ",".join(TAGS), "--formal")
        run("analyze_sr.py")


if __name__ == "__main__":
    main()
