"""从 DIV2K 训练集预裁 HR patch，避免训练时 I/O 成为瓶颈。

输出: uint8 memmap .npy 文件，形状 (N, patch, patch, 3)。
2K 分辨率 PNG 的在线解码约 20ms/张，比前向+反向传播还慢，
因此提前裁好 patch 存成 memmap，训练时直接索引读取。

默认配置: 800 张 DIV2K 图 × 40 patch/张 = 32,000 个 192×192 patch ≈ 3.5 GB。
正式实验每轮 500 次更新，训练 36 轮。
"""
import argparse, glob, os
from pathlib import Path
import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/DIV2K_train_HR",
                    help="DIV2K 训练集 HR 图像目录")
    ap.add_argument("--patch", type=int, default=192,
                    help="patch 边长 (像素)")
    ap.add_argument("--per_img", type=int, default=40,
                    help="每张图随机裁多少个 patch")
    ap.add_argument("--out", default="exp/patches_192.npy")
    a = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(a.data, "*.png")))
    if not paths or min(a.patch, a.per_img) < 1:
        ap.error("需要训练图像，且 --patch 和 --per_img 必须为正数")
    output = Path(a.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(f".{output.name}.{os.getpid()}.tmp")

    N = len(paths) * a.per_img
    # 创建内存映射文件，数据直接写入磁盘，不占 RAM
    mm = np.lib.format.open_memmap(temp, mode="w+", dtype=np.uint8,
                                   shape=(N, a.patch, a.patch, 3))
    rng = np.random.default_rng(0)  # 固定种子，保证可复现
    k = 0
    try:
        for i, p in enumerate(paths):
            with Image.open(p) as source:
                im = np.asarray(source.convert("RGB"), dtype=np.uint8)
            h, w = im.shape[:2]
            if min(h, w) < a.patch:
                raise ValueError(f"{p}: 图像尺寸 {w}x{h} 小于 patch 尺寸 {a.patch}")
            for _ in range(a.per_img):
                y = rng.integers(0, h - a.patch + 1)
                x = rng.integers(0, w - a.patch + 1)
                mm[k] = im[y:y + a.patch, x:x + a.patch]
                k += 1
            if (i + 1) % 200 == 0:
                print(f"  {i+1}/{len(paths)}  patches={k}", flush=True)
        mm.flush()
        print(f"saved {a.out}  shape={mm.shape}  {mm.nbytes/1e9:.2f} GB", flush=True)
    except BaseException:
        del mm
        temp.unlink(missing_ok=True)
        raise
    del mm
    temp.replace(output)


if __name__ == "__main__":
    main()
