"""用 Python 标准库从归档的逐图记录重算报告表 I，并核对权重。"""

import csv
import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import fmean


EXP = Path(__file__).resolve().parent / "exp"
DEGRADATIONS = ("bicubic", "kaiser", "gauss")
MODELS = ("bicubic", "kaiser", "mix")
METHODS = ("bicubic_up", *(f"sr_{model}" for model in MODELS))


def main():
    with (EXP / "analysis/cross_degradation_matrix.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    table = {(row["test_degrade"], row["method"]): row for row in rows}
    expected = {(d, m) for d in DEGRADATIONS for m in METHODS}
    if table.keys() != expected or len(rows) != len(expected):
        raise ValueError("交叉评测表应含 12 个不同的测试条件与方法组合")

    hashes = {m: hashlib.sha256((EXP / m / "best.pt").read_bytes()).hexdigest() for m in MODELS}
    test_names = None
    print("测试降质   重建方法       平均 PSNR   平均 SSIM   相对基线 PSNR")
    for degradation in DEGRADATIONS:
        data = json.loads((EXP / f"eval_{degradation}_x4.json").read_bytes())
        records = data["per_image"]["test"]
        if len(records) != 200 or (test_names is not None and set(records) != test_names):
            raise ValueError(f"{degradation} 的测试图像清单不符")
        test_names = set(records)
        for model, digest in hashes.items():
            if data["models"][model]["sha256"] != digest:
                raise ValueError(f"{degradation} 对应的 {model} 权重哈希不符")

        baseline = fmean(image["bicubic_up"]["psnr"] for image in records.values())
        for method in METHODS:
            row = table[degradation, method]
            means = {key: fmean(img[method][key] for img in records.values()) for key in ("psnr", "ssim")}
            for key, value in means.items():
                if not isclose(value, float(row[key]), rel_tol=0, abs_tol=1e-10):
                    raise ValueError(f"{degradation}/{method} 的 {key} 汇总有差异")
            gain = means["psnr"] - baseline
            print(f"{degradation:9}  {method:11}  {means['psnr']:9.3f}  {means['ssim']:10.4f}  {gain:+10.3f} dB")
        wins = sum(img["sr_mix"]["psnr"] > img["bicubic_up"]["psnr"] for img in records.values())
        print(f"Mix 的逐图 PSNR 超过基线：{wins}/{len(records)}")


if __name__ == "__main__":
    main()
