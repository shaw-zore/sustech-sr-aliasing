"""从正式评测 JSON 和 checkpoint 生成混叠、交叉评测及频谱图表。"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from aliasing import alias_outputs, save_figure, write_csv
from eval_sr import image_batches, list_images, load_net, reconstruct
import srlib as S
from train import configure_cuda

TAGS = ("bicubic", "kaiser", "mix")
METHODS = ("bicubic_up", "sr_bicubic", "sr_kaiser", "sr_mix")
DEGRADES = S.FIXED_DEGRADATIONS
LABELS = ("Bicubic upsampling", "SR Bicubic", "SR Kaiser", "SR Mix")
SHORT = ("Bicubic up", "SR Bicubic", "SR Kaiser", "SR Mix")
CROP = 256
SCALE = 4
EXAMPLE_SIZE = 128


def read_evaluations(exp, test_paths, weight_hashes):
    expected = {path.name for path in test_paths}
    if len(expected) != 200:
        raise ValueError(f"Analysis requires the 200 BSDS500 test images, found {len(expected)}")
    scores = {}
    for degrade in DEGRADES:
        path = exp / f"eval_{degrade}_x4.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        if (record["scale"], record["crop"], record["degrade"]) != (SCALE, CROP, degrade):
            raise ValueError(f"{path}: evaluation protocol differs")
        if record["counts"] != {"val": 100, "test": 200}:
            raise ValueError(f"{path}: incomplete evaluation data")
        if {tag: meta["sha256"] for tag, meta in record["models"].items()} != weight_hashes:
            raise ValueError(f"{path}: checkpoint bytes differ from evaluated weights; rerun evaluation")
        images = record["per_image"]["test"]
        if images.keys() != expected or any(set(scores) != set(METHODS) for scores in images.values()):
            raise ValueError(f"{path}: image roster or requested methods are incomplete")
        if set(record["splits"]["test"]) != set(METHODS):
            raise ValueError(f"{path}: incomplete summary")
        for method in METHODS:
            for metric, decimals in (("psnr", 3), ("ssim", 4)):
                values = np.array([m[method][metric] for m in images.values()])
                summary = record["splits"]["test"][method][metric]
                if not np.isfinite(values).all() or round(float(values.mean()), decimals) != summary:
                    raise ValueError(f"{path}: per-image values disagree with summary for {method}/{metric}")
            scores[degrade, method] = {
                metric: np.array([images[key][method][metric] for key in sorted(expected)]).mean()
                for metric in ("psnr", "ssim")
            }
    return scores


def gain_rank_cases(exp, degrade):
    data = json.loads((exp / f"eval_{degrade}_x4.json").read_text(encoding="utf-8"))
    ranked = sorted((v["sr_mix"]["psnr"] - v["bicubic_up"]["psnr"], name)
                    for name, v in data["per_image"]["test"].items())
    return dict(zip(("minimum", "median", "maximum"),
                    (ranked[0], ranked[len(ranked) // 2], ranked[-1]), strict=True))


def frequency_grid():
    size = CROP - 2 * SCALE
    window = np.hanning(size)[:, None] * np.hanning(size)[None, :]
    freq = np.fft.fftshift(np.fft.fftfreq(size))
    fx, fy = np.meshgrid(freq, freq)
    radius_bins = np.floor(np.hypot(fx, fy) * size).astype(np.intp)
    counts = np.bincount(radius_bins.ravel())
    # LR 的二维无折叠频域是方形。径向曲线的阈值仅代表沿坐标轴的截止频率。
    outside = np.maximum(np.abs(fx), np.abs(fy)) > 0.125
    return window, freq, radius_bins, counts, outside


def power_spectrum(image, window):
    spectrum = np.fft.fftshift(np.fft.fft2((image - image.mean()) * window, norm="ortho"))
    return np.abs(spectrum) ** 2 / np.mean(window ** 2)


def image_strip(hr, lr, outputs, images, degrade, outdir):
    fig, panels = plt.subplots(3, 6, figsize=(11.2, 6.1), layout="constrained")
    headings = ("HR", f"{degrade.capitalize()} LR", *SHORT)
    for col, title in enumerate(headings):
        panels[0, col].set_title(title, fontsize=10, pad=7)
    start = (CROP - EXAMPLE_SIZE) // 2
    stop = start + EXAMPLE_SIZE
    for row, (position, (gain, name)) in enumerate(images.items()):
        views = [hr[name][start:stop, start:stop],
                 lr[name][start // SCALE:stop // SCALE, start // SCALE:stop // SCALE],
                 *(outputs[name][m][start:stop, start:stop] for m in METHODS)]
        for col, (panel, rgb) in enumerate(zip(panels[row], views, strict=True)):
            panel.imshow(np.clip(rgb, 0, 1), interpolation="nearest")
            panel.set_xticks([])
            panel.set_yticks([])
            for spine in panel.spines.values():
                spine.set_visible(False)
            if col == 0:
                panel.set_ylabel(f"{position.capitalize()}\n{name}\nMix {gain:+.2f} dB",
                                 fontsize=8, rotation=0, labelpad=40, va="center")
    save_figure(fig, outdir / f"examples_{degrade}")


def spectral_strip(powers, freq, degrade, name, outdir):
    fig, axes = plt.subplots(2, 5, figsize=(12.0, 5.1))
    fig.subplots_adjust(left=0.065, right=0.895, bottom=0.115, top=0.855, wspace=0.22, hspace=0.24)
    names = ("HR", *METHODS)
    limits = (freq[0] - 0.5 / freq.size, freq[-1] + 0.5 / freq.size) * 2
    upper = 10 * np.log10(max(powers["HR"].max(), 1e-12))
    lower = upper - 65
    for col, (key, title) in enumerate(zip(names, ("HR", *SHORT), strict=True)):
        top, bottom = axes[:, col]
        top.set_title(title, fontsize=9)
        top.imshow(10 * np.log10(np.maximum(powers[key], 1e-12)), origin="lower",
                   extent=limits, vmin=lower, vmax=upper, cmap="magma")
        top.set_xticks([-0.5, 0, 0.5], labels=["−0.5", "0", "0.5"], fontsize=7)
        top.set_yticks([-0.5, 0, 0.5], labels=["−0.5", "0", "0.5"], fontsize=7)
        if col:
            plot = bottom.imshow(10 * np.log10(np.maximum(powers[f"error_{key}"], 1e-12)),
                                 origin="lower", extent=limits, vmin=lower, vmax=upper, cmap="magma")
            top.tick_params(labelleft=False)
            bottom.set_xticks([-0.5, 0, 0.5], labels=["−0.5", "0", "0.5"], fontsize=7)
            bottom.set_yticks([-0.5, 0, 0.5], labels=["−0.5", "0", "0.5"], fontsize=7)
            if col > 1:
                bottom.tick_params(labelleft=False)
        else:
            bottom.set_axis_off()
            top.set_ylabel("Signal power")
    axes[1, 1].set_ylabel("Error power")
    fig.suptitle(f"{degrade.capitalize()} LR · {name} · minimum mix gain", fontsize=11, y=0.955)
    fig.supxlabel("Frequency (cycles / HR pixel)", fontsize=9, x=0.48, y=0.025)
    cax = fig.add_axes([0.915, 0.21, 0.014, 0.56])
    fig.colorbar(plot, cax=cax, label="Power (dB)")
    save_figure(fig, outdir / f"spectrum_{degrade}")


def radial_plot(outdir, curves):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True, sharey="row", layout="constrained")
    for column, degrade in enumerate(DEGRADES):
        top, bottom = axes[:, column]
        top.set_title(degrade.capitalize() + " LR")
        for panel in (top, bottom):
            panel.axvline(0.125, ls="--", lw=0.8, color="0.5",
                          label="LR Nyquist (0.125)" if column == 0 and panel is top else None)
            panel.grid(alpha=0.22)
        radius = curves[degrade, "HR"][0]
        visible = (radius > 0) & (radius <= 0.5)
        top.plot(radius[visible], 10 * np.log10(np.maximum(curves[degrade, "HR"][1][visible], 1e-14)),
                 label="HR", color="black", lw=1.2)
        for method, label in zip(METHODS, SHORT, strict=True):
            for panel, key in ((top, method), (bottom, f"error_{method}")):
                power = curves[degrade, key][1]
                panel.plot(radius[visible], 10 * np.log10(np.maximum(power[visible], 1e-14)),
                           lw=1.1, label=label)
        bottom.set_xlabel("Radial frequency (cycles / HR pixel)")
    axes[0, 0].set_ylabel("Signal power (dB)")
    axes[1, 0].set_ylabel("Error power (dB)")
    axes[0, 0].legend(fontsize=7)
    save_figure(fig, outdir / "radial_spectra")


@torch.inference_mode()
def natural_analysis(exp, outdir, test, dev, nets):
    rows, radial_rows, curves, example_rows = [], [], {}, []
    window, freq, radius_bins, counts, outside = frequency_grid()
    radius = (np.arange(counts.size) + 0.5) / freq.size
    shave = slice(SCALE, -SCALE)
    for degrade in DEGRADES:
        selected = gain_rank_cases(exp, degrade)
        wanted = {name for _, name in selected.values()}
        worst = selected["minimum"][1]
        all_powers = {}
        hr_views, lr_views, sr_views = {}, {}, {}
        for names, rgb in image_batches(test, CROP, SCALE):
            hr = rgb.to(device=dev, dtype=torch.float32).div_(255)
            lr, outputs = reconstruct(hr, degrade, nets, SCALE)
            y = {name: S.rgb_to_y(tensor)[..., shave, shave].cpu().numpy()
                 for name, tensor in {"HR": hr, **outputs}.items()}
            for i, path in enumerate(names):
                yh = y["HR"][i, 0].astype(np.float64)
                hr_power = power_spectrum(yh, window)
                hr_std = float(yh.std())
                powers = {"HR": hr_power}
                for method in METHODS:
                    ys = y[method][i, 0].astype(np.float64)
                    error = ys - yh
                    sr_power = power_spectrum(ys, window)
                    error_power = power_spectrum(error, window)
                    powers.update({method: sr_power, f"error_{method}": error_power})
                    rows.append(dict(degrade=degrade, image=path.name, method=method,
                                     mean_y_error=float(error.mean()), y_std_gt=hr_std,
                                     y_std_output=float(ys.std()),
                                     y_std_ratio=float(ys.std()) / hr_std if hr_std > 1e-12 else "",
                                     highband_gt_power=float(hr_power[outside].sum() / yh.size),
                                     highband_sr_power=float(sr_power[outside].sum() / yh.size),
                                     highband_error_power=float(error_power[outside].sum() / yh.size)))
                for key, power in powers.items():
                    summed = np.bincount(radius_bins.ravel(), weights=power.ravel())
                    if key not in all_powers:
                        all_powers[key] = summed
                    else:
                        all_powers[key] += summed
                if path.name == worst:
                    spectral_strip(powers, freq, degrade, worst, outdir)
                if path.name in wanted:
                    hr_views[path.name] = hr[i].permute(1, 2, 0).cpu().numpy()
                    lr_views[path.name] = lr[i].permute(1, 2, 0).cpu().numpy()
                    sr_views[path.name] = {key: value[i].permute(1, 2, 0).cpu().numpy()
                                           for key, value in outputs.items()}
        for key, power in all_powers.items():
            average = power / (counts * len(test))
            curves[degrade, key] = radius, average
            radial_rows.extend(dict(degrade=degrade, signal=key,
                                    cycles_per_hr_pixel=float(f), mean_power=float(p))
                               for f, p in zip(radius, average, strict=True))
        image_strip(hr_views, lr_views, sr_views, selected, degrade, outdir)
        example_rows.extend(dict(degrade=degrade, rank=rank, image=name, mix_gain_psnr=gain)
                            for rank, (gain, name) in selected.items())
        print(f"SPECTRA {degrade}: {len(test)} images", flush=True)
    write_csv(outdir / "natural_image_statistics.csv", rows)
    write_csv(outdir / "radial_spectra.csv", radial_rows)
    write_csv(outdir / "examples.csv", example_rows)
    radial_plot(outdir, curves)
    return rows


def matrix_outputs(outdir, scores):
    rows = []
    fig, panels = plt.subplots(1, 2, figsize=(10.6, 3.3), layout="constrained")
    fig.get_layout_engine().set(w_pad=6 / 72, wspace=0.10)
    for panel, metric, decimals in zip(panels, ("psnr", "ssim"), (3, 4), strict=True):
        matrix = np.array([[scores[d, m][metric] for d in DEGRADES] for m in METHODS])
        heatmap = panel.imshow(matrix, cmap="YlGnBu", aspect="auto")
        panel.set_xticks(range(3), labels=DEGRADES)
        panel.set_yticks(range(4), labels=SHORT)
        panel.set_title("PSNR (dB)" if metric == "psnr" else "SSIM")
        low, high = matrix.min(), matrix.max()
        for i in range(4):
            for j in range(3):
                color = "white" if matrix[i, j] > low + 0.67 * (high - low) else "black"
                panel.text(j, i, f"{matrix[i, j]:.{decimals}f}", ha="center", va="center",
                           color=color, fontsize=9)
        fig.colorbar(heatmap, ax=panel, shrink=0.82)
    save_figure(fig, outdir / "cross_degradation_matrix")
    for method in METHODS:
        for degrade in DEGRADES:
            score = scores[degrade, method]
            baseline = scores[degrade, METHODS[0]]
            rows.append(dict(method=method, test_degrade=degrade, test_images=200, **score,
                             gain_psnr=score["psnr"] - baseline["psnr"],
                             gain_ssim=score["ssim"] - baseline["ssim"]))
    write_csv(outdir / "cross_degradation_matrix.csv", rows)
    return rows


def statistical_summary(outdir, scores, matrix, statistics, alias):
    def score(degrade, method, metric="psnr"):
        return scores[degrade, method][metric]

    lines = [
        "# 采样混叠与图像超分辨率实验结果", "",
        "BSDS500 的同一批 200 张测试图以中心 256×256 裁剪评测。PSNR 和 SSIM 在 Y 通道"
        "裁去 4 像素边缘后逐图计算并等权平均。", "",
        "| 方法 | Bicubic LR | Kaiser LR | Gauss LR |", "|---|---:|---:|---:|",
    ]
    for name, label in zip(METHODS, LABELS, strict=True):
        cells = [f"{score(d, name):.3f} / {score(d, name, 'ssim'):.4f}" for d in DEGRADES]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", "## 只改变降质与训练失配", ""]
    baseline = [score(d, "bicubic_up") for d in DEGRADES]
    best_base, worst_base = np.argmax(baseline), np.argmin(baseline)
    lines.append(f"保持 bicubic 上采样器不变，最高与最低 PSNR 相差 "
                 f"{baseline[best_base] - baseline[worst_base]:.3f} dB"
                 f"（{DEGRADES[best_base]} 与 {DEGRADES[worst_base]}）。")
    for method in METHODS[1:]:
        result = [(r["test_degrade"], r["gain_psnr"], r["gain_ssim"])
                  for r in matrix if r["method"] == method]
        delta = "、".join(f"{d} {p:+.3f} dB / {s:+.4f}" for d, p, s in result)
        lines.append(f"- {method} 相对本列基线的 PSNR / SSIM 增益为 {delta}。")
    b_to_k = score("kaiser", "sr_bicubic") - score("kaiser", "sr_kaiser")
    k_to_b = score("bicubic", "sr_kaiser") - score("bicubic", "sr_bicubic")
    lines += ["", f"固定测试列，以同列匹配模型为对照，bicubic→kaiser 的失配差值为 {b_to_k:+.3f} dB，"
               f"kaiser→bicubic 为 {k_to_b:+.3f} dB。两种方向相差 {abs(b_to_k - k_to_b):.3f} dB。"
               f"固定模型直接换测试降质时，SR Bicubic 从其匹配列到 kaiser 列变化 "
               f"{score('kaiser', 'sr_bicubic') - score('bicubic', 'sr_bicubic'):+.3f} dB，"
               f"SR Kaiser 从其匹配列到 bicubic 列变化 "
               f"{score('bicubic', 'sr_kaiser') - score('kaiser', 'sr_kaiser'):+.3f} dB；"
               "这种跨列变化也受 LR 本身难度影响。", "",
               "## 混叠和重建机制", ""]
    for name in DEGRADES:
        v = alias["response"][name]
        lines.append(f"- {name} 在 HR 频率高于 0.125 周期/像素时的 RMS 响应为 "
                     f"{v['horizontal']['rms_gain_above_nyquist']:.6f}（水平）和 "
                     f"{v['vertical']['rms_gain_above_nyquist']:.6f}（垂直）。")
    lines += ["", "上述单频实验中，0.1875 周期/HR 像素输入在 LR 中的折叠峰位于 0.25 周期/LR 像素。"
              "超出 LR 奈奎斯特频率的成分仍有响应时，抽取会使其落入 LR 可见频带。前置低通可以"
              "减弱这类折叠，同时也可能削弱靠近通带边缘的真实细节。", ""]
    weakest = min((r for r in matrix if r["method"] != "bicubic_up"), key=lambda r: r["gain_psnr"])
    d, m = weakest["test_degrade"], weakest["method"]
    picked = [r for r in statistics if r["degrade"] == d and r["method"] == m]
    reference = [r for r in statistics if r["degrade"] == d and r["method"] == "bicubic_up"]
    contrast = np.mean([r["y_std_ratio"] for r in picked if r["y_std_ratio"] != ""])
    ref_contrast = np.mean([r["y_std_ratio"] for r in reference if r["y_std_ratio"] != ""])
    higherror = np.mean([r["highband_error_power"] for r in picked])
    ref_higherror = np.mean([r["highband_error_power"] for r in reference])
    bias = np.mean([abs(r["mean_y_error"]) for r in picked])
    contrast_reading = ("低于真值，提示整体对比度变弱" if contrast < 0.98 else
                        "高于真值，提示整体对比度被放大" if contrast > 1.02 else
                        "接近真值，整体对比度变化较小")
    band_reading = "更高" if higherror > ref_higherror else "更低" if higherror < ref_higherror else "相同"
    lines.append(f"网络收益最低的组合为 {m} / {d} LR（{weakest['gain_psnr']:+.3f} dB）。"
                 f"亮度标准差比为 {contrast:.3f}（基线 {ref_contrast:.3f}），{contrast_reading}。"
                 f"平均绝对亮度均值偏差为 {bias:.5f}。LR 方形奈奎斯特区域以外的误差功率为 "
                 f"{higherror:.3e}（基线 {ref_higherror:.3e}），相比基线{band_reading}。"
                 f"可结合 [该测试条件的局部图](examples_{d}.png)、"
                 f"[二维频谱](spectrum_{d}.png)和[全测试集频谱](radial_spectra.png)比较模糊与伪纹理。"
                 "频谱差异提供重建误差的位置证据，受控正弦扫描提供输入折叠机制的证据。")

    lines += ["", "## mix 的收益、代价和选权重规则", "",
              "| 模型 | 平均 PSNR | 最低 PSNR | 平均增益 | 最低增益 |",
              "|---|---:|---:|---:|---:|"]
    robustness = {}
    for method in METHODS[1:]:
        psnrs = [score(d, method) for d in DEGRADES]
        gains = [score(d, method) - score(d, "bicubic_up") for d in DEGRADES]
        vals = [np.mean(psnrs), min(psnrs), np.mean(gains), min(gains)]
        robustness[method] = vals
        lines.append(f"| {method} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
    compare = ", ".join(f"{d} {score(d, 'sr_mix') - score(d, 'sr_' + d):+.3f} dB"
                        for d in ("bicubic", "kaiser"))
    strongest = max(("sr_bicubic", "sr_kaiser"), key=lambda method: robustness[method][3])
    worst_gain_change = robustness["sr_mix"][3] - robustness[strongest][3]
    average_change = robustness["sr_mix"][2] - max(robustness[m][2] for m in ("sr_bicubic", "sr_kaiser"))
    lines += ["", f"相对最低增益更高的单降质模型 {strongest}，mix 的最差条件增益变化 "
              f"{worst_gain_change:+.3f} dB。相对平均增益最高的单降质模型，mix 的平均增益变化 "
              f"{average_change:+.3f} dB。在匹配条件下，mix 相对各专用模型的变化为 {compare}。",
              "", "mix 以 bicubic 验证 PSNR 选权重，可以固定验证条件并遵循课程协议。"
              "由于选取分数没有包含 kaiser 或 gauss，最佳轮次可能更有利于 bicubic，"
              "不能把它视为三种降质平均或最差性能的最优权重。"
              "三组结果均来自一个训练种子，绝对差距小于 0.1 dB 时只作为描述性差异。",
              "", "自然图频谱均来自浮点 Y 通道，在裁边后去均值、乘二维 Hann 窗并按窗口能量归一化。"
              "局部图展示中心 128×128 区域，按照 mix 相对 bicubic 上采样的逐图 PSNR 增益排序，"
              "选最小、上中位和最大案例，同分按文件名排序。", ""]
    (outdir / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp-root", type=Path, default=Path("exp"))
    parser.add_argument("--test-dir", type=Path, default=Path("data/BSDS500_test"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--alias-only", action="store_true", help="Run Fourier probe only, on CPU")
    a = parser.parse_args()
    outdir = a.exp_root / "analysis"
    outdir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    alias_files = ("alias_summary.json", "alias_response.csv", "alias_response.png", "alias_response.pdf")
    if a.alias_only or not all((outdir / name).is_file() for name in alias_files):
        alias = alias_outputs(outdir, torch.device("cpu"))
    else:
        alias = json.loads((outdir / "alias_summary.json").read_text(encoding="utf-8"))
    if a.alias_only:
        return
    test = list_images(a.test_dir)
    hashes = {tag: hashlib.sha256((a.exp_root / tag / "best.pt").read_bytes()).hexdigest()
              for tag in TAGS}
    scores = read_evaluations(a.exp_root, test, hashes)
    dev = configure_cuda(a.gpu)
    nets = {tag: load_net(tag, dev, SCALE, a.exp_root)[0] for tag in TAGS}
    matrix = matrix_outputs(outdir, scores)
    stats = natural_analysis(a.exp_root, outdir, test, dev, nets)
    statistical_summary(outdir, scores, matrix, stats, alias)
    links = ("cross_degradation_matrix.csv", "alias_response.csv", "natural_image_statistics.csv",
             "radial_spectra.csv", "examples.csv", "RESULTS.md")
    manifest = {name: hashlib.sha256((outdir / name).read_bytes()).hexdigest() for name in links}
    (outdir / "sha256.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"VERIFIED {len(matrix)} evaluation cells and {len(stats)} natural-image comparisons", flush=True)


if __name__ == "__main__":
    main()
