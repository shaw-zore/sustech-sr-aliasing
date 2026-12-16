"""用真实降质算子测量单频响应及折叠分量。"""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

import srlib as S

SIZE = 512
SCALE = 4
LR_BORDER = 24
BACKGROUND = 0.5
AMPLITUDE = 0.25
AXES = ("horizontal", "vertical")


def write_csv(path: Path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig, stem):
    for suffix, options in ((".png", {"dpi": 200}), (".pdf", {})):
        fig.savefig(stem.with_suffix(suffix), bbox_inches="tight", **options)
    plt.close(fig)


def folded_frequency(frequency):
    """将 HR 频率映射至非负的 LR 频率，单位为周期/LR 像素。"""
    return np.abs((SCALE * np.asarray(frequency) + 0.5) % 1.0 - 0.5)


def make_waves(bins, axis, dev):
    phase = 0.5 * np.pi * np.arange(4)[None, :, None]
    position = np.arange(SIZE)[None, None, :]
    angle = 2 * np.pi * np.asarray(bins)[:, None, None] * position / SIZE + phase
    waves = torch.from_numpy((BACKGROUND + AMPLITUDE * np.cos(angle)).astype(np.float32))
    waves = waves.reshape(-1, 1, 1, SIZE)
    if axis == "vertical":
        waves = waves.transpose(2, 3)
    return waves.expand(-1, 1, SIZE, SIZE).contiguous().to(dev)


def interior(lr):
    return lr[..., LR_BORDER:-LR_BORDER, LR_BORDER:-LR_BORDER]


@torch.inference_mode()
def measure_aliasing(dev):
    checks = {}
    probe_bin = 96  # 0.1875 cycles/HR pixel folds to 0.25 cycles/LR pixel.
    for name in S.FIXED_DEGRADATIONS:
        constant = torch.full((1, 1, SIZE, SIZE), BACKGROUND, device=dev)
        error = (interior(S.degrade(name, constant, SCALE)) - BACKGROUND).abs().max().item()
        if error >= 2e-6:
            raise ValueError(f"{name}: central region does not preserve a constant: {error}")
        checks[name] = {"constant_max_error": error}
    rows = []
    for axis in AXES:
        for start in range(1, SIZE // 2, 4):
            bins = np.arange(start, min(start + 4, SIZE // 2))
            hr = make_waves(bins, axis, dev)
            reference = (hr - BACKGROUND).square().mean(dim=(1, 2, 3)).sqrt()
            for name in S.FIXED_DEGRADATIONS:
                output = interior(S.degrade(name, hr, SCALE)) - BACKGROUND
                gains = (output.square().mean(dim=(1, 2, 3)).sqrt() / reference)
                gains = gains.reshape(len(bins), 4).cpu().numpy()
                for k, phases in zip(bins, gains, strict=True):
                    f = k / SIZE
                    rows.append(dict(degrade=name, axis=axis, bin=int(k), cycles_per_hr_pixel=f,
                                     folded_cycles_per_lr_pixel=float(folded_frequency(f)),
                                     super_nyquist=f > 1 / (2 * SCALE),
                                     gain=float(phases.mean()),
                                     **{f"gain_phase_{i}": float(g) for i, g in enumerate(phases)}))
                if probe_bin in bins:
                    index = int(np.where(bins == probe_bin)[0][0]) * 4
                    plane = output[index, 0].cpu().numpy()
                    line = plane.mean(axis=0 if axis == "horizontal" else 1)
                    peak = np.argmax(np.abs(np.fft.rfft(line))[1:]) + 1
                    observed = peak / line.size
                    expected = float(folded_frequency(probe_bin / SIZE))
                    if abs(observed - expected) > 0.5 / line.size:
                        raise ValueError(f"{name}/{axis}: incorrect measured fold at {observed}")
                    checks[name][f"observed_fold_{axis}"] = observed
        print(f"ALIAS {axis}: {SIZE // 2 - 1} frequencies, four phases", flush=True)
    for name in S.FIXED_DEGRADATIONS:
        low = [r["gain"] for r in rows if r["degrade"] == name and r["bin"] == 4]
        if len(low) != 2 or not all(0.96 <= value <= 1.04 for value in low):
            raise ValueError(f"{name}: low-frequency gain does not approach unity: {low}")
        checks[name]["low_frequency_gain"] = low
    return rows, checks


def alias_outputs(outdir, dev):
    rows, checks = measure_aliasing(dev)
    write_csv(outdir / "alias_response.csv", rows)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True, layout="constrained")
    summary = {}
    for axis, panel in zip(AXES, axes, strict=True):
        panel.axvspan(0.125, 0.5, color="0.94", label="Above LR Nyquist")
        panel.axvline(0.125, color="0.35", lw=0.8, ls="--")
        panel.set(title=axis.capitalize(), xlabel="Input frequency (cycles / HR pixel)",
                  xlim=(0, 0.5), ylim=(-105, 4))
        panel.grid(alpha=0.25)
        for name in S.FIXED_DEGRADATIONS:
            subset = sorted((r for r in rows if r["axis"] == axis and r["degrade"] == name),
                            key=lambda r: r["bin"])
            f = np.array([r["cycles_per_hr_pixel"] for r in subset])
            gain = np.array([r["gain"] for r in subset])
            panel.plot(f, 20 * np.log10(np.maximum(gain, 1e-7)), lw=1.4, label=name)
            summary.setdefault(name, {})[axis] = {
                "rms_gain_above_nyquist": float(np.sqrt(np.mean(gain[f > 0.125] ** 2))),
                "gain_at_0_1875": float(gain[96 - 1]),
                "predicted_fold_cycles_per_lr_pixel": float(folded_frequency(0.1875)),
            }
    axes[0].set_ylabel("LR gain (dB)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[1:] + handles[:1], labels[1:] + labels[:1],
               loc="outside lower center", ncols=4, frameon=False, fontsize=8)
    save_figure(fig, outdir / "alias_response")
    result = {"background": BACKGROUND, "amplitude": AMPLITUDE, "hr_size": SIZE,
              "lr_border": LR_BORDER, "scan_device": str(dev), "checks": checks, "response": summary}
    (outdir / "alias_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
