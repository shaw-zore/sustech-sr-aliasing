# 采样混叠与图像超分辨率（×4）

现代信号处理课程期末项目 · 主题二

[课程报告（PDF）](report/report.pdf) · [课堂汇报（PPTX）](presentation/slides.pptx) · [逐页讲稿](presentation/notes.md) · [完整实验分析](exp/analysis/RESULTS.md) · [结果数据（CSV）](exp/analysis/cross_degradation_matrix.csv)

低分辨率图像的生成方式改变后，超分辨率模型还能恢复多少细节？我们固定 SRResNet 网络结构和训练预算，用 DIV2K 分别训练 Bicubic、Kaiser 和 Mix 三组模型，再用同一批 200 张 BSDS500 测试图做交叉评测。

## 主要结果

每格为平均 PSNR（dB）和 SSIM。沿同一列比较时，各方法接收完全相同的输入。两项指标均越高越好。

| 重建方法 | Bicubic 输入 | Kaiser 输入 | Gauss 输入 |
| --- | ---: | ---: | ---: |
| 双三次插值基线 | 22.498 / 0.6575 | 23.868 / 0.6523 | 23.874 / 0.6751 |
| SR Bicubic | **23.492 / 0.6913** | 23.909 / 0.6522 | 24.153 / 0.6833 |
| SR Kaiser | 10.276 / 0.1405 | **25.037 / 0.7124** | 12.544 / 0.2172 |
| SR Mix | 23.212 / 0.6822 | 24.566 / 0.6890 | **24.291 / 0.6900** |

在 Bicubic 输入上，使用 Kaiser 模型比使用匹配模型低 **13.216 dB**。反向失配时只低 **1.128 dB**。下图对比同一局部区域的重建效果，第五列可见规则的伪纹理。

![Bicubic 输入下的局部重建对比](exp/analysis/examples_bicubic.png)

混合训练在三种输入上分别比插值基线提高 0.714、0.698 和 0.418 dB。在 Bicubic 和 Kaiser 输入上，它分别落后匹配的专用模型 0.279 和 0.471 dB。结论限于本次三种合成降质和单个训练种子。

## 快速核对

在仓库根目录执行下面的命令。脚本仅使用 Python 标准库，核对三组模型的 SHA-256，并从逐图记录重算上表的 12 组结果。此步骤无需 GPU 或原始数据集。

```bash
python check_results.py
```

如需用权重重新推理，请按下文准备验证集和测试集。模型保存在 [Bicubic](exp/bicubic)、[Kaiser](exp/kaiser) 和 [Mix](exp/mix) 目录中。报告源码及编译方法见 [report](report/)。

## 环境配置

在包含 `requirements.txt` 的目录下运行这些命令。已有 `sr_lr` 环境时可直接激活。

```powershell
conda create -n sr_lr python=3.14.7 pip -y
conda activate sr_lr
python -m pip install "torch==2.15.0+cu132" --index-url https://download.pytorch.org/whl/cu132
python -m pip install -r requirements.txt
python -c "import torch,sys; print(sys.version.split()[0], torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
```

`sr_lr` 环境实测输出（Python、PyTorch、CUDA、GPU）

```text
3.14.7 2.15.0+cu132 13.2 NVIDIA GeForce RTX 4060
```

若使用其他 CUDA 版本或 Python 环境，请先参考 PyTorch 官网安装对应构建的 `torch`，再执行 `python -m pip install -r requirements.txt`。

## 数据获取

在 `requirements.txt` 同级新建 `data/`。从 GitHub 克隆后对应仓库根目录下的 `data/`。

```text
data/
├── DIV2K_train_HR/   （如 0001.png）
├── DIV2K_valid_HR/   （如 0801.png）
└── BSDS500_test/     （如 100007.jpg）
```

| 用途 | 下载 | 压缩包大小 | 解压后放置位置 |
| --- | --- | ---: | --- |
| 训练 | [DIV2K train HR](https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip) | 约 3.5 GB | `data/DIV2K_train_HR/`，800 张 PNG |
| 验证 | [DIV2K valid HR](https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip) | 约 0.4 GB | `data/DIV2K_valid_HR/`，100 张 PNG |
| 测试 | [BSDS500](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz) | 约 70 MB | `data/BSDS500_test/`，200 张 JPG |

- **DIV2K**：将解压得到的 `DIV2K_train_HR/` 和 `DIV2K_valid_HR/` 移到 `data/`，图片直接位于各目录下。
- **BSDS500**：将 `BSR/BSDS500/data/images/test/` 下的 200 张 JPG 直接复制到 `data/BSDS500_test/`。压缩包中的 `train/` 和 `val/` 无需复制。

从头复现建议预留 15 GB 以上磁盘空间。

## 运行与复现

**用现有权重复现**。准备验证集和测试集，并确认 `exp/bicubic/`、`exp/kaiser/` 和 `exp/mix/` 各有一份 `best.pt`。

```powershell
python eval_sr.py --degrade bicubic --tags bicubic,kaiser,mix --formal
python eval_sr.py --degrade kaiser --tags bicubic,kaiser,mix --formal
python eval_sr.py --degrade gauss --tags bicubic,kaiser,mix --formal
python analyze_sr.py --alias-only
python analyze_sr.py
```

前三条命令生成 `exp/eval_*_x4.json`。图表输出到 `exp/analysis/`。

| 报告图表 | 复现命令 | 输出文件名 |
| --- | --- | --- |
| 图 1 · 单频混叠响应 | `python analyze_sr.py --alias-only` | `alias_response.pdf` |
| 图 2 · 局部重建对照 | 三次正式评测后执行 `python analyze_sr.py` | `examples_bicubic.pdf` |
| 图 3 · 重建及误差频谱 | 三次正式评测后执行 `python analyze_sr.py` | `spectrum_bicubic.pdf` |
| 表 I · PSNR／SSIM 交叉评测矩阵 | 三次正式评测后执行 `python analyze_sr.py` | `cross_degradation_matrix.csv` |
| 表 II · SR-Kaiser 对比度与带外误差 | 三次正式评测后执行 `python analyze_sr.py`，再运行下方命令 | `natural_image_statistics.csv` 提供逐图数据 |

**生成表 II 的汇总值**。每种测试降质按 200 张图等权平均（Windows / Linux / macOS 通用）：

```bash
python -c "import csv, statistics as st; rows = list(csv.DictReader(open('exp/analysis/natural_image_statistics.csv', encoding='utf-8'))); avg = lambda d, m, k: st.mean(float(r[k]) for r in rows if r['degrade'] == d and r['method'] == m); [print('%s: %.3f / %.3e / %.3e' % (d, avg(d, 'sr_kaiser', 'y_std_ratio'), avg(d, 'sr_kaiser', 'highband_error_power'), avg(d, 'bicubic_up', 'highband_error_power'))) for d in ('bicubic', 'kaiser', 'gauss')]"
```

**从头复现**。将代码和 `requirements.txt` 复制到独立目录，准备三套数据，从空的 `exp/` 开始。脚本会依次生成 patch、训练三组模型、评测并生成图表。

```powershell
python -u run_experiment.py
```

仓库提交保留各模型的 `best.pt`、`log.jsonl`、`args.json` 及评测 JSON。数据集、`patches_192.npy` 和 `last.pt` 留在本地。
