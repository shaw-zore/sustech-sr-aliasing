"""Shared library for the SR aliasing study.
超分辨率混叠实验公共库。

三种降质算子 (degradation operators):
    bicubic : PyTorch 双三次降采样（antialias=False），不含抗混叠滤波，会产生频谱混叠 (aliasing)。
              这是 PyTorch / OpenCV 等常用库的默认缩小方式；MATLAB imresize 的 bicubic 默认带抗混叠，
              更接近下面的 kaiser。
    kaiser  : Kaiser 窗 FIR 低通抗混叠滤波 → 抽取 (decimate)。
              DSP 教科书做法：LR 只保留新奈奎斯特频率以下的能量。
    gauss   : 高斯模糊 → 双三次降采样。
              一种温和的退化，模拟真实场景中的模糊 + 降采样。

指标按 SR 文献惯例在 Y 通道上裁去边缘像素后计算 (PSNR / SSIM)。
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

# 默认超分倍率。模型的 PixelShuffle 要求 scale 是 2 的幂 (2, 4, 8, ...)
SCALE = 4


# ------------------------------------------------------------------ colour
def rgb_to_y(x):
    """RGB → Y (亮度)。BT.601 系数，与 MATLAB rgb2ycbcr 一致。
    x: (B,3,H,W) float [0,1] -> (B,1,H,W)"""
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    return 0.299 * r + 0.587 * g + 0.114 * b


def load_img(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def load_hr_crop(path, crop=256, scale=SCALE):
    image = load_img(path)
    h, w = image.shape[:2]
    size = min(crop, h, w) // scale * scale
    if size <= 2 * scale:
        raise ValueError(f"{path}: image is too small for x{scale} evaluation")
    y, x = (h - size) // 2, (w - size) // 2
    return torch.from_numpy(image[y:y + size, x:x + size].copy()).permute(2, 0, 1)


# ------------------------------------------------------------ degradation
def kaiser_fir(sr_in, sr_out, atten=90.0, tw=0.05):
    """设计 Kaiser 窗 sinc 低通滤波器，用于有理数倍率重采样。

    参数:
        sr_in, sr_out : 输入/输出采样率 (这里 sr_in=scale, sr_out=1 即 ×scale 抽取)
        atten : 阻带衰减 (dB)。60 dB 意味着混叠泄漏不超过 1/1000
        tw    : 过渡带相对宽度 (占奈奎斯特频率的比例)
    返回: (滤波器系数 h, 上采样因子 up, 下采样因子 down)

    核心公式:
        截止频率 fc = (1 - tw) × Nyquist
        滤波器阶数 n 由 Kaiser 经验公式决定：n ≈ (A - 8) / (2.285 × Δω)
        β = 0.1102 × (A - 8.7)
    """
    from scipy.signal import firwin  # 延迟导入：仅 kaiser 降质需要 scipy
    g = math.gcd(int(sr_in), int(sr_out))
    up, down = int(sr_out) // g, int(sr_in) // g
    fs_int = sr_in * up                       # 多相分解的等效采样率
    nyq = 0.5 * min(sr_in, sr_out)            # 较低的那个奈奎斯特频率
    fc = (1 - tw) * nyq                       # 通带截止频率（留出过渡带）
    df = tw * nyq                             # 过渡带宽度 (Hz)
    # Kaiser 窗阶数经验公式
    n = int(math.ceil((atten - 8.0) / (2.285 * 2 * math.pi * (2 * df / fs_int)))) | 1
    beta = 0.1102 * (atten - 8.7)             # Kaiser β 参数
    return firwin(n, 2 * fc / fs_int, window=("kaiser", beta)) * up, up, down


def down_kaiser(x, scale=SCALE):
    """带抗混叠的降采样，与 bicubic 的采样网格精确对齐。

    【关键：采样相位对齐问题】
    bicubic (align_corners=False) 的第 j 个 LR 像素对应 HR 坐标:
        j × scale + (scale-1) / 2
    而直接 "低通滤波 → 每 scale 个取一个" 落在 j × scale 上，
    两者偏了 (scale-1)/2 个像素（×4 时偏 1.5 像素）。

    修正方法: 滤波后用 Catmull-Rom 四点三次插值把采样网格移到正确位置。
    Catmull-Rom 在 1/2 相位处的权重是 (-1, 9, 9, -1) / 16。
    """
    h, _, _ = kaiser_fir(scale, 1, atten=60.0, tw=0.10)
    h = torch.tensor(h, dtype=x.dtype, device=x.device)
    B, C, H, W = x.shape
    k = h.numel(); d = (k - 1) // 2          # 滤波器半长，用于对称 padding
    # 构造 depthwise 卷积核（各通道独立滤波）
    kh = h.view(1, 1, 1, k).repeat(C, 1, 1, 1)  # 水平方向 1-D 核
    kv = h.view(1, 1, k, 1).repeat(C, 1, 1, 1)  # 垂直方向 1-D 核
    kk = (scale - 2) // 2  # Catmull-Rom 插值的起始相位索引

    def phase_align(u, axis):
        """Catmull-Rom 四点插值，将采样网格从 j*scale 移至 j*scale+(scale-1)/2。"""
        if axis == "y":
            up = F.pad(u, (0, 0, 1, 1), mode="replicate")
            sl = lambda s: up[..., s::scale, :]
            tgt = u.shape[-2] // scale
            cut = lambda t: t[..., :tgt, :]
        else:
            up = F.pad(u, (1, 1, 0, 0), mode="replicate")
            sl = lambda s: up[..., s::scale]
            tgt = u.shape[-1] // scale
            cut = lambda t: t[..., :tgt]
        p0, p1, p2, p3 = (cut(sl(kk + i)) for i in range(4))
        return (-p0 + 9 * p1 + 9 * p2 - p3) / 16

    # 可分离滤波：先水平低通 + 相位对齐，再垂直低通 + 相位对齐
    u = F.conv2d(F.pad(x, (d, d, 0, 0), mode="reflect"), kh, groups=C)
    y = phase_align(u, "x")
    u = F.conv2d(F.pad(y, (0, 0, d, d), mode="reflect"), kv, groups=C)
    return phase_align(u, "y")


def down_bicubic(x, scale=SCALE):
    """直接双三次降采样（antialias=False），不做抗混叠滤波。高频混叠会保留在 LR 中。"""
    return F.interpolate(x, scale_factor=1.0 / scale, mode="bicubic",
                         align_corners=False, antialias=False)


def down_gauss(x, scale=SCALE, sigma=1.0):
    """高斯模糊 + 双三次降采样。sigma 控制模糊强度。"""
    k = int(2 * round(3 * sigma) + 1)        # 核大小 = 6σ + 1
    c = torch.arange(k, device=x.device).float() - (k - 1) / 2
    g = torch.exp(-(c ** 2) / (2 * sigma ** 2)); g = g / g.sum()
    # 可分离高斯核 → 2D 核
    w = (g.view(-1, 1) @ g.view(1, -1)).view(1, 1, k, k).repeat(x.shape[1], 1, 1, 1)
    xb = F.conv2d(x, w, padding=k // 2, groups=x.shape[1])
    return F.interpolate(xb, scale_factor=1.0 / scale, mode="bicubic",
                         align_corners=False, antialias=False)


def down_mix(x, scale=SCALE):
    """降质增强 (degradation augmentation)：每次随机选一种降质方式。"""
    k = int(torch.randint(0, 3, (1,)).item())
    return (down_bicubic, down_kaiser, down_gauss)[k](x, scale)


DEGRADE = {"bicubic": down_bicubic, "kaiser": down_kaiser,
           "gauss": down_gauss, "mix": down_mix}
FIXED_DEGRADATIONS = ("bicubic", "kaiser", "gauss")


def degrade(name, x, scale=SCALE):
    return DEGRADE[name](x, scale)


# ---------------------------------------------------------------- upsampling
def up_bicubic(x, scale=SCALE):
    """双三次上采样 (baseline)。"""
    return F.interpolate(x, scale_factor=scale, mode="bicubic",
                         align_corners=False)


# ------------------------------------------------------------------ metrics
def psnr(a, b, shave=SCALE):
    """Peak Signal-to-Noise Ratio (dB)，在去掉边缘 shave 像素后计算。
    输入: (B,1,H,W) Y 通道，值域 [0,1]。"""
    return psnr_per_image(a, b, shave).mean().item()


def psnr_per_image(a, b, shave=SCALE):
    if shave:
        a = a[..., shave:-shave, shave:-shave]
        b = b[..., shave:-shave, shave:-shave]
    mse = ((a - b) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-10)
    return 10 * torch.log10(1.0 / mse)


def ssim(a, b, shave=SCALE, size=11, sigma=1.5):
    """Structural Similarity Index，使用 11×11 高斯窗，在 Y 通道上计算。
    实现遵循 Wang et al. 2004 的定义。"""
    return ssim_per_image(a, b, shave, size, sigma).mean().item()


def ssim_per_image(a, b, shave=SCALE, size=11, sigma=1.5):
    if shave:
        a = a[..., shave:-shave, shave:-shave]
        b = b[..., shave:-shave, shave:-shave]
    # 构造高斯加权窗
    c = torch.arange(size, device=a.device).float() - (size - 1) / 2
    g = torch.exp(-(c ** 2) / (2 * sigma ** 2)); g = g / g.sum()
    w = (g.view(-1, 1) @ g.view(1, -1)).view(1, 1, size, size)
    # SSIM 稳定常数
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    # 局部均值
    ma = F.conv2d(a, w, padding=size // 2); mb = F.conv2d(b, w, padding=size // 2)
    # 局部方差和协方差
    saa = F.conv2d(a * a, w, padding=size // 2) - ma ** 2
    sbb = F.conv2d(b * b, w, padding=size // 2) - mb ** 2
    sab = F.conv2d(a * b, w, padding=size // 2) - ma * mb
    s = ((2 * ma * mb + C1) * (2 * sab + C2)) / ((ma ** 2 + mb ** 2 + C1) *
                                                 (saa + sbb + C2))
    return s.flatten(1).mean(1)


# ------------------------------------------------------------------- model
class ResBlock(nn.Module):
    """残差块：两层 3×3 卷积 + PReLU + 跳跃连接。"""
    def __init__(self, c=64):
        super().__init__()
        self.b = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.PReLU(),
                               nn.Conv2d(c, c, 3, padding=1))

    def forward(self, x):
        return x + self.b(x)  # 残差学习: 网络只需学习 residual


class SRResNet(nn.Module):
    """SRResNet (Ledig et al., CVPR 2017)。
    结构: 9×9 head → 16 个残差块 → 3×3 body_tail → PixelShuffle 上采样 → 9×9 tail。
    参数量约 1.5M (×4 倍率时)。

    注意: scale 必须是 2 的幂，因为上采样通过级联 PixelShuffle(2) 实现。
    """
    def __init__(self, n_blocks=16, c=64, scale=SCALE):
        super().__init__()
        self.head = nn.Conv2d(3, c, 9, padding=4)
        self.body = nn.Sequential(*[ResBlock(c) for _ in range(n_blocks)])
        self.body_tail = nn.Conv2d(c, c, 3, padding=1)
        # 上采样: 每个 PixelShuffle(2) 放大 2 倍，级联 log2(scale) 次
        self.up = nn.Sequential(*[nn.Sequential(
            nn.Conv2d(c, c * 4, 3, padding=1), nn.PixelShuffle(2), nn.PReLU())
            for _ in range(int(math.log2(scale)))])
        self.tail = nn.Conv2d(c, 3, 9, padding=4)

    def forward(self, x):
        h = self.head(x)
        h = h + self.body_tail(self.body(h))  # 全局残差连接
        return self.tail(self.up(h))


def count(m):
    """统计模型可训练参数数量。"""
    return sum(p.numel() for p in m.parameters())
