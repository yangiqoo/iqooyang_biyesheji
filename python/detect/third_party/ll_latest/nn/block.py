import torch
from torch import nn
import torch.nn.functional as F
from .wavelet import AdaptiveLiftingWavelet
from .norm import IRNorm, IPANorm


class ResBlock(nn.Module):
    """
    极简残差块 + IPANorm
    仅在第一个卷积后加 IPANorm，保护光照 DC 分量的同时稳定训练
    Zero-Weight 初始化确保初始状态为恒等映射
    """
    def __init__(self, channels, drop_path=0.1):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, bias=True, padding=1),
            IRNorm(channels),
            nn.PReLU()
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, bias=True, padding=1),
            # TODO: IRNorm(channels),
        )
        self._init_weights()

    def _init_weights(self):
        last_conv = self.conv2[1]
        with torch.no_grad():
            nn.init.zeros_(last_conv.weight)
            if last_conv.bias is not None:
                nn.init.zeros_(last_conv.bias)

    def forward(self, x):
        return x + self.conv2(self.conv1(x))


class FDRM_Module(nn.Module):
    """
    频域解耦增强重建模块 (Frequency-Decoupled Enhancement Reconstruction Module)

    在小波域中实现类 ISP 增强管线:
      LL 路径: bottom_feat → 光照重建 → ATM (自适应色调映射, 类 Gamma 校正)
      HF 路径: skip_feat  → 细节重建 → IGCE (光照引导对比度增强, 类 CLAHE)

    ATM 物理含义:
      经典 gamma 校正 y=x^(1/γ) 在像素空间做全局非线性映射。
      ATM 将此推广到小波域: 从全局光照上下文预测逐通道的自适应"曝光补偿因子",
      在每个 U-Net 尺度的 LL 子带上做自适应色调映射 → 多尺度自适应 gamma。

    IGCE 物理含义:
      CLAHE 在暗区施加更强的对比度增强。
      IGCE 利用 LL 子带的空间光照分布生成增益图, 对 HF 系数做空间自适应调制:
      暗区(LL 值低) → 增益大(恢复被压制的细节), 亮区 → 增益小(保持不过增强)。
    """
    def __init__(self, bottom_channels, skip_channels, out_channels, wavelet):
        super().__init__()
        self.wavelet = wavelet
        atm_mid = max(4, out_channels // 4)

        # LL 路径: 深层语义 → 平滑光照 (2 个 ResBlock 提供足够感受野)
        self.ll_path = nn.Sequential(
            nn.Conv2d(bottom_channels, out_channels, kernel_size=1, bias=False),
            nn.PReLU(),
            ResBlock(out_channels),
            ResBlock(out_channels),
        )

        # HF 路径: 浅层纹理 → 锐利边缘与细节
        # 增加 ResBlock 提升高频预测能力，解决边缘模糊问题
        self.hf_path = nn.Sequential(
            nn.Conv2d(skip_channels, out_channels, kernel_size=1, bias=False),
            nn.PReLU(),
            ResBlock(out_channels),
            nn.ReflectionPad2d(1),
            nn.Conv2d(out_channels, out_channels * 3, kernel_size=3, bias=True),
        )

        self._init_weights()

    def _init_weights(self):
        # 高频分支末端零初始化: 初始 HF=0, IDWT 输出仅由 LL 决定 → 稳定起步
        hf_out_conv = self.hf_path[-1]
        with torch.no_grad():
            nn.init.zeros_(hf_out_conv.weight)
            if hf_out_conv.bias is not None:
                nn.init.zeros_(hf_out_conv.bias)

    def forward(self, bottom_feat, skip_feat):
        ll_pred = self.ll_path(bottom_feat)   # (B, out_ch, H, W)

        hf_pred = self.hf_path(skip_feat)     # (B, out_ch*3, H, W)

        coeffs = torch.cat([ll_pred, hf_pred], dim=1)  # (B, 4*out_ch, H, W)
        out = self.wavelet.forward_up(coeffs)           # (B, out_ch, 2H, 2W)
        return out

class GlobalColorBasisExtractor(nn.Module):
    """
    负责从 Bottleneck 提取全局色彩潜变量 (Latent Vector)
    """
    def __init__(self, in_channels, latent_dim=64):
        super().__init__()
        # 使用自适应池化提取纯粹的全局场景特征
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim)
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        z = self.pool(x).view(b, c)
        return self.mlp(z)  # (B, latent_dim)


class DynamicColorProjection(nn.Module):
    """
    多尺度动态色彩基底映射模块 (MS-DCBP)
    在指定的特征层上，应用空间自适应的色彩仿射变换
    """
    def __init__(self, channels, latent_dim=64, num_bases=3):
        super().__init__()
        self.M = num_bases
        self.C = channels

        # 从全局 latent 映射到当前层的 alpha (缩放) 和 beta (偏移) 基底
        self.basis_proj_alpha = nn.Linear(latent_dim, num_bases * channels)
        self.basis_proj_beta = nn.Linear(latent_dim, num_bases * channels)

        # 恒等初始化 (Identity Initialization)：防止训练初期色彩崩溃
        # 初始状态下，Alpha = 1, Beta = 0
        nn.init.constant_(self.basis_proj_alpha.weight, 0)
        nn.init.constant_(self.basis_proj_alpha.bias, 1.0)
        nn.init.constant_(self.basis_proj_beta.weight, 0)
        nn.init.constant_(self.basis_proj_beta.bias, 0.0)

        # 从局部特征预测空间权重图
        self.weight_predictor = nn.Sequential(
            nn.Conv2d(channels, channels // 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(channels // 2, num_bases, kernel_size=1)
        )

    def forward(self, x, global_latent):
        B, C, H, W = x.shape

        # 1. 生成全局基底 alpha, beta
        # shape: (B, M, C, 1, 1) 以便利用广播机制
        alpha = self.basis_proj_alpha(global_latent).view(B, self.M, self.C, 1, 1)
        beta = self.basis_proj_beta(global_latent).view(B, self.M, self.C, 1, 1)

        # 2. 生成局部空间权重图 (Spatial Weight Map)
        weights = self.weight_predictor(x)  # (B, M, H, W)
        weights = F.softmax(weights, dim=1) # 保证各基底权重之和为 1
        weights = weights.unsqueeze(2)      # (B, M, 1, H, W)

        # 3. 动态色彩映射
        # 扩展 x 的维度 -> (B, 1, C, H, W)，计算 M 种不同的色彩校正结果
        x_expanded = x.unsqueeze(1)
        x_calibrated = alpha * x_expanded + beta  # (B, M, C, H, W)

        # 4. 根据权重图对 M 种结果进行局部融合
        out = torch.sum(weights * x_calibrated, dim=1)  # (B, C, H, W)
        
        return out