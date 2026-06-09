import torch
import torch.nn as nn
from .stage import Wavelet_Decoder_Block, Wavelet_Encoder_Block
from .block import ResBlock, GlobalColorBasisExtractor, DynamicColorProjection
from .wavelet import AdaptiveLiftingWavelet


class FDE_Net(nn.Module):
    """
    频域解耦增强网络 v3 (Frequency-Decoupled Enhancement Network)
    架构: Stem + 基于自适应提升小波的 3 级 U-Net + 加法残差

    v3 改进:
      - Stem Conv (3→stem_ch) 解决 dec1 仅 3 通道的严重容量瓶颈
      - IPANorm: 保均值自适应归一化，保护光照 DC 分量 + 色彩平衡
      - FDRM HF 分支增加 ResBlock，提升边缘/细节重建能力
      - 加法全局残差 (x + R)，保证暗区梯度充沛
    """
    def __init__(self, in_channels=3, base_channels=48, stem_channels=16, color_latent_dim=64, num_color_bases=3):
        super().__init__()

        # --- Stem: 轻量级特征展开 ---
        # 3→16 通道，让第一级小波和最后一级解码器在 16 通道空间工作
        # 解决原设计中 dec1 仅有 3 通道的严重容量瓶颈
        self.stem = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_channels, stem_channels, kernel_size=3, bias=True),
            nn.PReLU(),
        )

        # 3 级可学习提升小波（编码器/解码器共享同一小波实例，保证严格可逆）
        self.wavelet1 = AdaptiveLiftingWavelet(stem_channels)     # 16 → 64
        self.wavelet2 = AdaptiveLiftingWavelet(base_channels)     # 48 → 192
        self.wavelet3 = AdaptiveLiftingWavelet(base_channels * 2) # 96 → 384

        # --- Encoder ---
        # L1: (B, 16, H, W) → DWT → proj(64→48) → (B, 48, H/2, W/2)
        self.enc1 = Wavelet_Encoder_Block(stem_channels, base_channels, wavelet=self.wavelet1)
        # L2: (B, 48, H/2, W/2) → DWT → proj(192→96) → (B, 96, H/4, W/4)
        self.enc2 = Wavelet_Encoder_Block(base_channels, base_channels * 2, wavelet=self.wavelet2)
        # L3: (B, 96, H/4, W/4) → DWT → proj(384→192) → (B, 192, H/8, W/8)
        self.enc3 = Wavelet_Encoder_Block(base_channels * 2, base_channels * 4, wavelet=self.wavelet3)

        # --- Bridge ---
        self.bridge = nn.Sequential(
            ResBlock(base_channels * 4),
            ResBlock(base_channels * 4),
        )

        # =====================================================================
        # [新增 MS-DCBP] 色彩校正组件初始化
        # =====================================================================
        # 1. 全局色彩潜变量提取器 (位于 Bridge 层，特征通道数为 base_channels * 4)
        self.color_extractor = GlobalColorBasisExtractor(
            in_channels=base_channels * 4, 
            latent_dim=color_latent_dim
        )
        
        # 2. 动态色彩投影模块 (分别插入到 3 个 Decoder 级的前端)
        self.color_proj3 = DynamicColorProjection(base_channels * 4, color_latent_dim, num_color_bases) # L3 (192ch)
        self.color_proj2 = DynamicColorProjection(base_channels * 2, color_latent_dim, num_color_bases) # L2 (96ch)
        self.color_proj1 = DynamicColorProjection(base_channels, color_latent_dim, num_color_bases)     # L1 (48ch)
        # =====================================================================

        # --- Decoder ---
        # L3: (B, 192) + skip(192) → FDRM+IDWT → (B, 96, H/4)
        self.dec3 = Wavelet_Decoder_Block(
            bottom_channels=base_channels * 4, skip_channels=base_channels * 4,
            out_channels=base_channels * 2, wavelet=self.wavelet3
        )
        # L2: (B, 96) + skip(96) → FDRM+IDWT → (B, 48, H/2)
        self.dec2 = Wavelet_Decoder_Block(
            bottom_channels=base_channels * 2, skip_channels=base_channels * 2,
            out_channels=base_channels, wavelet=self.wavelet2
        )
        # L1: (B, 48) + skip(48) → FDRM+IDWT → (B, 16, H)  ← 不再是 3 通道！
        self.dec1 = Wavelet_Decoder_Block(
            bottom_channels=base_channels, skip_channels=base_channels,
            out_channels=stem_channels, wavelet=self.wavelet1
        )

        # --- Output Head: stem_ch → 3, 加法残差, 零初始化 ---
        self.final_conv = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(stem_channels, in_channels, kernel_size=3, bias=True),
        )
        self._init_final_layer()

    def _init_final_layer(self):
        """零初始化: 初始状态 Output = Input + 0"""
        last_conv = self.final_conv[1]
        with torch.no_grad():
            nn.init.zeros_(last_conv.weight)
            if last_conv.bias is not None:
                nn.init.zeros_(last_conv.bias)

    def forward(self, x):
        # x: (B, 3, H, W) 范围 [0, 1]
        # x = torch.log1p(x)

        # --- Stem ---
        feat = self.stem(x)                   # (B, 16, H, W)

        # --- Encoder ---
        e1_feat, skip1 = self.enc1(feat)      # (B, 48, H/2, W/2)
        e2_feat, skip2 = self.enc2(e1_feat)   # (B, 96, H/4, W/4)
        e3_feat, skip3 = self.enc3(e2_feat)   # (B, 192, H/8, W/8)

        # --- Bridge ---
        bridge_out = self.bridge(e3_feat)     # (B, 192, H/8, W/8)

        # =====================================================================
        # [新增 MS-DCBP] 提取全局色彩 Latent
        # =====================================================================
        color_latent = self.color_extractor(bridge_out) # (B, latent_dim)

        # --- Decoder ---
        # L3 层色彩校正与解码
        bridge_calibrated = self.color_proj3(bridge_out, color_latent)
        d3_out = self.dec3(bridge_calibrated, skip3) # (B, 96, H/4, W/4)
        # L2 层色彩校正与解码
        d3_calibrated = self.color_proj2(d3_out, color_latent)
        d2_out = self.dec2(d3_calibrated, skip2)     # (B, 48, H/2, W/2)
        # L1 层色彩校正与解码
        d2_calibrated = self.color_proj1(d2_out, color_latent)
        d1_out = self.dec1(d2_calibrated, skip1)     # (B, 16, H, W)

        # --- 加法全局残差 ---
        residual = self.final_conv(d1_out)    # (B, 3, H, W)
        out = torch.clamp(x + residual, 0.0, 1.0)

        return out
