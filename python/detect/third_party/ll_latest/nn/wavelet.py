import torch
from torch import nn
import torch.nn.functional as F

class DWT_Downsample(nn.Module):
    """
    离散小波下采样 (Discrete Wavelet Transform Downsampling)
    使用 Haar 小波基。
    
    Input:  (B, C, H, W)
    Output: (B, 4*C, H/2, W/2)
    Channel Order: [LL, LH, HL, HH] stacked in channel dimension.
    """
    def __init__(self):
        super().__init__()
        # DWT 是固定数学公式，没有可学习参数

    def forward(self, x):
        # 1. 切片操作：提取 2x2 邻域内的四个像素值
        # x00: 左上, x01: 右上, x10: 左下, x11: 右下
        x00 = x[:, :, 0::2, 0::2]
        x01 = x[:, :, 0::2, 1::2]
        x10 = x[:, :, 1::2, 0::2]
        x11 = x[:, :, 1::2, 1::2]

        # 2. Haar 小波变换公式
        # LL: 低频 (平均值，代表光照/大致结构)
        # LH: 水平低频+垂直高频 (检测水平边缘/行间差异)
        # HL: 垂直低频+水平高频 (检测垂直边缘/列间差异)
        # HH: 双向高频 (检测对角线边缘/噪声)
        
        # 这里的 0.5 是归一化因子，保证能量守恒或数值稳定
        LL = 0.5 * (x00 + x01 + x10 + x11)
        LH = 0.5 * (x00 + x01 - x10 - x11)
        HL = 0.5 * (x00 - x01 + x10 - x11)
        HH = 0.5 * (x00 - x01 - x10 + x11)

        # 3. 通道堆叠
        # 输出形状变为 (B, 4C, H/2, W/2)
        # 顺序很重要：后面解码器预测时要对应这个顺序
        out = torch.cat([LL, LH, HL, HH], dim=1)
        
        return out

class IDWT_Upsample(nn.Module):
    """
    逆离散小波上采样 (Inverse Discrete Wavelet Transform Upsampling)
    DWT 的逆变换。
    
    Input:  (B, 4*C, H_small, W_small)
    Output: (B, C, H_small*2, W_small*2)
    """
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # 1. 通道拆分
        # 输入是 4C 通道，我们需要把它拆回 LL, LH, HL, HH
        # chunk(4, dim=1) 表示在通道维度切成 4 份
        C_out = x.shape[1] // 4
        LL, LH, HL, HH = torch.chunk(x, 4, dim=1)

        # 2. 逆 Haar 小波变换公式 (代数推导的逆运算)
        # x00 = (LL + LH + HL + HH) / 2
        # ... 推导过程略，直接写结果
        # 注意：因为 DWT 乘了 0.5，这里 IDWT 需要乘 0.5 才能还原 (0.5*0.5*4 = 1)
        # 或者是简单的加减：
        # (LL+LH) = x00 + x01
        # (HL+HH) = x00 - x01
        # -> (LL+LH) + (HL+HH) = 2 * x00 -> x00 = (sum) / 2
        
        x00 = 0.5 * (LL + LH + HL + HH)
        x01 = 0.5 * (LL + LH - HL - HH)
        x10 = 0.5 * (LL - LH + HL - HH)
        x11 = 0.5 * (LL - LH - HL + HH)

        # 3. 像素重组 (Pixel Shuffle 的手动版)
        # 我们需要创建一个大图 (B, C, 2H, 2W) 并把像素填回去
        B, C, H, W = LL.shape
        # 创建输出张量 (device 和 dtype 要一致)
        out = torch.zeros(B, C, H*2, W*2, device=x.device, dtype=x.dtype)
        
        # 填空
        out[:, :, 0::2, 0::2] = x00
        out[:, :, 0::2, 1::2] = x01
        out[:, :, 1::2, 0::2] = x10
        out[:, :, 1::2, 1::2] = x11
        
        return out

class Predictor(nn.Module):
    """
    轻量级预测器 P: 用于学习空间上的纹理和噪声分布模式
    使用 Depthwise 卷积减少参数，避免过拟合
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.ReflectionPad2d(1),
            # Depthwise 提取空间相关性
            nn.Conv2d(in_channels, in_channels, kernel_size=3, groups=in_channels, bias=True),
            nn.PReLU(),
            # Pointwise 跨通道交互
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=True)
        )
        self._init_weights()

    def _init_weights(self):
        """
        【核心修复】Identity 初始化！
        让 P(x) = x。
        这样 LH = x01 - P(x00) = x01 - x00。这就变成了一个完美的水平方向梯度算子！
        此时 LH, HL, HH 在初始状态下就是真正的高频边缘/噪声！
        """
        with torch.no_grad():
            pw_conv = self.net[-1]
            pw_conv.weight.zero_()
            # 设为对角阵，实现通道级的恒等映射
            for i in range(min(pw_conv.in_channels, pw_conv.out_channels)):
                pw_conv.weight[i, i, 0, 0] = 1.0
            if pw_conv.bias is not None:
                pw_conv.bias.zero_()

    def forward(self, x):
        """【修复】增加前向传播"""
        return self.net(x)

class Updater(nn.Module):
    """
    轻量级更新器 U: 利用高频信息对低频基底进行抗混叠平滑
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, groups=in_channels, bias=True),
            nn.PReLU(),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=True)
        )
        self._init_weights()

    def _init_weights(self):
        # 初始不更新，保持基底原样
        with torch.no_grad():
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)
            
    def forward(self, x):
        """【修复】增加前向传播"""
        return self.net(x)

class AdaptiveLiftingWavelet(nn.Module):
    """
    自适应提升小波变换 (Illumination-Adaptive Lifting Wavelet)
    严格可逆，包含正向 DWT (Down) 和逆向 IDWT (Up)
    """
    def __init__(self, channels):
        super().__init__()
        # 针对 LH, HL, HH 的三个预测器 (输入为 LL 的通道数)
        self.P1 = Predictor(channels, channels)
        self.P2 = Predictor(channels, channels)
        self.P3 = Predictor(channels, channels)
        
        # 针对 LL 的更新器 (输入为 3 个高频拼接后的通道数，即 3 * channels)
        self.U = Updater(channels * 3, channels)

    def forward_down(self, x):
        """
        正向变换 (用于 Encoder 下采样)
        x: (B, C, H, W)
        返回: (B, 4C, H/2, W/2)  [LL, LH, HL, HH]
        """
        # 1. Split
        x00 = x[:, :, 0::2, 0::2]
        x01 = x[:, :, 0::2, 1::2]
        x10 = x[:, :, 1::2, 0::2]
        x11 = x[:, :, 1::2, 1::2]

        # 2. Predict (预测高频残差)
        # TODO: 其余三个子带也作为参数
        LH = x01 - self.P1(x00)
        HL = x10 - self.P2(x00)
        HH = x11 - self.P3(x00)

        # 3. Update (更新低频光照基底)
        high_concat = torch.cat([LH, HL, HH], dim=1)
        LL = x00 + self.U(high_concat)

        return torch.cat([LL, LH, HL, HH], dim=1)

    def forward_up(self, coeffs):
        """
        逆向变换 (用于 Decoder 上采样 / FDRM 模块)
        coeffs: (B, 4C, H/2, W/2)
        返回: (B, C, H, W)
        """
        C = coeffs.shape[1] // 4
        LL = coeffs[:, 0:C, :, :]
        LH = coeffs[:, C:2*C, :, :]
        HL = coeffs[:, 2*C:3*C, :, :]
        HH = coeffs[:, 3*C:4*C, :, :]

        # 1. Inverse Update (完美还原基底 x00)
        high_concat = torch.cat([LH, HL, HH], dim=1)
        x00 = LL - self.U(high_concat)

        # 2. Inverse Predict (完美还原其他空间像素)
        x01 = LH + self.P1(x00)
        x10 = HL + self.P2(x00)
        x11 = HH + self.P3(x00)

        B, C_ch, H_half, W_half = x00.shape
        out = torch.stack([x00, x01, x10, x11], dim=2)   # (B, C, 4, H/2, W/2)
        out = out.reshape(B, C_ch * 4, H_half, W_half)    # (B, 4C, H/2, W/2)  交错排列
        out = F.pixel_shuffle(out, upscale_factor=2)       # (B, C, H, W)

        return out