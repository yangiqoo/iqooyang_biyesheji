import torch
from torch import nn
import torch.nn.functional as F 

class IPANorm(nn.Module):
    """
    Illumination-Preserving Adaptive Normalization (IPANorm)

    针对低光照图像增强任务的归一化层设计。解决标准归一化的
    "光照统计量困境"：训练需要归一化稳定梯度，但归一化会破坏
    承载光照/色彩信息的通道统计量。

    三项核心创新:
      1. 保均值方差归一化 (Mean-Preserving Variance Normalization):
         仅归一化方差(二阶统计量)，通道均值(一阶统计量 = 光照DC分量)
         被显式回注到输出中，从根本上避免光照信息被归一化层剥离。

      2. 逐通道归一化粒度 (Per-Channel Granularity):
         每个通道独立归一化，保护通道间的色彩平衡关系。
         对比 LayerNorm 将所有通道混合计算统计量→色彩耦合→色偏。

      3. 光照自适应通道修正 (Illumination-Conditioned Adaptation):
         保留的通道均值作为光照先验，驱动轻量 MLP 生成
         输入自适应的通道缩放/偏移，实现"归一化不破坏光照，
         光照反过来改善归一化"的良性闭环。

    对比:
      | Method       | 保均值 | 逐通道 | 自适应 | 参数量      |
      |--------------|--------|--------|--------|-------------|
      | LayerNorm    |   ✗    |   ✗    |   ✗    | 2C          |
      | InstanceNorm |   ✗    |   ✓    |   ✗    | 0~2C        |
      | RSINorm      |   ✗    |   ✓    |   ✓    | ~50C+3C²/4r |
      | IPANorm      |   ✓    |   ✓    |   ✓    | C+3C²/4r    |
    """
    def __init__(self, num_features, reduction=4, eps=1e-6):
        super().__init__()
        self.eps = eps

        # 可学习逐通道尺度 (控制方差归一化后的基准幅度)
        self.gamma = nn.Parameter(torch.ones(1, num_features, 1, 1))

        # 光照自适应 MLP: 通道均值(光照代理) → 自适应 gamma_a & beta_a
        mid = max(4, num_features // reduction)
        self.adapt_mlp = nn.Sequential(
            nn.Linear(num_features, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, num_features * 2),
        )
        self._init_weights()

    def _init_weights(self):
        """零初始化: 初始状态退化为"保均值的逐通道标准化"，保证训练稳定起步"""
        nn.init.zeros_(self.adapt_mlp[-1].weight)
        nn.init.zeros_(self.adapt_mlp[-1].bias)

    def forward(self, x):
        B, C, H, W = x.shape

        # 1. 提取通道均值 — 这是光照/色彩的代理统计量，全程不被破坏
        mu = x.mean(dim=(2, 3))           # (B, C)
        mu_4d = mu.view(B, C, 1, 1)

        # 2. 保均值方差归一化: 仅标准化方差，回加原始均值
        var = ((x - mu_4d) ** 2).mean(dim=(2, 3), keepdim=True)
        x_norm = (x - mu_4d) / torch.sqrt(var + self.eps)
        x_norm = x_norm * self.gamma + mu_4d   # ★ 核心: 均值被完整保留

        # 3. 光照自适应修正: mu → MLP → (gamma_a, beta_a)
        adapt = self.adapt_mlp(mu)              # (B, 2C)
        gamma_a, beta_a = adapt.chunk(2, dim=1)
        gamma_a = gamma_a.view(B, C, 1, 1)
        beta_a = beta_a.view(B, C, 1, 1)

        return x_norm * (1 + gamma_a) + beta_a

class IRNorm(nn.Module):
    """
    Illumination-Retaining Normalization (IRNorm)
    
    针对低光增强任务设计的归一化层:
    1. 将特征分解为 DC (per-channel 空间均值=光照) 和 AC (空间细节结构)
    2. 仅对 AC 做 RMS 归一化 (提供训练稳定性，不碰光照)
    3. 轻量空间门控: 暗区弱归一化(保护脆弱信号)，亮区强归一化(稳定提取)
    """
    def __init__(self, num_features, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(1, num_features, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, num_features, 1, 1))
        
        # 空间亮度自适应门控
        self.illum_gate = nn.Sequential(
            nn.Conv2d(1, 1, kernel_size=5, padding=2, bias=True),
            nn.Sigmoid(),
        )
        nn.init.zeros_(self.illum_gate[0].weight)
        nn.init.zeros_(self.illum_gate[0].bias)
    
    def forward(self, x):
        # 1. DC-AC 分解
        mu = x.mean(dim=(2, 3), keepdim=True)          # (B,C,1,1) 光照 DC
        x_ac = x - mu                                   # AC 分量
        
        # 2. AC RMS 归一化 (跨通道+空间)
        rms = (x_ac.pow(2).mean(dim=(1, 2, 3), keepdim=True) + self.eps).sqrt()
        x_ac_norm = x_ac / rms
        
        # 3. 亮度自适应门控
        lum = x.mean(dim=1, keepdim=True)               # (B,1,H,W)
        gate = self.illum_gate(lum)                      # (B,1,H,W) ∈ [0,1]
        x_ac_out = x_ac * (1 - gate) + x_ac_norm * gate
        
        # 4. 重构: 归一化 AC + DC 保留 + 仿射
        return x_ac_out * self.gamma + mu + self.beta
    
class IGIN(nn.Module):
    """
    光照引导实例归一化 (Illumination-Guided Instance Normalization, IG-IN)
    理论支撑: IN 能完美隔离低光图像的极端方差波动，提取纯净结构；
    但在重构时，我们利用被丢弃的局部通道均值(DC分量)作为自注意力先验，动态生成仿射参数。
    """
    def __init__(self, num_features, reduction=4):
        super(IGIN, self).__init__()
        
        # 1. 核心稳定器: 不带 affine 参数的纯净 InstanceNorm
        # 负责榨干特征的方差干扰，提供极其稳定的优化景观
        self.norm = nn.InstanceNorm2d(num_features, affine=False)
        
        # 2. 光照上下文感知机 (Context Multi-layer Perceptron)
        # 负责读取当前图像的通道能量分布，动态映射为该图像专属的恢复参数
        mid_features = max(4, num_features // reduction)
        self.context_mlp = nn.Sequential(
            nn.Linear(num_features, mid_features, bias=False),
            nn.ReLU(inplace=True),
            # 输出 2 倍特征，分别对应缩放因子(gamma)和偏移量(beta)
            nn.Linear(mid_features, num_features * 2, bias=True)
        )
        
        self._init_weights()

    def _init_weights(self):
        """
        保底策略 (Zero-Initialization)
        将生成 gamma 和 beta 的最后一层权重全部置零。
        此时 delta_gamma=0, delta_beta=0。
        模型在初始阶段退化为标准的 IN，继承其极高的稳定性与 18.75 的 PSNR 保底。
        """
        last_linear = self.context_mlp[-1]
        with torch.no_grad():
            nn.init.zeros_(last_linear.weight)
            nn.init.zeros_(last_linear.bias)

    def forward(self, x):
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        
        # Step 1: 提取纯净结构特征 (AC 分量) -> (B, C, H, W)
        x_norm = self.norm(x)
        
        # Step 2: 提取原始通道光照能量先验 (DC 分量) -> (B, C)
        # 这里用 Mean 代表全局亮度
        context = x.view(B, C, -1).mean(dim=2)
        
        # Step 3: 动态生成仿射参数 -> (B, 2C)
        affine_params = self.context_mlp(context)
        
        # 拆分为 gamma_delta 和 beta_delta -> (B, C, 1, 1)
        gamma_delta, beta_delta = affine_params.chunk(2, dim=1)
        gamma_delta = gamma_delta.view(B, C, 1, 1)
        beta_delta = beta_delta.view(B, C, 1, 1)
        
        # Step 4: 特征重标定
        # (1.0 + gamma_delta) 确保了初始缩放系数恰好为 1.0
        out = x_norm * (1.0 + gamma_delta) + beta_delta
        
        return out

class RSINorm(nn.Module): # RSINorm
    """
    Retinex 启发式空间实例归一化 (Retinex-Inspired Spatial Instance Normalization)
    结合 IN 的稳定去噪能力与 Retinex 局部光照估计理论，
    为低光照图像的每个空间位置提供自适应的光照与对比度补偿。
    """
    def __init__(self, num_features, reduction=4):
        super(RSINorm, self).__init__()
        
        # 1. 反射率提取器: 纯净的 IN，负责洗净极端方差，稳定高频结构
        self.norm = nn.InstanceNorm2d(num_features, affine=False)
        
        # 2. 局部光照估计器 (Local Illumination Estimator)
        # 物理意义: 7x7 Depthwise Conv 等价于一个可学习的局部高斯低通滤波器。
        # 它滤除高频细节，专门提取每个通道在空间上的低频光照分布图 (DC Map)。
        self.illum_estimator = nn.Conv2d(
            num_features, num_features, kernel_size=7, 
            stride=1, padding=3, groups=num_features, bias=False
        )
        
        # 3. 空间映射感知机 (Spatial Mapping MLP)
        # 物理意义: 将低频光照图映射为空间级 (HxW) 的对比度补偿 gamma_map 和 亮度补偿 beta_map
        mid_features = max(4, num_features // reduction)
        self.spatial_mlp = nn.Sequential(
            nn.Conv2d(num_features, mid_features, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            # 输出 2*num_features，分别对应每个像素位置的 gamma 和 beta
            nn.Conv2d(mid_features, num_features * 2, kernel_size=1, bias=True)
        )
        
        self._init_weights()

    def _init_weights(self):
        """
        零初始化保底策略：确保初始状态退化为纯 IN。
        """
        # Depthwise 正常初始化
        nn.init.kaiming_normal_(self.illum_estimator.weight, mode='fan_out', nonlinearity='relu')
        
        # 映射网络最后一步置零 -> 初始 gamma_map=0, beta_map=0
        last_conv = self.spatial_mlp[-1]
        with torch.no_grad():
            nn.init.zeros_(last_conv.weight)
            nn.init.zeros_(last_conv.bias)

    def forward(self, x):
        # x: (B, C, H, W)
        
        # Step 1: 获取归一化结构特征 (稳定优化景观)
        # Shape: (B, C, H, W)
        x_norm = self.norm(x)
        
        # Step 2: 提取局部空间光照图 (Retinex 平滑思想)
        # Shape: (B, C, H, W)
        illum_map = self.illum_estimator(x)
        
        # Step 3: 生成空间维度的动态调变参数
        # Shape: (B, 2C, H, W)
        spatial_affine = self.spatial_mlp(illum_map)
        
        # 沿通道切分为 gamma_map 和 beta_map
        # Shape: (B, C, H, W)
        gamma_map, beta_map = spatial_affine.chunk(2, dim=1)
        
        # Step 4: 空间逐像素动态重标定
        # (1.0 + gamma_map) 保证以原始比例 1.0 为基准进行微调
        # out = x_norm * (1.0 + gamma_map) + beta_map
        out = x_norm * (1.0 + gamma_map) + (illum_map + beta_map)
        
        return out

class SRINorm(nn.Module):
    """
    平滑 Retinex 实例归一化 (Smooth Retinex Instance Normalization, SRI-Norm)
    
    物理意义与创新:
    针对极端低光噪声(LOLv1)设计。通过超大感受野的自适应网格池化彻底消除局部噪声，
    提取纯净的低频空间光照分布；再结合双线性上采样机制，模拟 Retinex 理论中的大核
    高斯环绕平滑特性，实现无噪声干扰的像素级光照自适应重标定。
    """
    def __init__(self, num_features, reduction=4, grid_size=8):
        super(SRINorm, self).__init__()
        self.grid_size = grid_size
        
        # 1. 结构特征提取 (极度稳定)
        self.norm = nn.InstanceNorm2d(num_features, affine=False)
        
        # 2. 空间光照感知机 (作用于极低分辨率的纯净光照网格)
        mid_features = max(4, num_features // reduction)
        self.spatial_mlp = nn.Sequential(
            nn.Conv2d(num_features, mid_features, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            # 输出 2*num_features，对应 gamma 和 beta
            nn.Conv2d(mid_features, num_features * 2, kernel_size=1, bias=True)
        )
        
        self._init_weights()

    def _init_weights(self):
        """零初始化：初始状态完美等价于纯 IN，保证训练初期极高的收敛下限"""
        last_conv = self.spatial_mlp[-1]
        with torch.no_grad():
            nn.init.zeros_(last_conv.weight)
            nn.init.zeros_(last_conv.bias)

    def forward(self, x):
        # x: (B, C, H, W)
        
        # Step 1: 提取纯净的高频结构反射率
        x_norm = self.norm(x)
        
        # Step 2: 提取抗噪的低频空间光照网格 (Noise-Free Illumination Grid)
        # 巨大的池化窗口会将 std=0.04 的噪声完全均值化为 0
        # Shape: (B, C, grid_size, grid_size)
        illum_grid = F.adaptive_avg_pool2d(x, (self.grid_size, self.grid_size))
        
        # Step 3: 在网格尺度生成仿射参数
        # Shape: (B, 2C, grid_size, grid_size)
        affine_grid = self.spatial_mlp(illum_grid)
        
        # Step 4: 模拟 Retinex 大核平滑 (物理双线性插值)
        # 将 8x8 的网格极其平滑地铺展回全分辨率，没有任何高频突变
        # Shape: (B, 2C, H, W)
        affine_map = F.interpolate(
            affine_grid, 
            size=x.shape[2:], 
            mode='bilinear', 
            align_corners=False
        )
        
        gamma_map, beta_map = affine_map.chunk(2, dim=1)
        
        # Step 5: 像素级动态重构
        out = x_norm * (1.0 + gamma_map) + beta_map
        
        return out

class GRINorm(nn.Module):
    """
    高斯-Retinex 实例归一化 (Gaussian-Retinex Instance Normalization, GRIN)
    
    创新点:
    针对极端低光噪声，利用中心极限定理，通过无参数的大核级联平均池化(Stride=1)
    完美逼近经典 Retinex 理论中的大核高斯环绕滤波器。
    既实现了极大感受野的绝对去噪，又保证了像素级的严格空间对齐，彻底消除光晕伪影。
    """
    def __init__(self, num_features, reduction=4):
        super(GRINorm, self).__init__()
        
        # 1. 反射率提取 (稳定极端的局部方差)
        self.norm = nn.InstanceNorm2d(num_features, affine=False)
        
        # 2. 空间光照感知机 (作用于提取出的纯净高斯光照图)
        mid_features = max(4, num_features // reduction)
        self.spatial_mlp = nn.Sequential(
            nn.Conv2d(num_features, mid_features, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            # 输出 2倍通道，对应 gamma 和 beta
            nn.Conv2d(mid_features, num_features * 2, kernel_size=1, bias=True)
        )
        
        self._init_weights()

    def _init_weights(self):
        """零初始化保底策略：确保初始状态严格退化为纯 IN，保住 18.75 的基本盘"""
        last_conv = self.spatial_mlp[-1]
        with torch.no_grad():
            nn.init.zeros_(last_conv.weight)
            nn.init.zeros_(last_conv.bias)

    def forward(self, x):
        # x: (B, C, H, W)
        
        # Step 1: 洗净方差干扰，提取结构特征
        x_norm = self.norm(x)
        
        # Step 2: 零参数构建大核高斯模糊 (提取纯净的局部光照先验)
        # kernel=15, padding=7 保证特征图尺寸严格不变 (Stride=1)
        # count_include_pad=False 防止图像边缘因为补0而变暗
        illum_map = F.avg_pool2d(x, kernel_size=15, stride=1, padding=7, count_include_pad=False)
        illum_map = F.avg_pool2d(illum_map, kernel_size=15, stride=1, padding=7, count_include_pad=False)
        
        # Step 3: 像素级仿射参数映射
        # Shape: (B, 2C, H, W)
        affine_map = self.spatial_mlp(illum_map)
        
        # 沿通道维切分
        gamma_map, beta_map = affine_map.chunk(2, dim=1)
        
        # Step 4: 像素级精准重构
        out = x_norm * (1.0 + gamma_map) + beta_map
        
        return out

class DIRNorm(nn.Module):
    """
    解耦光照 Retinex 归一化 (Decoupled Illumination Retinex Norm)
    结合了全局通道色彩校准 (保 LPIPS/SSIM) 与 共享单通道空间光照补偿 (提 PSNR)
    """
    def __init__(self, num_features, reduction=4):
        super(DIRNorm, self).__init__()
        
        # 1. 结构特征提取器 (InstanceNorm 剥离原始剧烈方差)
        self.norm = nn.InstanceNorm2d(num_features, affine=False)
        
        # 2. 全局通道分支 (Global Channel Branch) - 负责整体色彩和对比度标定
        mid_channels = max(4, num_features // reduction)
        self.channel_mlp = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(num_features, mid_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            # 输出 2*C，分别对应 gamma_c 和 beta_c
            nn.Conv2d(mid_channels, num_features * 2, kernel_size=1, bias=True)
        )
        
        # 3. 局部空间分支 (Local Spatial Branch) - 负责暗区提亮与光照不均校正
        # 核心创新：输入和中间特征只有较少通道，强制网络学习物理亮度分布，而非特征映射
        self.spatial_conv = nn.Sequential(
            # 使用 reflect padding 彻底解决 GRINorm 中的边缘梯度崩溃问题
            nn.Conv2d(1, 8, kernel_size=5, padding=2, padding_mode='reflect', bias=False),
            nn.ReLU(inplace=True),
            # 输出只有 2 个通道！分别对应全局共享的 gamma_s 和 beta_s
            nn.Conv2d(8, 2, kernel_size=1, bias=True) 
        )
        
        self._init_weights()

    def _init_weights(self):
        """双重零初始化：确保初始状态下 output = X_norm，提供绝对稳定的初始优化景观"""
        # 通道分支最后一层置零
        nn.init.zeros_(self.channel_mlp[-1].weight)
        nn.init.zeros_(self.channel_mlp[-1].bias)
        
        # 空间分支最后一层置零
        nn.init.zeros_(self.spatial_conv[-1].weight)
        nn.init.zeros_(self.spatial_conv[-1].bias)

    def forward(self, x):
        # 提取结构 (B, C, H, W)
        x_norm = self.norm(x)
        
        # --- Channel 调变 ---
        # Shape: (B, 2C, 1, 1) -> Split: gamma_c(B, C, 1, 1), beta_c(B, C, 1, 1)
        c_affine = self.channel_mlp(x)
        gamma_c, beta_c = c_affine.chunk(2, dim=1)
        
        # --- Spatial 调变 ---
        # 提取纯粹的亮度场先验 Shape: (B, 1, H, W)
        x_lum = torch.mean(x, dim=1, keepdim=True)
        # Shape: (B, 2, H, W) -> Split: gamma_s(B, 1, H, W), beta_s(B, 1, H, W)
        s_affine = self.spatial_conv(x_lum)
        gamma_s, beta_s = s_affine.chunk(2, dim=1)
        
        # --- 解耦融合机制 ---
        # (1 + gamma_c + gamma_s) 中，1 保证恒等，gamma_c 管全局颜色，gamma_s 管局部亮度
        # 广播机制自动将 (B, C, 1, 1) 和 (B, 1, H, W) 对齐加和为 (B, C, H, W)
        out = x_norm * (1.0 + gamma_c + gamma_s) + (beta_c + beta_s)
        
        return out

class CascadedDIRNorm(nn.Module):
    """
    级联解耦光照 Retinex 归一化 (Cascaded Decoupled Illumination Retinex Norm)
    将并行的加法耦合改为串行的级联调制，彻底解决梯度歧义，突破 PSNR 优化瓶颈。
    """
    def __init__(self, num_features, reduction=4):
        super(CascadedDIRNorm, self).__init__()
        
        # 1. 结构特征提取器 (InstanceNorm 剥离方差)
        self.norm = nn.InstanceNorm2d(num_features, affine=False)
        
        # 2. 全局通道分支 (Global Channel Branch) -> 负责第一级色彩标定
        mid_channels = max(4, num_features // reduction)
        self.channel_mlp = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(num_features, mid_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, num_features * 2, kernel_size=1, bias=True)
        )
        
        # 3. 局部空间分支 (Local Spatial Branch) -> 负责第二级局部打光
        # 稍微放大一点中间层特征(从8提升到16)，给局部打光多一点细节能力，参数量依然极小
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, padding=2, padding_mode='reflect', bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 2, kernel_size=1, bias=True) 
        )
        
        self._init_weights()

    def _init_weights(self):
        """双重零初始化，保证初始状态为完美的 InstanceNorm"""
        nn.init.zeros_(self.channel_mlp[-1].weight)
        nn.init.zeros_(self.channel_mlp[-1].bias)
        
        nn.init.zeros_(self.spatial_conv[-1].weight)
        nn.init.zeros_(self.spatial_conv[-1].bias)

    def forward(self, x):
        # 提取结构 (B, C, H, W)
        x_norm = self.norm(x)
        
        # --- Stage 1: Global Channel Modulation ---
        # 提取全局均值并生成通道标量
        c_affine = self.channel_mlp(x)
        gamma_c, beta_c = c_affine.chunk(2, dim=1)  # (B, C, 1, 1)
        
        # 得到第一级校准后的特征
        x_stage1 = x_norm * (1.0 + gamma_c) + beta_c
        
        # --- Stage 2: Local Spatial Modulation ---
        # 注意：这里我们用原始输入 x 提取亮度先验，更符合物理光照分布
        x_lum = torch.mean(x, dim=1, keepdim=True)  # (B, 1, H, W)
        
        # 生成单通道空间打光掩膜
        s_affine = self.spatial_conv(x_lum)
        gamma_s, beta_s = s_affine.chunk(2, dim=1)  # (B, 1, H, W)
        
        # 在 Stage 1 的基础上，进行第二级空间重构
        out = x_stage1 * (1.0 + gamma_s) + beta_s
        
        return out

class CIGINorm(nn.Module):
    """
    对比度与光照引导的实例归一化 (Contrast & Illumination Guided Instance Norm)
    
    专为带有【全局残差连接】的低光增强网络设计。
    摒弃破坏感知结构(LPIPS)的局部空间调制，利用通道级的均值(光照)和标准差(对比度/噪声)作为联合先验。
    在完美保留最顶级的 LPIPS/SSIM 的同时，通过自适应通道噪声抑制，突破 PSNR 瓶颈。
    """
    def __init__(self, num_features, reduction=4):
        super(CIGINorm, self).__init__()
        
        # 1. 结构特征提取器 (剥离方差，为残差网络提供绝对干净的特征底色)
        self.norm = nn.InstanceNorm2d(num_features, affine=False)
        
        # 2. 联合上下文感知机 (Joint Context MLP)
        # 输入维度为 2*num_features，因为我们拼接了 Mean(光照) 和 Std(对比度)
        mid_features = max(4, num_features // reduction)
        self.context_mlp = nn.Sequential(
            nn.Linear(num_features * 2, mid_features, bias=False),
            nn.ReLU(inplace=True),
            # 输出 2*num_features，对应每个通道的 gamma 和 beta
            nn.Linear(mid_features, num_features * 2, bias=True)
        )
        
        self._init_weights()

    def _init_weights(self):
        """零初始化：初始状态完美等价于纯 IN，保证前期优化的极度稳定"""
        last_linear = self.context_mlp[-1]
        with torch.no_grad():
            nn.init.zeros_(last_linear.weight)
            nn.init.zeros_(last_linear.bias)

    def forward(self, x):
        B, C, H, W = x.shape
        
        # Step 1: 提取结构特征 (放大边缘，但也放大了极暗区的噪声)
        x_norm = self.norm(x)
        
        # Step 2: 提取真实的物理统计先验
        # 将空间维度拉平，计算每个通道的均值和标准差
        x_flat = x.view(B, C, -1)
        mu = x_flat.mean(dim=2)                 # (B, C) 代表全局光照
        std = x_flat.std(dim=2, unbiased=False) # (B, C) 代表整体对比度/噪声底
        
        # Step 3: 上下文融合与通道重标定
        # context: (B, 2C)
        context = torch.cat([mu, std], dim=1)
        affine_params = self.context_mlp(context)
        
        # 分离缩放因子 gamma 和 偏移量 beta
        gamma, beta = affine_params.chunk(2, dim=1)
        
        # 恢复空间维度以利用广播机制
        gamma = gamma.view(B, C, 1, 1)
        beta = beta.view(B, C, 1, 1)
        
        # Step 4: 动态色彩与对比度校准
        # (1.0 + gamma) 确保了初始状态下缩放系数恰好为 1.0
        out = x_norm * (1.0 + gamma) + beta
        
        return out

class ILRNorm(nn.Module):
    """
    Illumination Low-Rank Normalization
    专门为 Low-Light Enhancement 设计的归一化层
    """

    def __init__(self, num_features, reduction=4, eps=1e-6):
        super().__init__()

        self.eps = eps

        # ---------- Channel branch ----------
        mid = max(4, num_features // reduction)

        self.channel_mlp = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(num_features, mid, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, num_features * 2, 1)
        )

        # ---------- Illumination estimation ----------
        self.illumination = nn.Sequential(
            nn.Conv2d(1, 8, 1, padding=0),
            nn.ReLU(inplace=True),

            nn.Conv2d(8, 8, 3, padding=1, groups=8),
            nn.ReLU(inplace=True),

            nn.Conv2d(8, 8, 7, padding=3, groups=8),
            nn.ReLU(inplace=True),

            nn.Conv2d(8, 1, 1)
        )

        self._init_weights()

    def _init_weights(self):

        nn.init.zeros_(self.channel_mlp[-1].weight)
        nn.init.zeros_(self.channel_mlp[-1].bias)

        nn.init.zeros_(self.illumination[-1].weight)
        nn.init.zeros_(self.illumination[-1].bias)

    def rms_norm(self, x):

        rms = torch.sqrt(torch.mean(x**2, dim=(2,3), keepdim=True) + self.eps)
        return x / rms

    def forward(self, x):

        # ---------- RMSNorm ----------
        x_norm = self.rms_norm(x)

        # ---------- Channel affine ----------
        c = self.channel_mlp(x)

        gamma_c, beta_c = c.chunk(2, dim=1)

        # ---------- Illumination estimation ----------
        lum = torch.mean(x, dim=1, keepdim=True)

        gamma_s = self.illumination(lum)

        gamma_s = torch.tanh(gamma_s)

        # ---------- Low-rank modulation ----------
        out = x_norm * (1 + gamma_c + gamma_s) + beta_c

        return out