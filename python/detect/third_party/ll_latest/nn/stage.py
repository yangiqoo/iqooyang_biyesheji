import torch
from torch import nn
from .block import ResBlock, FDRM_Module


# class Wavelet_Encoder_Block(nn.Module):
#     """
#     极简频域编码器: DWT 下采样 → 1×1 投影 → ResBlocks
#     无 FSCA / E_WAM，信息路径清晰无门控
#     """
#     def __init__(self, in_channels, out_channels, wavelet, num_res_blocks=2):
#         super().__init__()
#         self.wavelet = wavelet
#         dwt_channels = in_channels * 4  # DWT 输出 4 倍通道

#         # DWT 后通道投影 + 特征精炼
#         self.proj = nn.Sequential(
#             nn.Conv2d(dwt_channels, out_channels, kernel_size=1, bias=False),
#             nn.PReLU(),
#         )
#         self.res_blocks = nn.Sequential(*[
#             ResBlock(out_channels) for _ in range(num_res_blocks)
#         ])

#     def forward(self, x):
#         # x: (B, C_in, H, W)
#         coeffs = self.wavelet.forward_down(x)  # (B, 4*C_in, H/2, W/2)
#         feat = self.proj(coeffs)                # (B, out_ch, H/2, W/2)
#         feat = self.res_blocks(feat)            # (B, out_ch, H/2, W/2)
#         # feat 既向下传递又作为 skip connection
#         return feat, feat

class Wavelet_Encoder_Block(nn.Module):
    def __init__(self, in_channels, out_channels, wavelet, num_res_blocks=2):
        super().__init__()
        self.wavelet = wavelet
        
        # 非对称分配：给高频(复杂细节和噪声)更多通道
        ll_ch = out_channels // 4     # 25% 的通道给光照分布
        hf_ch = out_channels - ll_ch  # 75% 的通道给细节和去噪
        
        self.ll_proj = nn.Sequential(
            nn.Conv2d(in_channels, ll_ch, kernel_size=1, bias=False),
            nn.PReLU(),
        )
        self.hf_proj = nn.Sequential(
            # 注意这里输入变成了 4C (即 in_channels * 4)，
            # 让高频投影层不仅能看到高频，也能看到低频作为上下文条件！
            nn.Conv2d(in_channels * 4, hf_ch, kernel_size=1, bias=False),
            nn.PReLU(),
        )
        
        self.res_blocks = nn.Sequential(*[
            ResBlock(out_channels) for _ in range(num_res_blocks)
        ])

    def forward(self, x):
        coeffs = self.wavelet.forward_down(x)           # (B, 4C, H/2, W/2)
        C = x.shape[1]
        ll = coeffs[:, :C]                              # (B, C, H/2, W/2) 
        
        # 低频自己玩自己的，保持光照纯洁性
        ll_feat = self.ll_proj(ll)                      
        
        # 高频在提取时，把 4C (包含低频) 一起喂进去，实现“光照引导的高频精炼”
        hf_feat = self.hf_proj(coeffs)                  
        
        skip = torch.cat([ll_feat, hf_feat], dim=1)     # (B, out_channels, H/2, W/2)
        feat = self.res_blocks(skip)
        return feat, feat


class Wavelet_Decoder_Block(nn.Module):
    """
    极简频域解码器: FDRM (解耦预测 LL/HF → IDWT) → ResBlocks
    """
    def __init__(self, bottom_channels, skip_channels, out_channels, wavelet, num_res_blocks=2):
        super().__init__()
        self.fdrm = FDRM_Module(bottom_channels, skip_channels, out_channels, wavelet)
        self.res_blocks = nn.Sequential(*[
            ResBlock(out_channels) for _ in range(num_res_blocks)
        ])

    def forward(self, bottom_feat, skip_feat):
        up = self.fdrm(bottom_feat, skip_feat)  # (B, out_ch, 2H, 2W)
        out = self.res_blocks(up)                # (B, out_ch, 2H, 2W)
        return out
