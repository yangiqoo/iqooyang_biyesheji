import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import math
from nn.wavelet import DWT_Downsample

class CharbonnierLoss(nn.Module):
    """
    平滑 L1 重建损失 (Smooth L1 / Charbonnier Loss)
    物理意义: 惩罚像素级绝对误差，保证高 PSNR，同时保持锐利边缘
    """
    def __init__(self, eps=1e-3):
        super(CharbonnierLoss, self).__init__()
        self.eps = eps

    def forward(self, x, y):
        # x, y: (B, C, H, W) 位于 [0, 1] 空间的 RGB 图像
        diff = x - y
        loss = torch.mean(torch.sqrt(diff * diff + self.eps * self.eps))
        return loss
    
class SSIMLoss(nn.Module):
    """
    结构相似度损失 (SSIM Loss)
    物理意义: 保持局部亮度、对比度和结构的视觉一致性
    """
    def __init__(self, window_size=11, channel=3):
        super(SSIMLoss, self).__init__()
        self.window_size = window_size
        self.channel = channel
        self.window = self.create_window(window_size, channel)

    def gaussian(self, window_size, sigma):
        gauss = torch.Tensor([math.exp(-(x - window_size//2)**2/float(2*sigma**2)) for x in range(window_size)])
        return gauss/gauss.sum()

    def create_window(self, window_size, channel):
        import math
        _1D_window = self.gaussian(window_size, 1.5).unsqueeze(1)
        _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
        window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
        return window

    def forward(self, img1, img2):
        # img1, img2: (B, C, H, W) 位于 [0, 1] 空间的 RGB 图像
        # 确保卷积核设备对齐
        self.window = self.window.to(img1.device)
        
        mu1 = F.conv2d(img1, self.window, padding=self.window_size//2, groups=self.channel)
        mu2 = F.conv2d(img2, self.window, padding=self.window_size//2, groups=self.channel)

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv2d(img1*img1, self.window, padding=self.window_size//2, groups=self.channel) - mu1_sq
        sigma2_sq = F.conv2d(img2*img2, self.window, padding=self.window_size//2, groups=self.channel) - mu2_sq
        sigma12 = F.conv2d(img1*img2, self.window, padding=self.window_size//2, groups=self.channel) - mu1_mu2

        C1 = 0.01**2
        C2 = 0.03**2

        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        return 1 - ssim_map.mean()
    
# class PerceptualLoss(nn.Module):
#     """
#     感知损失 (VGG Perceptual Loss)
#     物理意义: 将 RGB 图像映射到高维语义空间，比对纹理和感知细节的真实度 (降低 LPIPS)
#     """
#     def __init__(self):
#         super(PerceptualLoss, self).__init__()
#         # 加载预训练的 VGG19
#         vgg = models.vgg19(weights='DEFAULT').features
#         # 提取 relu1_2, relu2_2, relu3_4 的特征 (捕捉从浅层边缘到深层纹理)
#         self.slices = nn.ModuleList([
#             vgg[:4],    # relu1_2
#             vgg[4:9],   # relu2_2
#             vgg[9:18]   # relu3_4
#         ])
#         for param in self.parameters():
#             param.requires_grad = False
            
#         # ImageNet 标准化参数 (VGG 训练时的要求)
#         self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
#         self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

#     def forward(self, x, y):
#         # x, y: (B, 3, H, W) 位于 [0, 1] 的 RGB 图像
#         # 将 [0,1] 输入标准化到 VGG 所需的分布
#         x = (x - self.mean) / self.std
#         y = (y - self.mean) / self.std
        
#         loss = 0.0
#         for block in self.slices:
#             x = block(x)
#             y = block(y)
#             # 计算特征图的 L1 绝对距离
#             loss += F.l1_loss(x, y)
#         return loss
# class PerceptualLoss(nn.Module):
#     def __init__(self):
#         super(PerceptualLoss, self).__init__()
#         vgg = models.vgg19(weights='DEFAULT').features
#         vgg.eval() # 冻结行为
        
#         # 必须从第 0 层开始串联，保持特征流的连贯性！
#         self.slice1 = vgg[:9]   # input(3) -> relu2_2(128)  (只过前向，不贪算Loss)
#         self.slice2 = vgg[9:18] # relu2_2(128) -> relu3_4(256) (算Loss)
#         self.slice3 = vgg[18:27]# relu3_4(256) -> relu4_4(512) (算Loss)
        
#         for param in self.parameters():
#             param.requires_grad = False
            
#         self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
#         self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

#     def forward(self, x, y):
#         x = (x - self.mean) / self.std
#         y = (y - self.mean) / self.std
        
#         loss = 0.0
        
#         # 1. 穿过浅层特征 (但不计算 L1/MSE Loss)
#         x1 = self.slice1(x)
#         y1 = self.slice1(y)
#         loss += F.mse_loss(x1, y1) # 使用 MSE 缓解震荡
        
#         # 2. 穿过中层特征 (计算第一部分 Loss)
#         x2 = self.slice2(x1)
#         y2 = self.slice2(y1)
#         loss += F.mse_loss(x2, y2) # 使用 MSE 缓解震荡
        
#         # 3. 穿过高层特征 (计算第二部分 Loss)
#         x3 = self.slice3(x2)
#         y3 = self.slice3(y2)
#         loss += F.mse_loss(x3, y3)

#         return loss
class PerceptualLoss(nn.Module):
    def __init__(self):
        super(PerceptualLoss, self).__init__()
        vgg = models.vgg19(weights='DEFAULT').features
        vgg.eval() # 冻结行为
        
        # 必须从第 0 层开始串联，保持特征流的连贯性！
        self.slice1 = vgg[:9]   # input(3) -> relu2_2(128)  (只过前向，不贪算Loss)
        self.slice2 = vgg[9:18] # relu2_2(128) -> relu3_4(256) (算Loss)
        self.slice3 = vgg[18:27]# relu3_4(256) -> relu4_4(512) (算Loss)
        
        for param in self.parameters():
            param.requires_grad = False
            
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x, y):
        x = (x - self.mean) / self.std
        y = (y - self.mean) / self.std
        
        loss = 0.0
        
        # 1. 穿过浅层特征 (但不计算 L1/MSE Loss)
        x1 = self.slice1(x)
        y1 = self.slice1(y)
        loss += F.mse_loss(x1, y1) # 使用 MSE 缓解震荡
        
        # 2. 穿过中层特征 (计算第一部分 Loss)
        x2 = self.slice2(x1)
        y2 = self.slice2(y1)
        loss += F.mse_loss(x2, y2) # 使用 MSE 缓解震荡
        
        # 3. 穿过高层特征 (计算第二部分 Loss)
        x3 = self.slice3(x2)
        y3 = self.slice3(y2)
        loss += F.mse_loss(x3, y3)

        return loss
    
# class FrequencyLoss(nn.Module):
#     """
#     频域解耦约束损失 (Frequency-Decoupled Loss)
#     物理意义: 专门呼应 FDRM 模块。强制网络不仅在 RGB 空间完美还原，
#     还要保证在小波域中，低频光照和高频细节都准确无误。
#     """
#     def __init__(self):
#         super(FrequencyLoss, self).__init__()
#         self.dwt = DWT_Downsample()
#         self.l1_loss = nn.L1Loss()

#     def forward(self, x, y):
#         # x, y: 最终生成的 RGB 图像和 GT 图像
#         # 将 RGB 图变换到小波域 -> (B, 12, H/2, W/2) 
#         # (3个通道，每个通道拆分为 LL, LH, HL, HH，即 3x4=12 通道)
#         x_dwt = self.dwt(x)
#         y_dwt = self.dwt(y)
        
#         # 直接在小波域计算 L1 距离
#         # 这隐式地要求模型去拟合真实的高频边缘(消除模糊)和正确的低频光照
#         loss = self.l1_loss(x_dwt, y_dwt)
#         return loss
class FrequencyLoss(nn.Module):
    """
    频域解耦约束损失 v2 (Weighted Frequency-Decoupled Loss)
    改进: 分离 LL 和 HF 分量并给予不同权重，防止高频细节误差被低频能量淹没。
    """
    def __init__(self, weight_LL=1.0, weight_HF=5.0):
        super(FrequencyLoss, self).__init__()
        self.dwt = DWT_Downsample()
        self.l1_loss = nn.L1Loss()
        
        # 低频权重通常保持为 1.0 (因为原本就是大头)
        self.weight_LL = weight_LL
        # 高频权重必须放大 (通常设为 4.0 ~ 10.0)，迫使网络关注极小的边缘误差
        self.weight_HF = weight_HF

    def forward(self, x, y):
        # x_dwt, y_dwt shape: (B, 12, H/2, W/2)
        x_dwt = self.dwt(x)
        y_dwt = self.dwt(y)
        
        # 拆分低频和高频
        # 假设前3个通道是 LL (Low-Low), 后9个通道是高频 (LH, HL, HH)
        x_LL = x_dwt[:, :3, :, :]
        x_HF = x_dwt[:, 3:, :, :]
        
        y_LL = y_dwt[:, :3, :, :]
        y_HF = y_dwt[:, 3:, :, :]
        
        # 分别计算 L1 损失
        loss_LL = self.l1_loss(x_LL, y_LL)
        loss_HF = self.l1_loss(x_HF, y_HF)
        
        # 加权融合
        loss = (self.weight_LL * loss_LL) + (self.weight_HF * loss_HF)
        
        return loss
    
class Supervised_Loss_Manager(nn.Module):
    """
    FDE-Net 有监督增强组合损失管理中心
    """
    def __init__(self, device):
        super().__init__()
        self.device = device

        # 定义权重超参数
        self.lambda_char = 1.0
        self.lambda_ssim = 1.5
        self.lambda_vgg = 1.5   # VGG 特征值较大，权重需压低
        self.lambda_freq = 0.1   # 作为辅助物理约束
        self.lambda_ll = 1.0
        self.lambda_hf = 10.0
        
        # 实例化组件
        self.loss_char = CharbonnierLoss().to(device)
        self.loss_ssim = SSIMLoss().to(device)
        self.loss_vgg = PerceptualLoss().to(device)
        self.loss_freq = FrequencyLoss(weight_LL=self.lambda_ll, weight_HF=self.lambda_hf).to(device)
        
        

    def forward(self, fake_high, real_high, epoch):
        """
        fake_high: FDE-Net 预测的增强图像 (B, 3, H, W), 范围 [0, 1]
        real_high: GT 正常光照图像 (B, 3, H, W), 范围 [0, 1]
        返回: 总 Loss 和 包含各项 loss 明细的字典 (方便 TensorBoard 记录)
        """
        # 1. 重建约束 (保证极高的绝对信噪比)
        loss_c = self.loss_char(fake_high, real_high)
        
        # 2. 结构约束 (保证局部对比度和视觉平滑度)
        loss_s = self.loss_ssim(fake_high, real_high)
        
        # 3. 感知纹理约束 (保证恢复真实的纹理细节，抗涂抹)
        loss_v = self.loss_vgg(fake_high, real_high)
        
        # 4. 频域约束 (保证 LL 和 HF 频段的解耦正确性)
        loss_f = self.loss_freq(fake_high, real_high)

        # self.lambda_vgg = 1.0 if epoch >= 20 else 0.0
        
        # 总和
        loss_total = (self.lambda_char * loss_c + 
                      self.lambda_ssim * loss_s + 
                      self.lambda_vgg * loss_v + 
                      self.lambda_freq * loss_f)
                      
        loss_dict = {
            "Loss/Total": loss_total.item(),
            "Loss/Charbonnier": (self.lambda_char * loss_c).item(),
            "Loss/SSIM": (self.lambda_ssim * loss_s).item(),
            "Loss/Perceptual": (self.lambda_vgg * loss_v).item(),
            "Loss/Frequency": (self.lambda_freq * loss_f).item()
        }
        
        return loss_total, loss_dict