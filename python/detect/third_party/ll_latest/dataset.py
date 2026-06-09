import os
import random
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

class LOLDataset(Dataset):
    """
    [重构版] 低光照有监督成对数据集 (LOL Dataset)
    
    特点:
    1. 严格的成对数据增强 (同步裁剪、同步翻转)
    2. 严格的 [0, 1] 归一化，抛弃 GAN 的 [-1, 1]
    3. 自动处理尺寸以适应 4 层 U-Net (宽高必须是 16 的倍数)
    """
    def __init__(self, root_dir, mode='train', crop_size=384):
        super().__init__()
        self.mode = mode
        self.crop_size = crop_size
        
        # 目录结构配置 (适配 LOL 数据集的标准结构: our485 为训练集, eval15 为验证集)
        sub_dir = 'our485' if mode == 'train' else 'eval15'
        self.low_path = os.path.join(root_dir, sub_dir, 'low')
        self.high_path = os.path.join(root_dir, sub_dir, 'high')
        
        # 获取所有图片文件名 (确保低光和正常光图片同名对齐)
        self.image_list = sorted(os.listdir(self.low_path))
        
        if len(self.image_list) == 0:
            raise ValueError(f"未能找到图像，请检查路径: {self.low_path}")
            
        print(f"[{mode.upper()}] Dataset Loaded: {len(self.image_list)} paired images.")

    def __len__(self):
        return len(self.image_list)

    def _paired_transform(self, low_img, high_img):
        """
        核心逻辑：成对数据增强
        确保 Low 和 High 图像经历完全相同的空间变换
        """
        if self.mode == 'train':
            # 1. 随机裁剪 (Random Crop)
            # 【修复点】: get_image_size 只返回宽(w)和高(h)两个值
            w, h = TF.get_image_size(low_img) 
            
            # 如果原图比 crop_size 小，先稍微放大一点
            if h < self.crop_size or w < self.crop_size:
                low_img = TF.resize(low_img, (self.crop_size, self.crop_size), Image.BICUBIC)
                high_img = TF.resize(high_img, (self.crop_size, self.crop_size), Image.BICUBIC)
                # 放大后重新获取尺寸，防止后面的裁剪越界！
                w, h = TF.get_image_size(low_img) 
                
            # 获取随机裁剪的坐标
            top = random.randint(0, h - self.crop_size)
            left = random.randint(0, w - self.crop_size)
            
            # 同步裁剪
            low_img = TF.crop(low_img, top, left, self.crop_size, self.crop_size)
            high_img = TF.crop(high_img, top, left, self.crop_size, self.crop_size)
            
            # 2. 随机水平翻转 (Random Horizontal Flip)
            if random.random() > 0.5:
                low_img = TF.hflip(low_img)
                high_img = TF.hflip(high_img)
                
            # 3. 随机垂直翻转 (Random Vertical Flip)
            if random.random() > 0.5:
                low_img = TF.vflip(low_img)
                high_img = TF.vflip(high_img)
                
        else:
            # 验证/测试模式：保持 16 的倍数
            low_img = TF.resize(low_img, (400, 608), Image.BICUBIC)
            high_img = TF.resize(high_img, (400, 608), Image.BICUBIC)

        # 4. 转换为 Tensor (数值自动归一化到 [0, 1])
        low_tensor = TF.to_tensor(low_img)
        high_tensor = TF.to_tensor(high_img)
        
        return low_tensor, high_tensor

    def __getitem__(self, index):
        img_name = self.image_list[index]
        
        # 1. 读取成对图片
        low_img = Image.open(os.path.join(self.low_path, img_name)).convert('RGB')
        high_img = Image.open(os.path.join(self.high_path, img_name)).convert('RGB')
        
        # 2. 应用严格同步的空间变换和归一化
        low_tensor, high_tensor = self._paired_transform(low_img, high_img)
        
        # 3. 返回字典
        return {
            'low': low_tensor,    # (3, H, W) 范围 [0, 1]
            'high': high_tensor,  # (3, H, W) 范围 [0, 1] (即 Ground Truth)
            'name': img_name      # 文件名，用于测试时保存结果
        }