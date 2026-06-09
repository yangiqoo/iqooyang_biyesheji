import os
import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

def compute_dataset_stats(root_dir,
                          k=3.0,
                          std_threshold=0.01):
    """
    root_dir: 数据集路径
    k: 异常判断阈值倍数
    std_threshold: std过小判定阈值
    """

    transform = transforms.ToTensor()

    image_paths = []
    for root, _, files in os.walk(root_dir):
        for f in files:
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                image_paths.append(os.path.join(root, f))

    if len(image_paths) == 0:
        print("未找到图片")
        return

    print(f"共找到 {len(image_paths)} 张图片")

    # =============================
    # 第一遍：计算全局 mean/std
    # =============================
    channel_sum = torch.zeros(3)
    channel_sum_sq = torch.zeros(3)
    total_pixels = 0

    per_image_stats = []

    for path in tqdm(image_paths, desc="统计中"):
        img = Image.open(path).convert('RGB')
        img = transform(img)  # [C,H,W], range [0,1]

        c, h, w = img.shape
        num_pixels = h * w

        total_pixels += num_pixels

        channel_sum += img.sum(dim=[1, 2])
        channel_sum_sq += (img ** 2).sum(dim=[1, 2])

        # 保存单图统计
        img_mean = img.mean(dim=[1, 2])
        img_std = img.std(dim=[1, 2])

        per_image_stats.append((path, img_mean, img_std))

    dataset_mean = channel_sum / total_pixels
    dataset_std = torch.sqrt(channel_sum_sq / total_pixels - dataset_mean ** 2)

    print("\n====== 数据集统计结果 ======")
    print(f"Mean: {dataset_mean}")
    print(f"Std : {dataset_std}")

    # =============================
    # 第二遍：检测异常
    # =============================
    print("\n====== 异常图片检测 ======")

    abnormal_list = []

    for path, img_mean, img_std in per_image_stats:
        mean_deviation = torch.abs(img_mean - dataset_mean)

        # 条件1：均值偏离过大
        cond1 = (mean_deviation > k * dataset_std).any()

        # 条件2：std过小（接近纯黑）
        cond2 = (img_std < std_threshold).any()

        if cond1 or cond2:
            abnormal_list.append((path, img_mean, img_std))

    if len(abnormal_list) == 0:
        print("未发现异常图片")
    else:
        print(f"发现 {len(abnormal_list)} 张异常图片：\n")
        for path, img_mean, img_std in abnormal_list:
            print(f"文件: {path}")
            print(f"  Mean: {img_mean}")
            print(f"  Std : {img_std}")
            print("-" * 50)

    return dataset_mean, dataset_std

if __name__ == '__main__':
    compute_dataset_stats("/home/qw/workspace/pip3/LOLdataset/our485/low")