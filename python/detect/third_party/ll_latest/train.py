import os
import time
import random
import logging
import argparse
import datetime
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter

# 严格的指标计算库
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
import lpips

# 导入我们重构好的模块 (请确保文件名对应)
from dataset import LOLDataset
from nn.fde_net import FDE_Net
from losses import Supervised_Loss_Manager

# ==========================================
# 1. 实验工程化管理 (日志与环境设置)
# ==========================================

def set_seed(seed):
    """设置全局随机种子，确保实验完全可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def setup_logger(log_dir, global_rank):
    """配置纯文本 Logger，仅在主进程输出"""
    logger = logging.getLogger("FDE-Net")
    logger.setLevel(logging.INFO)
    if global_rank == 0 and not logger.handlers:
        formatter = logging.Formatter('[%(asctime)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
        # 终端输出
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)
        # 文件输出
        fh = logging.FileHandler(os.path.join(log_dir, 'train.log'))
        fh.setFormatter(formatter)
        logger.addHandler(fh)
    return logger

# ==========================================
# 2. 核心训练逻辑
# ==========================================

def main():
    parser = argparse.ArgumentParser(description="FDE-Net Industrial DDP Training")
    parser.add_argument('--data_root', type=str, required=True, help="LOL数据集根目录")
    parser.add_argument('--batch_size', type=int, default=4, help="单卡Batch Size")
    parser.add_argument('--epochs', type=int, default=300, help="总训练轮数")
    parser.add_argument('--lr', type=float, default=2e-4, help="初始学习率")
    parser.add_argument('--warmup_epochs', type=int, default=10, help="Warmup轮数")
    parser.add_argument('--num_workers', type=int, default=4, help="Dataloader Workers")
    parser.add_argument('--save_dir', type=str, default='./runs', help="实验保存根目录")
    parser.add_argument('--resume', type=str, default=None, help="断点续训的 checkpoint 路径")
    parser.add_argument('--exp_name', type=str, default=None, help="实验名称")
    parser.add_argument('--img_size', type=int, default=256, help="图片大小")
    args = parser.parse_args()

    # --- 1. DDP 初始化 (适配 torchrun) ---
    dist.init_process_group(backend='nccl')
    local_rank = int(os.environ["LOCAL_RANK"])
    global_rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    set_seed(3407) # 保证每个进程的种子稍有不同以增加数据增强多样性，但整体可复现

    # --- 2. 实验目录创建 (仅 Rank 0) ---
    exp_dir = ""
    if global_rank == 0:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_dir = os.path.join(args.save_dir, f"exp_{args.exp_name}_{timestamp}")
        os.makedirs(os.path.join(exp_dir, 'ckpts'), exist_ok=True)
        os.makedirs(os.path.join(exp_dir, 'tb_logs'), exist_ok=True)
        writer = SummaryWriter(os.path.join(exp_dir, 'tb_logs'))
    else:
        writer = None
    
    # 阻塞等待 Rank 0 建好文件夹
    dist.barrier() 
    logger = setup_logger(exp_dir if global_rank == 0 else "", global_rank)
    if global_rank == 0: logger.info(f"🚀 FDE-Net 训练启动! 实验目录: {exp_dir} | 总卡数: {world_size}")

    # --- 3. 数据加载 ---
    train_dataset = LOLDataset(args.data_root, mode='train', crop_size=args.img_size)
    val_dataset = LOLDataset(args.data_root, mode='val') # 自动被处理为 16 的倍数
    
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=global_rank, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=global_rank, shuffle=False)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=train_sampler, num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=1, sampler=val_sampler, num_workers=args.num_workers, pin_memory=True)

    # --- 4. 模型与 Loss 初始化 ---
    model = FDE_Net().to(device)
    model = nn.parallel.DistributedDataParallel(model, device_ids=[local_rank], output_device=local_rank)
    
    loss_manager = Supervised_Loss_Manager(device)
    
    # 严格的评估指标 (天然支持 DDP 分布式同步聚合计算)
    metric_psnr = PeakSignalNoiseRatio(data_range=1.0).to(device)
    metric_ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    # LPIPS 预训练模型较大，使用 alexnet 后端较快
    metric_lpips = lpips.LPIPS(net='alex').to(device)

    # --- 5. 优化器与调度器 (Warmup + Cosine) ---
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    
    scheduler_warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01, total_iters=args.warmup_epochs)
    scheduler_cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs - args.warmup_epochs, eta_min=1e-6)
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[scheduler_warmup, scheduler_cosine], milestones=[args.warmup_epochs])

    # ==========================================
    # 记录实验参数 (仅 Rank 0)
    # ==========================================
    if global_rank == 0:
        # 获取模型总参数量 (可选，方便直观了解模型大小)
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        # 使用多行字符串构建格式化的参数清单，方便自己填空和后续查阅
        config_log_str = f"""
======================================================
            🚀 FDE-Net 实验配置清单 (Config)
======================================================
▶ [基础环境 / Environment]
|-- 实验名称 (Exp Name)      : {args.exp_name if args.exp_name else "(未命名)"}
|-- 随机种子 (Seed)          : 3407
|-- 保存目录 (Save Dir)      : {exp_dir}
|-- 节点数与卡数 (World Size): {world_size} 卡 (当前 Local Rank: {local_rank})
|-- 断点续训 (Resume)        : {args.resume if args.resume else "False"}

▶ [模型与数据 / Model & Data]
|-- 数据集路径 (Data Root)   : {args.data_root}
|-- 模型总参数量             : {total_params / 1e6:.2f} M
|-- 可训练参数量             : {trainable_params / 1e6:.2f} M
|-- 全局 Batch Size          : {args.batch_size * world_size} ({args.batch_size} / GPU)
|-- 数据加载线程 (Workers)   : {args.num_workers}

▶ [优化与策略 / Optimization]
|-- 初始学习率 (Base LR)     : {args.lr}
|-- 总训练轮数 (Epochs)      : {args.epochs}
|-- 预热轮数 (Warmup)        : {args.warmup_epochs}
|-- 权重衰减 (Weight Decay)  : 1e-4

▶ [损失函数权重 / Loss Weights]
|-- CharbonnierLoss         : {loss_manager.lambda_char}
|-- SSIMLoss                : {loss_manager.lambda_ssim}
|-- PerceptualLoss          : {loss_manager.lambda_vgg}
|-- FrequencyLoss           : {loss_manager.lambda_freq}
|-- LLWeight                : {loss_manager.lambda_ll}
|-- HFWeight                : {loss_manager.lambda_hf}
======================================================
        """
        # 1. 输出到终端和文本 log 文件
        logger.info(config_log_str)

    # --- 6. 断点续训逻辑 ---
    start_epoch = 0
    best_psnr = 0.0
    if args.resume and os.path.isfile(args.resume):
        if global_rank == 0: logger.info(f"🔄 正在加载 Checkpoint: {args.resume}")
        loc = f'cuda:{local_rank}'
        checkpoint = torch.load(args.resume, map_location=loc)
        start_epoch = checkpoint['epoch']
        best_psnr = checkpoint['best_psnr']
        # 注意: 保存时存的是 model.module.state_dict()，恢复时也要对应
        model.module.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        if global_rank == 0: logger.info(f"✅ 断点恢复成功! 从 Epoch {start_epoch} 继续训练，当前 Best PSNR: {best_psnr:.2f}")

    # ==========================================
    # 7. 训练主循环
    # ==========================================
    for epoch in range(start_epoch, args.epochs):
        train_sampler.set_epoch(epoch)
        model.train()
        
        # 仅在主卡显示进度条
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}", disable=(global_rank != 0), dynamic_ncols=True)
        
        train_loss_total = 0.0
        
        for step, batch in enumerate(pbar):
            low_img = batch['low'].to(device, non_blocking=True)
            high_gt = batch['high'].to(device, non_blocking=True)
            
            optimizer.zero_grad()
            
            # 前向传播 (输出保证在 [0, 1] 范围)
            preds = model(low_img)
            
            # 计算组合 Loss
            loss, loss_dict = loss_manager(preds, high_gt, epoch)
            
            # 反向传播与优化
            loss.backward()
            # 梯度裁剪防止异常爆发
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss_total += loss.item()
            
            # 更新进度条信息
            if global_rank == 0:
                current_lr = optimizer.param_groups[0]['lr']
                postfix_str = f"LR: {current_lr:.1e} | " + " | ".join([f"{k.split('/')[-1]}: {v:.3f}" for k, v in loss_dict.items()])
                pbar.set_postfix_str(postfix_str)
                
                # TensorBoard 记录 Batch 级别的标量
                global_step = epoch * len(train_loader) + step
                if global_step % 20 == 0:
                    for k, v in loss_dict.items():
                        writer.add_scalar(f"Train_Step/{k}", v, global_step)
                        
        scheduler.step()
        
        # ==========================================
        # 8. 验证循环 (每个 Epoch 结束后严格计算指标)
        # ==========================================
        model.eval()
        metric_psnr.reset()
        metric_ssim.reset()
        val_lpips_sum = 0.0
        
        if global_rank == 0: logger.info("⏳ 正在进行全局验证...")
        
        with torch.no_grad():
            for val_step, val_batch in enumerate(val_loader):
                val_low = val_batch['low'].to(device, non_blocking=True)
                val_gt = val_batch['high'].to(device, non_blocking=True)
                
                val_preds = model(val_low)
                
                # 累加指标 (torchmetrics 会自动处理分布式同步)
                metric_psnr.update(val_preds, val_gt)
                metric_ssim.update(val_preds, val_gt)
                
                # LPIPS 要求输入范围是 [-1, 1]，因此要做线性映射
                preds_lpips = (val_preds * 2.0) - 1.0
                gt_lpips = (val_gt * 2.0) - 1.0
                lpips_val = metric_lpips(preds_lpips, gt_lpips).mean()
                val_lpips_sum += lpips_val.item()
                
                # --- 核心可视化: 顶会级张量出图 (仅截取验证集第一张图在 Rank 0 上画) ---
                if global_rank == 0 and val_step == 1:
                    # 基础视觉对比: [Input | Output | Ground Truth]
                    vis_img = torch.cat([val_low[0], val_preds[0], val_gt[0]], dim=2)
                    writer.add_image(f"Val_Visual/Epoch_{epoch+1}_Comparison", vis_img, epoch)

        # 分布式计算全局指标
        global_psnr = metric_psnr.compute().item()
        global_ssim = metric_ssim.compute().item()
        
        # LPIPS 我们采用简单的平均 (因为各个卡的 batch size 一致)
        tensor_lpips = torch.tensor([val_lpips_sum / len(val_loader)], device=device)
        dist.all_reduce(tensor_lpips, op=dist.ReduceOp.SUM)
        global_lpips = (tensor_lpips / world_size).item()
        
        # ==========================================
        # 9. 状态保存与日志输出 (仅 Rank 0)
        # ==========================================
        if global_rank == 0:
            writer.add_scalar("Val_Metrics/PSNR", global_psnr, epoch)
            writer.add_scalar("Val_Metrics/SSIM", global_ssim, epoch)
            writer.add_scalar("Val_Metrics/LPIPS", global_lpips, epoch)
            writer.add_scalar("Train_Epoch/Avg_Loss", train_loss_total / len(train_loader), epoch)
            
            logger.info(f"Epoch [{epoch+1}/{args.epochs}] 验证结果 | PSNR: {global_psnr:.2f} | SSIM: {global_ssim:.4f} | LPIPS: {global_lpips:.4f} | lr: {optimizer.param_groups[0]['lr']:.4e}")
            
            # 构建全量保存字典 (必须剥离 .module)
            save_state = {
                'epoch': epoch + 1,
                'model_state_dict': model.module.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_psnr': best_psnr,
                'current_psnr': global_psnr
            }
            
            ckpt_dir = os.path.join(exp_dir, 'ckpts')
            # 恒定保存 last.pth
            torch.save(save_state, os.path.join(ckpt_dir, 'last_model.pth'))
            
            # 更新 best_model.pth
            if global_psnr > best_psnr:
                best_psnr = global_psnr
                save_state['best_psnr'] = best_psnr
                torch.save(save_state, os.path.join(ckpt_dir, 'best_model.pth'))
                logger.info(f"🔥 新的最佳模型已保存! Best PSNR 突破至: {best_psnr:.2f}")

    # --- 10. 训练结束清理 ---
    if global_rank == 0:
        writer.close()
        logger.info("🎉 恭喜，FDE-Net 训练圆满结束！")
    dist.destroy_process_group()

if __name__ == '__main__':
    main()