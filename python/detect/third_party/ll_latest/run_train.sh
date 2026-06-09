#!/bin/bash

# ==========================================
# 1. 环境准备与目录锁定
# ==========================================
# 无论你在哪个路径下执行此脚本，这行魔法代码都会自动将工作目录(cd)切换到该脚本所在的绝对路径。
# 这样能彻底杜绝 relative path (相对路径) 找不到文件（如 train.py 或 ./runs）的问题。
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
cd "$SCRIPT_DIR"

echo "==================================================="
echo "📁 工作目录已自动切换至: $SCRIPT_DIR"
echo "==================================================="

# 优化 PyTorch 多线程性能，防止 DataLoader 进程之间的 CPU 资源争抢
export OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ==========================================
# 2. 核心超参数配置区 (方便集中管理)
# ==========================================
# 硬件配置
NUM_GPUS=2                   # 使用的显卡数量
MASTER_PORT=29510            # DDP 通信端口 (若遇冲突可随意改一个空闲端口，如 29501)

# 路径配置
EXP_NAME="v:4.2_norm:irn_bz:2_200_freq_weight_10"
DATA_ROOT="/home/qw/workspace/pip3/LOLdataset"
SAVE_DIR="./runs_improve"            # 实验日志与权重保存路径

# 训练超参
BATCH_SIZE=2                 # 单卡 Batch Size (总 Batch Size = 单卡 * 显卡数)
EPOCHS=150                   # 总训练轮数
LR=5e-5                      # 初始学习率
WARMUP=20                    # Warmup 轮数
WORKERS=8                    # DataLoader 的 num_workers
IMAGE_SIZE=256               # 数据集图片分辨率

# 断点续训配置 (如果需要断点续训，取消注释并填入正确的 pth 路径)
# RESUME_CKPT="./runs/exp_20240320_103000/ckpts/last_model.pth"
RESUME_CKPT=""               # 留空则代表从头开始训练

# ==========================================
# 3. 构建并执行启动命令
# ==========================================
echo "🚀 正在启动 FDE-Net 分布式训练..."
echo "🖥️  显卡数量 : $NUM_GPUS"
echo "📦 数据路径 : $DATA_ROOT"
echo "⚙️  Batch Size: $BATCH_SIZE (单卡)"
echo "==================================================="

# 组装基础命令
CMD="torchrun --nproc_per_node=$NUM_GPUS --master_port=$MASTER_PORT train.py \
    --data_root $DATA_ROOT \
    --exp_name $EXP_NAME
    --batch_size $BATCH_SIZE \
    --epochs $EPOCHS \
    --lr $LR \
    --warmup_epochs $WARMUP \
    --num_workers $WORKERS \
    --save_dir $SAVE_DIR" \

# 如果配置了断点续训路径，则追加 --resume 参数
if [ -n "$RESUME_CKPT" ]; then
    echo "🔄 检测到断点续训路径，准备加载: $RESUME_CKPT"
    CMD="$CMD --resume $RESUME_CKPT"
fi

# 执行最终命令
eval $CMD