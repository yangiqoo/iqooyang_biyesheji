from nn.fde_net import FDE_Net
from torchinfo import summary
import torch

model = FDE_Net().to('cuda')
checkpoint = torch.load('/home/qw/.pip3_/ll/runs_improve/exp_v:3_norm:irn_bz:change_loss_625_long_20260308_123112/ckpts/best_model.pth')

# 3. 强行加载，见证奇迹的时刻
model.load_state_dict(checkpoint['model_state_dict'], strict=True)
# summary(model, input_size=(2, 3, 256, 256))