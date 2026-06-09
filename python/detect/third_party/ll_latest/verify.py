"""
FDE_Net v2 验证脚本
1. 检查参数量
2. 验证前向传播
3. 验证小波可逆性
"""
import torch
from nn.fde_net import FDE_Net
from nn.wavelet import AdaptiveLiftingWavelet

def test_forward_pass():
    print("=" * 60)
    print("[TEST 1] Forward pass & parameter count")
    print("=" * 60)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = FDE_Net().to(device)

    # 统计参数
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total params:     {total_params:,}")
    print(f"  Trainable params: {trainable_params:,}")
    print(f"  Approx size:      {total_params * 4 / 1024 / 1024:.1f} MB (FP32)")

    # 前向测试
    x = torch.randn(2, 3, 256, 256, device=device)
    with torch.no_grad():
        y = model(x)
    print(f"  Input shape:  {tuple(x.shape)}")
    print(f"  Output shape: {tuple(y.shape)}")
    print(f"  Output range: [{y.min().item():.4f}, {y.max().item():.4f}]")
    assert y.shape == x.shape, f"Shape mismatch: {y.shape} != {x.shape}"
    assert y.min() >= 0.0 and y.max() <= 1.0, "Output out of [0, 1] range"
    print("  ✓ Forward pass OK\n")

def test_wavelet_invertibility():
    print("=" * 60)
    print("[TEST 2] Adaptive Lifting Wavelet invertibility")
    print("=" * 60)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    for ch in [3, 48, 96]:
        w = AdaptiveLiftingWavelet(ch).to(device)
        x = torch.randn(2, ch, 64, 64, device=device)
        coeffs = w.forward_down(x)
        x_rec = w.forward_up(coeffs)
        err = (x - x_rec).abs().max().item()
        status = "✓" if err < 1e-5 else "✗"
        print(f"  channels={ch:3d}  max_error={err:.2e}  {status}")

    print()

def test_zero_init_identity():
    print("=" * 60)
    print("[TEST 3] Zero-init global residual (initial output ≈ input)")
    print("=" * 60)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = FDE_Net().to(device)
    x = torch.rand(1, 3, 128, 128, device=device) * 0.3  # 模拟低光输入

    with torch.no_grad():
        y = model(x)
    diff = (y - x).abs().max().item()
    print(f"  max |output - input| = {diff:.6f}")
    status = "✓" if diff < 0.01 else "✗ (expected near-zero at init)"
    print(f"  {status}")
    print()

if __name__ == '__main__':
    test_forward_pass()
    test_wavelet_invertibility()
    test_zero_init_identity()
    print("All tests completed.")
