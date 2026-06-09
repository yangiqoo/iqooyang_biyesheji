from __future__ import annotations

import cv2
import numpy as np

import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F


IAT_ROOT = (
    Path(__file__).resolve().parents[1]
    / "third_party"
    / "Illumination-Adaptive-Transformer-main"
    / "IAT_enhance"
)
IAT_DEFAULT_WEIGHT = IAT_ROOT / "best_Epoch_lol_v1.pth"


def is_low_light(frame_bgr: np.ndarray, threshold: float = 80.0) -> bool:
    """
    判断当前帧是否为低光图像。

    frame_bgr: OpenCV 读取的 BGR 图像
    threshold: LAB 空间 L 通道均值阈值，越大越容易判为低光

    """
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_channel = lab[:, :, 0]
    mean_l = float(np.mean(l_channel))
    return mean_l < threshold


class IATEnhancer:
    """
    IAT 低光增强器封装
    """

    def __init__(
        self,
        weight_path: str | Path = IAT_DEFAULT_WEIGHT,
        device: Optional[str] = None,
        pad_multiple: int = 32,
    ) -> None:
        self.weight_path = Path(weight_path)
        self.pad_multiple = pad_multiple

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        if not self.weight_path.exists():
            raise RuntimeError(f"IAT 权重文件不存在: {self.weight_path}")

        if str(IAT_ROOT) not in sys.path:
            sys.path.insert(0, str(IAT_ROOT))

        try:
            from model.IAT_main import IAT
        except Exception as exc:
            raise RuntimeError(f"导入 IAT 模型失败: {exc}") from exc

        try:
            model = IAT().to(self.device)
            state_dict = torch.load(self.weight_path, map_location=self.device)
            model.load_state_dict(state_dict)
            model.eval()
            self.model = model
            print(f"[INFO] IAT 模型加载完成，device={self.device}")
        except Exception as exc:
            raise RuntimeError(f"IAT 加载失败: {exc}") from exc

    def _pad_tensor(self, tensor: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        """
        将输入 pad 到 pad_multiple 的整数倍，避免某些网络结构尺寸不匹配。
        """
        _, _, h, w = tensor.shape
        pad_h = (self.pad_multiple - h % self.pad_multiple) % self.pad_multiple
        pad_w = (self.pad_multiple - w % self.pad_multiple) % self.pad_multiple

        if pad_h == 0 and pad_w == 0:
            return tensor, (0, 0)

        padded = F.pad(tensor, (0, pad_w, 0, pad_h), mode="reflect")
        return padded, (pad_h, pad_w)

    def _unpad_tensor(self, tensor: torch.Tensor, pad_hw: tuple[int, int]) -> torch.Tensor:
        """
        去掉 pad，恢复原始尺寸。
        """
        pad_h, pad_w = pad_hw

        if pad_h > 0:
            tensor = tensor[:, :, :-pad_h, :]
        if pad_w > 0:
            tensor = tensor[:, :, :, :-pad_w]

        return tensor

    def enhance(self, frame_bgr: np.ndarray) -> np.ndarray:
        """
        对单帧 BGR 图像执行 IAT 增强。

        参数:
            frame_bgr: 输入 BGR 图像

        返回:
            enhanced_bgr: 增强后的 BGR 图像
        """
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).float() / 255.0
        tensor = tensor.permute(2, 0, 1).unsqueeze(0).to(self.device)

        tensor, pad_hw = self._pad_tensor(tensor)

        with torch.inference_mode():
            _, _, enhanced = self.model(tensor)

        enhanced = self._unpad_tensor(enhanced, pad_hw)
        enhanced = enhanced.clamp(0.0, 1.0)

        enhanced_np = enhanced.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
        enhanced_np = (enhanced_np * 255.0).round().astype(np.uint8)

        enhanced_bgr = cv2.cvtColor(enhanced_np, cv2.COLOR_RGB2BGR)
        return enhanced_bgr


def preprocess_for_hand_detection(
    frame_bgr: np.ndarray,
    enhancer: IATEnhancer,
    enable: bool = True,
    auto: bool = True,
    low_light_threshold: float = 80.0,
) -> tuple[np.ndarray, dict]:
    """
    手部检测前处理接口：只使用 IAT。

    参数:
        frame_bgr: 输入 BGR 图像
        enhancer: 预先初始化好的 IATEnhancer
        enable: 是否启用增强
        auto: 是否先做低光判断；True 时仅低光图像才增强
        low_light_threshold: 低光阈值

    返回:
        processed_frame: 处理后的 BGR 图像
        info: 调试信息字典
    """
    info = {
        "enhanced": False,
        "low_light": False,
        "backend": "none",
        "error": None,
    }

    if not enable:
        return frame_bgr, info

    if auto:
        low_light = is_low_light(frame_bgr, threshold=low_light_threshold)
        info["low_light"] = low_light
        if not low_light:
            return frame_bgr, info
    else:
        info["low_light"] = True

    try:
        out = enhancer.enhance(frame_bgr)
        info["enhanced"] = True
        info["backend"] = "iat"
        return out, info
    except Exception as exc:
        info["error"] = str(exc)
        raise RuntimeError(f"IAT 增强失败: {exc}") from exc
    


#运动感知局部增强
class MotionAwareEnhancer:

    def __init__(
        self,
        padding: int = 40,
        gamma: float = 0.6,
        clahe_clip: float = 2.0,
        clahe_grid: tuple = (8, 8),
        blur_size: int = 51,
    ):

        self.padding = padding
        self.gamma = gamma
        self.clahe_clip = clahe_clip
        self.clahe_grid = clahe_grid
        self.blur_size = blur_size

        self.last_roi = None
        self.prev_center = None
        self.motion_vector = (0, 0)

    # ==========================================
    # 外部使用---------------------------------------------------------------------------------***
    # ==========================================
    def process(self, frame: np.ndarray):

        enhanced = frame.copy()

        if self.last_roi is None:
            enhanced = self._global_enhance(enhanced)

            return enhanced, {
                "mode": "global",
                "roi": None,
            }

        h, w = frame.shape[:2]

        x1, y1, x2, y2 = self._predict_roi()

        x1 = max(0, x1)
        y1 = max(0, y1)

        x2 = min(w, x2)
        y2 = min(h, y2)

        roi = enhanced[y1:y2, x1:x2]

        if roi.size == 0:
            return frame, {
                "mode": "invalid_roi"
            }

        roi_enhanced = self._enhance_roi(roi)

        blended = self._blend_roi(
            original=enhanced,
            enhanced_roi=roi_enhanced,
            roi=(x1, y1, x2, y2)
        )

        return blended, {
            "mode": "roi",
            "roi": (x1, y1, x2, y2),
        }

    # ==========================================
    # MediaPipe之后更新运动轨迹
    # ==========================================
    def update(self, landmarks, frame_shape):

        h, w = frame_shape[:2]

        pts = np.array(landmarks).reshape(-1, 3)

        xs = pts[:, 0] * w
        ys = pts[:, 1] * h

        x1 = int(xs.min()) - self.padding
        y1 = int(ys.min()) - self.padding

        x2 = int(xs.max()) + self.padding
        y2 = int(ys.max()) + self.padding

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        if self.prev_center is not None:

            dx = cx - self.prev_center[0]
            dy = cy - self.prev_center[1]

            self.motion_vector = (dx, dy)

        self.prev_center = (cx, cy)

        self.last_roi = (x1, y1, x2, y2)

    # ==========================================
    # ROI预测
    # ==========================================
    def _predict_roi(self):

        x1, y1, x2, y2 = self.last_roi

        dx, dy = self.motion_vector

        return (
            x1 + dx,
            y1 + dy,
            x2 + dx,
            y2 + dy,
        )

    # ==========================================
    # 全局增强
    # ==========================================
    def _global_enhance(self, frame):

        return self._enhance_roi(frame)

    # ==========================================
    # ROI增强
    # ==========================================
    def _enhance_roi(self, roi):

        # Gamma
        table = np.array([
            ((i / 255.0) ** self.gamma) * 255
            for i in np.arange(256)
        ]).astype("uint8")

        roi = cv2.LUT(roi, table)

        # CLAHE
        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)

        l, a, b = cv2.split(lab)

        clahe = cv2.createCLAHE(
            clipLimit=self.clahe_clip,
            tileGridSize=self.clahe_grid
        )

        l = clahe.apply(l)

        lab = cv2.merge((l, a, b))

        roi = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        return roi

    # ==========================================
    # 边缘融合
    # ==========================================
    def _blend_roi(
        self,
        original,
        enhanced_roi,
        roi,
    ):

        x1, y1, x2, y2 = roi

        h, w = original.shape[:2]

        enhanced_full = original.copy()

        enhanced_full[y1:y2, x1:x2] = enhanced_roi

        mask = np.zeros((h, w), dtype=np.float32)

        cv2.rectangle(
            mask,
            (x1, y1),
            (x2, y2),
            1,
            -1
        )

        mask = cv2.GaussianBlur(
            mask,
            (self.blur_size, self.blur_size),
            0
        )

        mask = mask[..., None]

        output = (
            original * (1 - mask) +
            enhanced_full * mask
        ).astype(np.uint8)

        return output
    

def _odd_kernel(size: int) -> int:
    """OpenCV 高斯核尺寸须为正奇数。"""
    size = max(3, int(size))
    if size % 2 == 0:
        size += 1
    return size


# 热力图引导的弱光增强（无深度学习推理，便于 720p～8K 等多分辨率部署）
class MotionHeatmapEnhancer:
    """
    在上一帧手部关键点邻域生成平滑权重图，对当前帧做 gamma + 乘性提亮。
    圆半径按「手部像素包围盒」与图像短边比例自适应，避免固定像素半径在 4K/8K 上过小、在低分辨率上过大。
    可选 motion_strength（归一化坐标下的位移强度）略提高增亮幅度，体现「运动辅助」而不改变主结构。
    """

    def __init__(
        self,
        gain: float = 1.8,
        alpha: float = 0.6,
        # 半径 ≈ hand_span_mult * 手部包围盒最大边长，再限制在 [radius_min_frac, radius_max_frac] * min(h,w) 内
        hand_span_mult: float = 0.42,
        radius_min_frac: float = 0.012,
        radius_max_frac: float = 0.11,
        blur_sigma_ratio: float = 0.85,
        motion_gain_boost_cap: float = 0.22,
    ) -> None:
        self.gain = gain
        self.alpha = alpha
        self.hand_span_mult = hand_span_mult
        self.radius_min_frac = radius_min_frac
        self.radius_max_frac = radius_max_frac
        self.blur_sigma_ratio = blur_sigma_ratio
        self.motion_gain_boost_cap = motion_gain_boost_cap

    def _radius_px(self, shape: tuple[int, ...], landmarks: Optional[list]) -> int:
        h, w = int(shape[0]), int(shape[1])
        m = max(min(h, w), 1)

        if landmarks is None:
            return max(int(self.radius_max_frac * m * 0.55), int(self.radius_min_frac * m))

        pts = np.asarray(landmarks, dtype=np.float64).reshape(-1, 3)
        xs = np.clip(pts[:, 0] * w, 0, w - 1)
        ys = np.clip(pts[:, 1] * h, 0, h - 1)
        span = float(max(xs.max() - xs.min(), ys.max() - ys.min(), 1.0))

        r = int(self.hand_span_mult * span)
        r_lo = int(self.radius_min_frac * m)
        r_hi = int(self.radius_max_frac * m)
        return int(np.clip(r, max(r_lo, 6), max(r_hi, r_lo + 1)))

    def _blur_ksize(self, radius_px: int, shape: tuple[int, ...]) -> int:
        h, w = int(shape[0]), int(shape[1])
        m = max(min(h, w), 1)
        k = int(_odd_kernel(2 * int(radius_px * self.blur_sigma_ratio) + 1))
        return int(np.clip(k, 5, _odd_kernel(min(m, 151))))

    def create_heatmap(self, shape: tuple[int, ...], landmarks: Optional[list]) -> tuple[np.ndarray, dict]:
        h, w = int(shape[0]), int(shape[1])
        heatmap = np.zeros((h, w), dtype=np.float32)
        radius_px = self._radius_px(shape, landmarks)
        ksize = self._blur_ksize(radius_px, shape)
        meta = {"radius_px": radius_px, "blur_ksize": ksize, "landmarks_used": landmarks is not None}

        if landmarks is None:
            # 无上一帧手位：用画面中心渐弱权重，避免全图 heatmap=1 导致过强全局提亮
            cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
            yy, xx = np.ogrid[:h, :w]
            #rr = float(max(self.radius_max_frac * min(h, w), 32.0))
            rr = float(min(h, w)) * 0.6
            dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2).astype(np.float32)
            heatmap = np.clip(1.0 - (dist / rr)**4, 0.0, 1.0)
        else:
            for lm in landmarks:
                x = int(np.clip(float(lm[0]) * w, 0, w - 1))
                y = int(np.clip(float(lm[1]) * h, 0, h - 1))
                cv2.circle(heatmap, (x, y), radius_px, 1.0, -1)

        heatmap = cv2.GaussianBlur(heatmap, (ksize, ksize), 0)
        heatmap = cv2.normalize(heatmap, None, 0, 1, cv2.NORM_MINMAX)
        return heatmap, meta

    def enhance(
        self,
        frame_bgr: np.ndarray,
        landmarks: Optional[list] = None,
        motion_strength: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        """
        返回: (增强后 BGR, 单通道热力图 [0,1], 调试信息)
        motion_strength: 由上游根据关键点中心位移平滑得到，典型为小非负数。
        """
        frame = frame_bgr.astype(np.float32) / 255.0
        heatmap, meta = self.create_heatmap(frame.shape, landmarks)
        motion_strength = float(max(0.0, motion_strength))
        boost = 1.0 + min(self.motion_gain_boost_cap, motion_strength * 2.8)
        meta["motion_boost"] = boost

        heatmap_3 = np.repeat(heatmap[:, :, None], 3, axis=2)

        gamma = 1.0 - heatmap_3 * self.alpha
        gamma = np.clip(gamma, 0.3, 1.0)
        enhanced = np.power(frame, gamma)

        effective_gain = 1.0 + (self.gain - 1.0) * heatmap_3 * boost
        enhanced = enhanced * effective_gain
        enhanced = np.clip(enhanced, 0.0, 1.0)

        out_bgr = (enhanced * 255.0).astype(np.uint8)
        meta["backend"] = "heatmap_guided"
        return out_bgr, heatmap, meta