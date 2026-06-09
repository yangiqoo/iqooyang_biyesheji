from __future__ import annotations

import os

import cv2
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from detect.models.backbones.lstm_net import GestureLSTM
from detect.third_party.mediapipe_wrapper import MediaPipeHandDetector
from detect.utils.temporal_buffer import TemporalWindowBuffer
from detect.utils.light_enhance import MotionHeatmapEnhancer

ID2LABEL = {
    0: "D0X",
    1: "B0A",
    2: "B0B",
    3: "G01",
    4: "G02",
    5: "G03",
    6: "G04",
    7: "G05",
    8: "G06",
    9: "G07",
    10: "G08",
    11: "G09",
    12: "G10",
    13: "G11",
}


def normalize_landmarks(landmarks) -> np.ndarray:
    """
    和训练阶段一致：
    1. wrist 为原点
    2. 用整体尺度归一化
    输出 shape=(63,)
    """
    pts = np.asarray(landmarks, dtype=np.float32)  # (21, 3)
    wrist = pts[0].copy()
    pts = pts - wrist

    scale = np.linalg.norm(pts[:, :2], axis=1).max()
    if scale > 1e-6:
        pts = pts / scale

    return pts.reshape(-1).astype(np.float32)


class GestureRecognizerService:
    """
    统一手势识别服务：
    - 输入单帧 BGR 图像
    - 内部维护固定时间窗
    - 自动重采样到固定长度后送模型
    - 输出 0~13 的类别码、标签、置信度等信息
    """

    def __init__(
        self,
        weight_path: str | Path,
        input_size: int = 63,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_classes: int = 14,
        dropout: float = 0.3,
        bidirectional: bool = True,
        window_seconds: float = 2.0,
        target_len: int = 32,
        min_real_frames: int = 8,
        stable_count_threshold: int = 3,
        show_threshold: float = 0.5,
        detector_max_num_hands: int = 1,
        detector_model_complexity: int = 0,
        detector_min_detection_conf: float = 0.25,
        detector_min_tracking_conf: float = 0.25,
        device: Optional[str] = None,


        
    ) -> None:
        self.weight_path = Path(weight_path)
        self.num_classes = num_classes
        self.stable_count_threshold = stable_count_threshold
        self.show_threshold = show_threshold

        self.prev_landmarks = None
        self.prev_center = None  # 上一成功帧关键点中心（归一化 0~1）
        self.motion_strength = 0.0

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        self.model = GestureLSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_classes=num_classes,
            dropout=dropout,
            bidirectional=bidirectional,
        ).to(self.device)

        checkpoint = torch.load(self.weight_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        self.detector = MediaPipeHandDetector(
            max_num_hands=detector_max_num_hands,
            model_complexity=detector_model_complexity,
            min_detection_confidence=detector_min_detection_conf,
            min_tracking_confidence=detector_min_tracking_conf,
            static_image_mode=False,
        )
         #------------------------------------------------------------------------------------------------------------
        #self.iat_enhancer = IATEnhancer(device=None)#iat增强
        #self.motion_enhancer = MotionAwareEnhancer()#运动感知增强
        self.heatmap_enhancer = MotionHeatmapEnhancer()#热力图感知增强
        #------------------------------------------------------------------------------------------------------------
        
        
    
        
        self.temporal_buffer = TemporalWindowBuffer(
            window_seconds=window_seconds,
            target_len=target_len,
            min_real_frames=min_real_frames,
        )


        

        self.pred_buffer = deque(maxlen=stable_count_threshold)
        self.last_pred_id = 0
        self.last_prob = 0.0
        self._heatmap = None
        

    def reset(self) -> None:
        self.temporal_buffer.reset()
        self.pred_buffer.clear()
        self.last_pred_id = 0
        self.last_prob = 0.0
        self.prev_landmarks = None
        self.prev_center = None
        self.motion_strength = 0.0

    def close(self) -> None:
        self.detector.close()

    def _predict_sequence(self, sequence_np: np.ndarray) -> tuple[int, float]:
        """
        sequence_np: (T, 63)
        return: pred_id, pred_prob
        """
        x = torch.from_numpy(sequence_np).unsqueeze(0).to(self.device)  # (1, T, 63)

        with torch.no_grad():
            logits = self.model(x)
            probs = F.softmax(logits, dim=1)
            pred_id = int(torch.argmax(probs, dim=1).item())
            pred_prob = float(probs[0, pred_id].item())

        return pred_id, pred_prob

    def _update_motion_state(self, landmarks):
        """
        根据手部关键点估计运动强度
        """
        if landmarks is None:
            return

        pts = np.asarray(landmarks, dtype=np.float32)

        # 取21个点的中心
        center = np.mean(pts[:, :2], axis=0)

        if self.prev_center is not None:
            motion = np.linalg.norm(center - self.prev_center)

            # 平滑运动值
            self.motion_strength = (
                0.7 * self.motion_strength +
                0.3 * motion
            )

        self.prev_center = center

    def process_frame(self, frame_bgr: np.ndarray, timestamp: Optional[float] = None) -> Dict[str, Any]:
        """
        输入一帧图像，输出当前识别结果
        参数:
            frame_bgr: numpy.ndarray, OpenCV BGR 图像
            timestamp: 可选，外部传入时间戳；不传则自动用 time.time()

        返回:
            {
                "code": 0~13,
                "label": str,
                "prob": float,
                "detected": bool,
                "stable": bool,
                "display": bool,
                "landmarks_ok": bool,
                "real_frames_in_window": int,
            }
        """
        if timestamp is None:
            timestamp = time.time()

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        low_light = np.median(gray) < 15  # 中位数抗极端像素
        #print(f"[GestureRecognizerService] 光照检测: median={np.median(gray):.1f} low_light={low_light}")
        enhance_info: Dict[str, Any] = {
            "enhanced": False,
            "low_light": bool(low_light),
            "backend": "none",
            "heatmap_meta": None,
        }

        if low_light:
            processed_frame, _heatmap, hm_meta = self.heatmap_enhancer.enhance(
                frame_bgr,
                self.prev_landmarks,
                motion_strength=self.motion_strength,
            )
            enhance_info["enhanced"] = True
            self._heatmap = _heatmap
            enhance_info["backend"] = hm_meta.get("backend", "heatmap_guided")
            enhance_info["heatmap_meta"] = hm_meta
        else:
            processed_frame = frame_bgr

        result = self.detector.detect(processed_frame)
        landmarks_ok = bool(result.detected and result.landmarks is not None)

        # 为下一帧热力图提供手位，并估计归一化空间运动强度（略调增亮）
        if landmarks_ok:

            self.prev_landmarks = result.landmarks

            pts = np.asarray(result.landmarks, dtype=np.float32)
            center = np.mean(pts[:, :2], axis=0)

            if self.prev_center is not None:
                motion = np.linalg.norm(center - self.prev_center)

                self.motion_strength = (
                    0.7 * self.motion_strength +
                    0.3 * motion
                )

            self.prev_center = center

        else:

            self.prev_landmarks = None
            self.prev_center = None
            self.motion_strength = 0.0


        if landmarks_ok:
            feat = normalize_landmarks(result.landmarks)
            self.temporal_buffer.push(timestamp, feat)
        else:
            self.temporal_buffer.trim_to_now(timestamp)

        stable = False
        display = False

        sequence_np = self.temporal_buffer.build_fixed_length_sequence()
        if sequence_np is not None:
            pred_id, pred_prob = self._predict_sequence(sequence_np)
            self.pred_buffer.append(pred_id)

            if len(self.pred_buffer) == self.stable_count_threshold:
                if len(set(self.pred_buffer)) == 1:
                    stable = True
                    self.last_pred_id = self.pred_buffer[-1]
                    self.last_prob = pred_prob

            if stable and self.last_pred_id != 0 and self.last_prob >= self.show_threshold:
                display = True

        return {
            "code": self.last_pred_id,
            "label": ID2LABEL[self.last_pred_id],
            "prob": self.last_prob,
            "detected": bool(result.detected),
            "stable": stable,
            "display": display,
            "landmarks_ok": landmarks_ok,
            "real_frames_in_window": len(self.temporal_buffer),
            "landmarks": result.landmarks,
            "raw_result": result,
            "low_light": low_light,
            "enhanced": enhance_info["enhanced"],
            "enhance_backend": enhance_info["backend"],
            "heatmap_meta": enhance_info["heatmap_meta"],
            "processed_frame": processed_frame,
            "original_frame": frame_bgr,
            "hot_map":self._heatmap
        }
