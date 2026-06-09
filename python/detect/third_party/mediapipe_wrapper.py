from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import cv2
import mediapipe as mp


@dataclass
class HandResult:
    detected: bool
    handedness: Optional[str]
    score: Optional[float]
    landmarks: Optional[List[List[float]]]


class MediaPipeHandDetector:
    """
    MediaPipe Hands 单帧封装。

    输入：
        一帧 BGR 图像
    输出：
        这一帧是否检测到手、左右手类别、21个关键点
    """

    def __init__(
        self,
        max_num_hands: int = 1,
        model_complexity: int = 0,
        min_detection_confidence: float = 0.25,
        min_tracking_confidence: float = 0.25,
        static_image_mode: bool = False,
    ) -> None:
        self.mp_hands = mp.solutions.hands

        self.hands = self.mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=max_num_hands,
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def detect(self, frame_bgr) -> HandResult:
        """
        对单帧做手部关键点检测。
        landmarks 为 MediaPipe 归一化坐标 [x, y, z]。
        """
        if frame_bgr is None:
            return HandResult(False, None, None, None)

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self.hands.process(frame_rgb)

        if not results.multi_hand_landmarks:
            return HandResult(False, None, None, None)

        hand_landmarks = results.multi_hand_landmarks[0]

        handedness = None
        score = None
        if results.multi_handedness:
            info = results.multi_handedness[0].classification[0]
            handedness = info.label
            score = float(info.score)

        landmarks = []
        for lm in hand_landmarks.landmark:
            landmarks.append([float(lm.x), float(lm.y), float(lm.z)])

        return HandResult(True, handedness, score, landmarks)

    def draw_landmarks(self, frame_bgr, hand_result: HandResult):
        """
        把关键点画到图像上，便于调试。
        """
        if frame_bgr is None:
            return frame_bgr

        vis = frame_bgr.copy()
        if not hand_result.detected or hand_result.landmarks is None:
            return vis

        h, w = vis.shape[:2]
        points = []
        for x, y, z in hand_result.landmarks:
            px = int(x * w)
            py = int(y * h)
            points.append((px, py))
            cv2.circle(vis, (px, py), 3, (0, 255, 0), -1)

        connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16),
            (13, 17), (17, 18), (18, 19), (19, 20),
            (0, 17)
        ]

        for a, b in connections:
            if a < len(points) and b < len(points):
                cv2.line(vis, points[a], points[b], (255, 0, 0), 2)

        if hand_result.handedness is not None:
            txt = hand_result.handedness
            if hand_result.score is not None:
                txt += f" {hand_result.score:.2f}"
            cv2.putText(vis, txt, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        return vis

    def close(self) -> None:
        if self.hands is not None:
            self.hands.close()