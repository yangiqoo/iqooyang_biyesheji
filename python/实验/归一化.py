"""
直接指定图片路径，用 OpenCV 显示：
左侧：原始像素骨架  |  右侧：腕点平移+尺度归一化骨架
"""
from __future__ import annotations
import sys
import os
from pathlib import Path

# 定位到项目根目录：fushi
FILE = Path(__file__).resolve()
ROOT = FILE.parents[1]  # fushi
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from detect.third_party.mediapipe_wrapper import MediaPipeHandDetector

# ==================== 配置区 ====================
IMAGE_PATH = r"D:\desk\22.png"          # 直接在这里改成你的图片路径
CANVAS_SIZE = 640                    # 归一化骨架画布边长（像素）
SAVE_RESULT = None # 设为 None 则不保存
# ================================================

# 手部骨架连接关系（MediaPipe 标准）
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def normalize_landmarks(landmarks) -> np.ndarray:
    """腕点平移到原点，并按 2D 最大欧氏距离归一化"""
    pts = np.asarray(landmarks, dtype=np.float32)
    wrist = pts[0].copy()
    pts = pts - wrist
    scale = np.linalg.norm(pts[:, :2], axis=1).max()
    if scale > 1e-6:
        pts = pts / scale
    return pts


def draw_normalized_on_canvas(pts_norm: np.ndarray, canvas_size: int) -> np.ndarray:
    """在白色画布上绘制归一化骨架，腕点位于中心"""
    canvas = np.ones((canvas_size, canvas_size, 3), dtype=np.uint8) * 255
    center = canvas_size // 2
    # 将归一化坐标映射到画布中心，注意 y 轴方向（OpenCV 向下为正，所以-y）
    scale = canvas_size * 0.45  # 让骨架不贴边
    points_pixel = []
    for pt in pts_norm:
        x = int(center + pt[0] * scale)
        y = int(center - pt[1] * scale)      # 翻转 y 轴以匹配屏幕显示习惯
        points_pixel.append((x, y))

    # 绘制连线
    for a, b in HAND_CONNECTIONS:
        cv2.line(canvas, points_pixel[a], points_pixel[b], (255, 128, 0), 2)

    # 绘制关键点
    for i, (x, y) in enumerate(points_pixel):
        if i == 0:
            cv2.circle(canvas, (x, y), 8, (0, 0, 255), -1)  # 腕点红色大点
        else:
            cv2.circle(canvas, (x, y), 4, (0, 200, 0), -1)

    # 绘制原点（腕点位置）十字参考线
    cv2.line(canvas, (center - 30, center), (center + 30, center), (200, 200, 200), 1)
    cv2.line(canvas, (center, center - 30), (center, center + 30), (200, 200, 200), 1)

    # 添加文字说明
    cv2.putText(canvas, "Normalized (wrist=origin)", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    return canvas


def main() -> None:
    image_path = Path(IMAGE_PATH)
    if not image_path.is_file():
        print(f"找不到文件: {image_path}")
        sys.exit(1)

    bgr = cv2.imread(str(image_path))
    if bgr is None:
        print(f"无法读取图像: {image_path}")
        sys.exit(1)

    # 初始化检测器
    detector = MediaPipeHandDetector(
        static_image_mode=True,
        max_num_hands=1,
        model_complexity=0,
        min_detection_confidence=0.25,
        min_tracking_confidence=0.25,
    )
    try:
        result = detector.detect(bgr)
    finally:
        detector.close()

    if not result.detected or result.landmarks is None:
        print("未检测到手，请换一张手部更清晰、占画面更大一些的图片。")
        sys.exit(2)

    # 1. 带骨架的原图
    vis_orig = detector.draw_landmarks(bgr, result)

    # 2. 归一化骨架画布
    pts_norm = normalize_landmarks(result.landmarks)
    canvas_norm = draw_normalized_on_canvas(pts_norm, CANVAS_SIZE)

    # 3. 将两张图高度统一，水平拼接
    h = max(vis_orig.shape[0], canvas_norm.shape[0])
    vis_orig_resized = cv2.resize(vis_orig, (int(vis_orig.shape[1] * h / vis_orig.shape[0]), h))
    canvas_norm_resized = cv2.resize(canvas_norm, (int(canvas_norm.shape[1] * h / canvas_norm.shape[0]), h))
    comparison = np.hstack([vis_orig_resized, canvas_norm_resized])

    # 4. OpenCV 窗口显示
    cv2.imshow("Left: Original Skeleton  |  Right: Normalized Skeleton", comparison)
    print("按任意键关闭窗口，按 ESC 退出。")
    key = cv2.waitKey(0) & 0xFF
    if key == 27:  # ESC
        cv2.destroyAllWindows()

    # 可选保存
    if SAVE_RESULT:
        cv2.imwrite(SAVE_RESULT, comparison)
        print(f"结果已保存为: {SAVE_RESULT}")


if __name__ == "__main__":
    main()