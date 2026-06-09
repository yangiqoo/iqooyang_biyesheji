import cv2
import mediapipe as mp
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# 初始化MediaPipe Hand模型
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

# 手部关键点连接关系（MediaPipe预定义）
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),   # 拇指
    (0, 5), (5, 6), (6, 7), (7, 8),   # 食指
    (0, 9), (9, 10), (10, 11), (11, 12), # 中指
    (0, 13), (13, 14), (14, 15), (15, 16), # 无名指
    (0, 17), (17, 18), (18, 19), (19, 20), # 小指
    (5, 9), (9, 13), (13, 17)          # 掌部连接
]

def detect_hand_landmarks(image_path):
    """检测手部关键点，返回归一化的3D坐标列表"""
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"无法读取图片: {image_path}")
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)
    if not results.multi_hand_landmarks:
        raise ValueError("未检测到手部关键点，请尝试其他图片")
    # 取第一只手
    hand_landmarks = results.multi_hand_landmarks[0]
    points = []
    for lm in hand_landmarks.landmark:
        points.append([lm.x, lm.y, lm.z])  # 保留原始归一化坐标
    return np.array(points)

def plot_3d_hand(points):
    """使用pylab绘制3D手部关键点和连线"""
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')

    # 绘制关键点（散点）
    xs = points[:, 0]
    ys = points[:, 1]
    zs = points[:, 2]
    ax.scatter(xs, ys, zs, c='red', s=50, alpha=0.8)

    # 绘制连接线
    for start, end in HAND_CONNECTIONS:
        ax.plot([xs[start], xs[end]],
                [ys[start], ys[end]],
                [zs[start], zs[end]],
                color='blue', linewidth=2)

    # 设置坐标轴标签和标题
    ax.set_xlabel('X (normalized)')
    ax.set_ylabel('Y (normalized)')
    ax.set_zlabel('Z (depth)')
    ax.set_title('3D Hand Landmarks (MediaPipe)')

    # 调整视角使手部更明显
    ax.view_init(elev=30, azim=-60)

    plt.show()

if __name__ == "__main__":
    # 输入图片路径
    img_path = r"D:\desk\2.png"
    try:
        points = detect_hand_landmarks(img_path)
        print(f"检测到 {len(points)} 个关键点")
        plot_3d_hand(points)
    except Exception as e:
        print(f"错误: {e}")