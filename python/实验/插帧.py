import cv2
import mediapipe as mp
import numpy as np
import matplotlib.pyplot as plt

from mpl_toolkits.mplot3d import Axes3D


# =========================================================
# MediaPipe
# =========================================================
mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.5
)


# =========================================================
# hand connections
# =========================================================
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20)
]


# =========================================================
# 提取关键点
# =========================================================
def extract_landmarks(img_bgr):

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    result = hands.process(img_rgb)

    if result.multi_hand_landmarks is None:
        return None

    lm = result.multi_hand_landmarks[0]

    pts = []

    for p in lm.landmark:
        pts.append([p.x, p.y, p.z])

    pts = np.array(pts, dtype=np.float32)

    return normalize_landmarks(pts)


# =========================================================
# 归一化
# =========================================================
def normalize_landmarks(pts):

    wrist = pts[0].copy()

    pts = pts - wrist

    scale = np.linalg.norm(pts[:, :2], axis=1).max()

    if scale > 1e-6:
        pts = pts / scale

    return pts


# =========================================================
# 线性插值
# =========================================================
def interpolate_landmarks(a, b, alpha=0.5):

    return (1 - alpha) * a + alpha * b


# =========================================================
# 绘制3D骨架
# =========================================================
def draw_hand_3d(ax, pts, title=""):

    xs = pts[:, 0]
    ys = pts[:, 1]
    zs = pts[:, 2]

    ax.scatter(xs, ys, zs)

    for i, j in HAND_CONNECTIONS:

        ax.plot(
            [xs[i], xs[j]],
            [ys[i], ys[j]],
            [zs[i], zs[j]]
        )

    ax.set_title(title)

    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_zlim(-1, 1)

    ax.view_init(
        elev=90,
        azim=-90
    )


# =========================================================
# 读取图片
# =========================================================
img1 = cv2.imread(r"D:\desk\00.png")
img2 = cv2.imread(r"D:\desk\22.png")

lm1 = extract_landmarks(img1)
lm2 = extract_landmarks(img2)

if lm1 is None or lm2 is None:
    raise ValueError("有图片未检测到手")

# =========================================================
# 插值
# =========================================================
lm_mid = interpolate_landmarks(lm1, lm2, alpha=0.5)

# =========================================================
# 显示图片
# =========================================================
fig = plt.figure(figsize=(15, 8))

# 原图
ax1 = fig.add_subplot(2, 3, 1)
ax1.imshow(cv2.cvtColor(img1, cv2.COLOR_BGR2RGB))
ax1.set_title("Frame 1")
ax1.axis("off")

ax2 = fig.add_subplot(2, 3, 2)
blank = np.zeros_like(img1)
ax2.imshow(blank)
ax2.set_title("Interpolated")
ax2.axis("off")

ax3 = fig.add_subplot(2, 3, 3)
ax3.imshow(cv2.cvtColor(img2, cv2.COLOR_BGR2RGB))
ax3.set_title("Frame 2")
ax3.axis("off")

# 3D骨架
ax4 = fig.add_subplot(2, 3, 4, projection='3d')
draw_hand_3d(ax4, lm1, "Frame 1")

ax5 = fig.add_subplot(2, 3, 5, projection='3d')
draw_hand_3d(ax5, lm_mid, "Interpolated")

ax6 = fig.add_subplot(2, 3, 6, projection='3d')
draw_hand_3d(ax6, lm2, "Frame 2")

plt.tight_layout()
plt.show()