import cv2
import numpy as np

def adjust_gamma(image, gamma=0.6):
    invGamma = 1.0 / gamma
    table = np.array([(i / 255.0) ** invGamma * 255
                      for i in np.arange(256)]).astype("uint8")
    return cv2.LUT(image, table)

def preprocess_frame(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness = np.mean(gray)

    if brightness < 60:
        frame = adjust_gamma(frame, gamma=0.6)

    return frame



class GestureLowLightEnhancer:

    def __init__(
        self,
        enable_clahe=True,
        enable_denoise=True,
    ):

        self.enable_clahe = enable_clahe
        self.enable_denoise = enable_denoise

        self.clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

    def auto_gamma(self, mean_v):
        """
        根据亮度自动调整 Gamma
        """

        gamma = 1.0 + (80.0 - mean_v) / 80.0
        gamma = np.clip(gamma, 0.6, 2.2)

        return gamma

    def enhance(self, frame_bgr):

        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

        h = hsv[:, :, 0]
        s = hsv[:, :, 1]
        v = hsv[:, :, 2].astype(np.float32)

        # =========================
        # 1. 自动 Gamma
        # =========================

        mean_v = np.mean(v)

        gamma = self.auto_gamma(mean_v)

        v = ((v / 255.0) ** (1.0 / gamma)) * 255.0

        v = np.clip(v, 0, 255).astype(np.uint8)

        # =========================
        # 2. CLAHE
        # =========================

        if self.enable_clahe:
            v = self.clahe.apply(v)

        # =========================
        # 3. 边缘保护增强
        # =========================

        edge_x = cv2.Sobel(v, cv2.CV_32F, 1, 0, ksize=3)
        edge_y = cv2.Sobel(v, cv2.CV_32F, 0, 1, ksize=3)

        edge = np.sqrt(edge_x ** 2 + edge_y ** 2)

        edge = edge / (edge.max() + 1e-6)

        edge_gain = 0.7 + 0.3 * edge

        v = v.astype(np.float32) * edge_gain

        v = np.clip(v, 0, 255).astype(np.uint8)

        # =========================
        # 4. 重建图像
        # =========================

        hsv[:, :, 2] = v

        out = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        # =========================
        # 5. 轻量降噪
        # =========================

        if self.enable_denoise:
            out = cv2.bilateralFilter(out, 5, 30, 30)

        return out