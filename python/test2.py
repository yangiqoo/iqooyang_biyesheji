"""import cv2
import mediapipe as mp
# ======================
# 导入上面复制的 RTSPStream 类
# ======================
from detect.utils.rtsp import RTSPStream  # 或者直接把类粘在这

# ======================
# 你的原有配置
# ======================
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

# ======================
# ✅ 【关键】启动低延迟RTSP（对标Happytime）
# 子码流sub + 640x480 = 超低延迟
# ======================
rtsp_url = "rtsp://admin:haoshitong1@192.168.1.64:554/h265/ch1/sub/av_stream"
cap = RTSPStream(rtsp_url, width=640, height=480)  # 直接替换原来的cap

print("✅ RTSP低延迟流已启动（Happytime模式）")
print("按 q 退出")

# ======================
# 你原有的识别逻辑 【完全不用改！】
# ======================
with mp_hands.Hands(
    model_complexity=0,  # 最快模式
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as hands:
    while True:
        # 1. 获取最新帧（超低延迟）
        ret, frame = cap.read()
        if not ret:
            continue

        # --------------------------
        # 你的光照增强（IAT）
        # --------------------------
        # frame = 光照增强函数(frame)

        # --------------------------
        # 你的MediaPipe手势识别
        # --------------------------
        # 绘制关键点
        

        # 显示画面
        cv2.imshow("Gesture Control", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()"""


from PIL import Image
print(Image)

import lzma
print("lzma ok")