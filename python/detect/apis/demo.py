"""










测试用















"""














from __future__ import annotations

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
from pathlib import Path

FILE = Path(__file__).resolve()
ROOT = FILE.parents[2]   # 项目根目录 fushi
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))


import cv2
import mediapipe as mp
import numpy as np
from gesture_service import GestureRecognizerService
from detect.utils.rtsp import RTSPReader

"""
              _oo0oo_
             o8888888o
             88" . "88
             (| -_- |)
              0\ = /0
           ___/`---'\___
         .' \\|//|// \\ .'
        /  \\||| : |||//  \
       / _||||| -:- |||||- \
       | | \\\\ - //  | |
       | \_|  ''\---/''  |_/ |
       \  .-\__  `-`  __/-.  /
    ___`. .'  /--.--\  `. .'___
 ."" '<  `.___\_<|>_/___.' _> '"".
 | | :  `- \`. ;`\ _ /`;.`/ - `: | |
 \ \  `-.   `_ __\ /__ _.'  .-'  / /
  =====`-.____`.____\_____.'____.-'=====
               `=--='
"""

def main():
    service = GestureRecognizerService(
        weight_path=r"D:\desk\毕业设计\fushi\runs\train_lstm\best_model.pt",
        input_size=63,
        hidden_size=128,
        num_layers=2,
        num_classes=14,
        dropout=0.3,
        bidirectional=True,
        window_seconds=2.0,
        target_len=32,
        min_real_frames=8,
        stable_count_threshold=3,
        show_threshold=0.70,
        device=None,  # 自动 cuda/cpu
    )

    mp_drawing = mp.solutions.drawing_utils
    mp_hands = mp.solutions.hands

    
    rtsp_url = "rtsp://admin:haoshitong1@192.168.1.64:554/h265/ch1/main/av_stream"

    cap = cv2.VideoCapture(0)  # 0 = 默认笔记本/USB摄像头
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # 最小化延迟

    #cap = RTSPReader(rtsp_url)

    # ===================== 【窗口大小配置】修改这里数字即可 =====================
    MAX_DISPLAY_WIDTH = 1280  # 窗口最大宽度（数字越小窗口越小，推荐 1000~1400）
    # =========================================================================

    print("按 q 退出")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue
            
            frame = cv2.flip(frame, 1)  # 镜像显示

            result = service.process_frame(frame)

           
            raw_result = result.get("raw_result", None)
            if raw_result is not None:
                try:
                    frame = service.detector.draw_landmarks(frame, raw_result)
                except Exception as e:
                    print(f"[WARN] 绘制骨架失败: {e}")

            # 只在非 D0X 且稳定时打印
            if result["display"]:
                print(
                    f'Gesture code={result["code"]}, '
                    f'label={result["label"]}, '
                    f'prob={result["prob"]:.3f}, '
                    f'frames={result["real_frames_in_window"]}'
                )

            # 画状态信息
            cv2.putText(
                frame,
                f'Label: {result["label"]}',
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f'Prob: {result["prob"]:.2f}',
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f'FramesInWindow: {result["real_frames_in_window"]}',
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f'Stable: {result["stable"]}',
                (20, 160),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 200, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f'Enhanced: {result["enhanced"]}',
                (20, 200),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 200, 255),
                2,
                cv2.LINE_AA,
            )

            # 水平拼接原图+处理后图
            combined = np.hstack((frame, result["processed_frame"]))

            # ===================== 核心：等比例缩放图像，控制窗口大小 =====================
            h, w = combined.shape[:2]
            scale = MAX_DISPLAY_WIDTH / w  # 计算缩放比例
            new_w = int(w * scale)
            new_h = int(h * scale)
            combined_resized = cv2.resize(combined, (new_w, new_h))  # 缩放

            # 显示缩放后的图像（窗口大小可控）
            cv2.imshow("Compare", combined_resized)
            # =========================================================================

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

    finally:
        service.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()