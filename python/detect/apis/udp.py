


"""










废弃















"""





















from __future__ import annotations
import sys
import os
from pathlib import Path

# 定位到项目根目录：fushi
FILE = Path(__file__).resolve()
ROOT = FILE.parents[2]  # fushi
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


import threading
import socket
import time

import cv2

from detect.utils.rtsp import RTSPReader

#from demo import GestureWorker
from gesture_service import GestureRecognizerService
from detect.utils.GestureVotingFilter import GestureVotingFilter

rtsp_url = "rtsp://admin:haoshitong1@192.168.1.64:554/h265/ch1/main/av_stream"

class GestureWorker:
    def __init__(self, service, cap):
        self.service = service
        self.cap = cap
        self.latest_code = None
        self.running = True

        self.filter = GestureVotingFilter(
            maxlen=32,
            interval=0.5,
            min_count=3
        )

    def start(self):
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        import numpy as np

        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                continue

            frame = cv2.flip(frame, 1)

            result = self.service.process_frame(frame)

            # 🔥 UDP用的 code
            raw_code = result["code"]
            filtered = self.filter.update(raw_code)

            if filtered is not None:
                self.latest_code = filtered

            # 🔥 ====== 以下是你 demo 的显示逻辑 ======
            raw_result = result.get("raw_result", None)
            if raw_result is not None:
                try:
                    frame = self.service.detector.draw_landmarks(frame, raw_result)
                except Exception as e:
                    print(f"[WARN] 绘制骨架失败: {e}")

            cv2.putText(frame, f'Label: {result["label"]}', (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), 2)

            combined = np.hstack((frame, result["processed_frame"]))
            cv2.imshow("Compare", combined)



class UDPServer:
    def __init__(self, worker, port=8080):
        self.worker = worker
        self.port = port
        self.running = True
        self.client_addr = None

    def start(self):
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind(("0.0.0.0", self.port))

        print(f"UDP监听端口: {self.port}")

        last_send_time = 0

        while self.running:
            if self.client_addr is None:
                data, addr = sock.recvfrom(1024)
                print(f"收到触发: {addr}")
                self.client_addr = addr
            else:
                now = time.time()

                if now - last_send_time >= 0.5:
                    code = self.worker.latest_code
                    if code is not None:
                        print(f"发送UDP: {code} to {self.client_addr}")
                        sock.sendto(str(code).encode(), self.client_addr)

                    last_send_time = now

                time.sleep(0.01)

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
    cap = RTSPReader(rtsp_url)

    worker = GestureWorker(service, cap)
    worker.start()

    udp = UDPServer(worker, port=8080)
    try:
        # ========= 所有运行逻辑都放 try 里面 =========
        worker.start()
        udp.start()

        print("系统运行中，按 q 退出")

        while True:
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        # ========= 退出一定会执行的清理代码 =========
        print("\n正在安全关闭程序...")
        worker.running = False
        udp.running = False
        cap.release()
        service.close()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()