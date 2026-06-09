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


import multiprocessing as mp
import cv2

from detect.apis.gesture_service import GestureRecognizerService
from detect.utils.rtsp import RTSPReader

import socket
import time
from collections import deque, Counter


def vision_process(stop_event, queue, rtsp_url):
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
    #cap = cv2.VideoCapture(0)
    print("[Vision] 启动")

    while not stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            continue

        result = service.process_frame(frame)
        raw_result = result.get("raw_result", None)
        frame = service.detector.draw_landmarks(result.get("processed_frame"), raw_result)
        code = result["code"]

        # 🔥 放入队列（包含0）
        if not queue.full():
            queue.put(code)

        # （可选）显示
        cv2.imshow("Vision", frame)
        #cv2.imshow("Heatmap", result.get("hot_map"))
        if cv2.waitKey(1) & 0xFF == ord('q'):
            stop_event.set()
            break

dict = {
    0: 0,
    1: 'e',
    2: 'e',
    3: 'a',
    4: 'b',
    5:0,
    6:0,
    7:0,
    8:0,
    9:0,
    10:'a',
    11:'b',
    12:'c',
    13:'d',
}

def udp_process( stop_event,queue, port=8080,):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", port))

    print("[UDP] 等待触发")

    buffer = deque(maxlen=32)
    client_addr = None

    # 等待触发
    data, addr = sock.recvfrom(1024)
    print(f"[UDP] 收到触发: {addr}")
    client_addr = addr

    while not stop_event.is_set():
        # 🔥 不断取队列里的数据
        while not queue.empty():
            code = queue.get()
            buffer.append(code)

        # 每0.5s统计一次
        time.sleep(0.25)

        valid = [c for c in buffer if c != 0]
        if not valid:
            continue

        counter = Counter(valid)
        max_count = max(counter.values())
        candidates = [k for k, v in counter.items() if v == max_count]

        # 最新优先
        for c in reversed(valid):
            if c in candidates:
                result = c
                break
        
        result = dict.get(result, 0)
        if result != 0:
            print(f"[UDP SEND] {result}")
            sock.sendto(str(result).encode(), client_addr)
        
if __name__ == "__main__":

    rtsp_url = "rtsp://admin:haoshitong1@192.168.1.64:554/h265/ch1/main/av_stream"
    mp.set_start_method("spawn")  # Windows必须

    queue = mp.Queue(maxsize=100)
    stop_event = mp.Event()
    p1 = mp.Process(target=vision_process, args=(stop_event,queue, rtsp_url ))
    p2 = mp.Process(target=udp_process, args=( stop_event,queue, 8080))

    p1.start()
    p2.start()

    try:
        p1.join()
        p2.join()
    except KeyboardInterrupt:
        print("[Main] 强制退出")
        stop_event.set()
        p1.terminate()
        p2.terminate()