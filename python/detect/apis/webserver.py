



"""










废弃















"""















from __future__ import annotations

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
from pathlib import Path
from typing import Optional

FILE = Path(__file__).resolve()
ROOT = FILE.parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect, Form
from fastapi.responses import JSONResponse

from detect.apis.gesture_service import GestureRecognizerService

app = FastAPI(title="Gesture Recognition Backend", version="1.0.0")

WEIGHT_PATH = r"D:\study_tool\pycharm\project\fushi\runs\train_lstm\best_model.pt"


def decode_image_bytes(image_bytes: bytes) -> np.ndarray:
    """
    bytes -> BGR ndarray
    """
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("图片解码失败")
    return frame


def build_service() -> GestureRecognizerService:#每个连续流单独一个 service,这样时间窗状态不会串流。

    return GestureRecognizerService(
        weight_path=WEIGHT_PATH,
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
        device=None,
    )


@app.get("/health")
def health():
    return {"ok": True, "port": 23208}


@app.post("/gesture/frame")
async def predict_single_frame(file: UploadFile = File(...)):
    """
    单帧图片识别
    用法：
      form-data 上传 file=xxx.jpg/png

    注意：
      由于当前是时序模型，单张图片一般只能更新一次状态，
      真正稳定识别更推荐走 websocket 连续送帧。
    """
    try:
        image_bytes = await file.read()
        frame = decode_image_bytes(image_bytes)

        service = build_service()
        try:
            result = service.process_frame(frame)
        finally:
            service.close()

        return JSONResponse(
            {
                "code": result["code"],
                "label": result["label"],
                "prob": result["prob"],
                "detected": result["detected"],
                "stable": result["stable"],
                "display": result["display"],
                "real_frames_in_window": result["real_frames_in_window"],
            }
        )
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)


@app.post("/gesture/frame_bytes")
async def predict_single_frame_bytes(image_bytes: bytes = File(...)):
    """
    兼容某些客户端直接传 bytes 字段
    """
    try:
        frame = decode_image_bytes(image_bytes)

        service = build_service()
        try:
            result = service.process_frame(frame)
        finally:
            service.close()

        return JSONResponse(
            {
                "code": result["code"],
                "label": result["label"],
                "prob": result["prob"],
                "detected": result["detected"],
                "stable": result["stable"],
                "display": result["display"],
                "real_frames_in_window": result["real_frames_in_window"],
            }
        )
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)


@app.post("/gesture/rtsp_once")
async def predict_from_rtsp_once(rtsp_url: str = Form(...)):
    """
    服务端主动拉一次 RTSP / 视频流，取一帧做识别。
    这个接口更像调试接口，不适合高频调用。
    """
    cap = cv2.VideoCapture(rtsp_url)
    if not cap.isOpened():
        return JSONResponse({"error": f"无法打开流: {rtsp_url}"}, status_code=400)

    try:
        ret, frame = cap.read()
        if not ret or frame is None:
            return JSONResponse({"error": "读取流帧失败"}, status_code=400)

        service = build_service()
        try:
            result = service.process_frame(frame)
        finally:
            service.close()

        return JSONResponse(
            {
                "code": result["code"],
                "label": result["label"],
                "prob": result["prob"],
                "detected": result["detected"],
                "stable": result["stable"],
                "display": result["display"],
                "real_frames_in_window": result["real_frames_in_window"],
            }
        )
    finally:
        cap.release()


@app.websocket("/ws/gesture")
async def websocket_gesture(ws: WebSocket):
    """
    连续视频流识别接口（推荐）
    每个 websocket 连接都有自己独立的时间窗状态。

    客户端发送：
      - 二进制 jpeg/png 图片 bytes
      或
      - 文本消息 "reset"

    服务端返回：
      {
        "code": 0~13,
        "label": "...",
        "prob": 0.xx,
        "detected": true/false,
        "stable": true/false,
        "display": true/false,
        "real_frames_in_window": N
      }
    """
    await ws.accept()
    service = build_service()

    try:
        while True:
            message = await ws.receive()

            if "text" in message and message["text"] is not None:
                text = message["text"].strip().lower()

                if text == "reset":
                    service.reset()
                    await ws.send_json({"ok": True, "msg": "state reset"})
                    continue

                await ws.send_json({"error": f"不支持的文本消息: {text}"})
                continue

            if "bytes" in message and message["bytes"] is not None:
                try:
                    frame = decode_image_bytes(message["bytes"])
                    result = service.process_frame(frame)

                    await ws.send_json(
                        {
                            "code": result["code"],
                            "label": result["label"],
                            "prob": result["prob"],
                            "detected": result["detected"],
                            "stable": result["stable"],
                            "display": result["display"],
                            "real_frames_in_window": result["real_frames_in_window"],
                        }
                    )
                except Exception as e:
                    await ws.send_json({"error": str(e)})
                continue

            await ws.send_json({"error": "收到空消息或不支持的消息类型"})
    except WebSocketDisconnect:
        pass
    finally:
        service.close()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "detect.apis.server:app",
        host="127.0.0.1",
        port=23208,
        reload=False,
    )