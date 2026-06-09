import socket
import numpy as np
import cv2

UDP_PORT = 23208
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", UDP_PORT))

jpeg_data = b""
print("等待摄像头数据...")

while True:
    data, addr = sock.recvfrom(65535)
    jpeg_data += data

    if b'\xff\xd8' in jpeg_data and b'\xff\xd9' in jpeg_data:
        start = jpeg_data.index(b'\xff\xd8')
        end = jpeg_data.index(b'\xff\xd9') + 2
        img_data = jpeg_data[start:end]

        img = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            cv2.imshow("UDP Camera", img)
            cv2.waitKey(1)

        jpeg_data = b""