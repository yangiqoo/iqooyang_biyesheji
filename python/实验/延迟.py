import cv2
import av
import multiprocessing as mp
import time

RTSP_URL = "rtsp://admin:haoshitong1@192.168.1.64:554/h265/ch1/main/av_stream"


def format_time(ts):
    local = time.localtime(ts)
    return time.strftime("%H:%M:%S", local) + f".{int((ts % 1)*100):02d}"


FONT_SCALE = 3
THICKNESS = 3


# ==============================
# OpenCV
# ==============================
def opencv_process(rtsp_url):
    cap = cv2.VideoCapture(rtsp_url)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    cv2.namedWindow("OpenCV", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("OpenCV", 720, 480)

    print("[OpenCV] started")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        ts = time.time()
        ts_str = format_time(ts)

        h, w = frame.shape[:2]

        # 🔥 根据放大后的字体重新计算位置
        (text_w, text_h), _ = cv2.getTextSize(ts_str, cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, THICKNESS)
        x = w - text_w - 20
        y = text_h + 10

        cv2.putText(frame, "OpenCV", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        cv2.putText(frame, ts_str, (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, (255, 255, 0), THICKNESS)

        cv2.imshow("OpenCV", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# ==============================
# PyAV
# ==============================
def pyav_process(rtsp_url):
    container = av.open(
        rtsp_url,
        options={
            "rtsp_transport": "udp",
            "fflags": "nobuffer",
            "flags": "low_delay",
            "max_delay": "0",
            "reorder_queue_size": "0",
        }
    )

    stream = container.streams.video[0]

    cv2.namedWindow("PyAV", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("PyAV", 720, 480)

    print("[PyAV] started")

    for packet in container.demux(stream):
        for frame in packet.decode():
            img = frame.to_ndarray(format="bgr24")

            ts = time.time()
            ts_str = format_time(ts)

            h, w = img.shape[:2]

            (text_w, text_h), _ = cv2.getTextSize(ts_str, cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, THICKNESS)
            x = w - text_w - 20
            y = text_h + 10

            cv2.putText(img, "PyAV", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.putText(img, ts_str, (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, (255, 255, 0), THICKNESS)

            cv2.imshow("PyAV", img)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                container.close()
                cv2.destroyAllWindows()
                return


# ==============================
if __name__ == "__main__":
    mp.set_start_method("spawn")

    p1 = mp.Process(target=opencv_process, args=(RTSP_URL,))
    p2 = mp.Process(target=pyav_process, args=(RTSP_URL,))

    p1.start()
    p2.start()

    p1.join()
    p2.join()