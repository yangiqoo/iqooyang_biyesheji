import av
import threading

class RTSPReader:
    def __init__(self, url):
        self.url = url
        self.container = av.open(
            url,
            options={
                "rtsp_transport": "udp",
                "fflags": "nobuffer",
                "flags": "low_delay",
                "max_delay": "0",
                "reorder_queue_size": "0",
            }
        )
        self.stream = self.container.streams.video[0]
        self.frame = None
        self.running = True

        threading.Thread(target=self.update, daemon=True).start()

    def update(self):
        while self.running:
            try:
                for packet in self.container.demux(self.stream):
                    if not self.running:
                        break

                    for frame in packet.decode():
                        self.frame = frame.to_ndarray(format="bgr24")

            except Exception as e:
                print(f"[RTSP ERROR] {e}，尝试重连...")

                try:
                    self.container.close()
                except:
                    pass

                import time
                time.sleep(1)

                self.container = av.open(
                    self.url,
                    options={
                        "rtsp_transport": "udp",
                        "fflags": "nobuffer",
                        "flags": "low_delay",
                        "max_delay": "0",
                        "reorder_queue_size": "0",
                    }
                )
                self.stream = self.container.streams.video[0]

    def read(self):
        if self.frame is None:
            return False, None
        return True, self.frame
    def release(self):
        self.running = False
        try:
            self.container.close()
        except:
            pass

"""

python setup.py build --ffmpeg-dir=D:/study_tool/FFmpeg
python setup.py install



"""