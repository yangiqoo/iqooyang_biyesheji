from datetime import datetime
import time

while True:
    # %f 是6位微秒，[:-4] 截取保留小数点后2位
    time_str = datetime.now().strftime("%H:%M:%S.%f")[:-4]
    print(f"\r系统当前时间：{time_str}", end="", flush=True)
    time.sleep(0.05)