"""



投票器，选择发什么东西出去

"""

from collections import deque, Counter
import time

class GestureVotingFilter:
    def __init__(self, maxlen=32, interval=0.5):
        self.buffer = deque(maxlen=maxlen)
        self.interval = interval
        self.last_time = time.time()

    def update(self, code):
        # ✔ 滑动窗口
        self.buffer.append(code)

        # ✔ 控制0.5秒输出一次
        now = time.time()
        if now - self.last_time < self.interval:
            return None

        self.last_time = now

        # ✔ 忽略0
        valid = [c for c in self.buffer if c != 0]
        if not valid:
            return None

        counter = Counter(valid)
        max_count = max(counter.values())

        # ✔ 找最多的
        candidates = [k for k, v in counter.items() if v == max_count]

        # ✔ 最新优先（关键）
        for c in reversed(valid):
            if c in candidates:
                return c