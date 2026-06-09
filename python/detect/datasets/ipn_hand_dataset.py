from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

import random
class IPNHandDataset(Dataset):
    """
    读取 build_clips.py 生成的 clip 索引文件。
    每个样本对应一个 clip pkl，内部包含:
        - sequence: (T, 63)
        - label_id_train
    """

    def __init__(self, index_file: str | Path):
        self.index_file = Path(index_file)
        if not self.index_file.exists():
            raise FileNotFoundError(f"索引文件不存在: {self.index_file}")

        self.df = pd.read_csv(self.index_file, encoding="utf-8-sig")
        if len(self.df) == 0:
            raise ValueError(f"索引文件为空: {self.index_file}")

        required_cols = {"clip_path", "label_id_train"}
        if not required_cols.issubset(set(self.df.columns)):
            raise ValueError(f"{self.index_file} 缺少必要列: {required_cols}")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        clip_path = Path(row["clip_path"])

        with clip_path.open("rb") as f:
            data = pickle.load(f)

        sequence = data["sequence"]  # (T, 63)
        label = int(data["label_id_train"])

        sequence = np.asarray(sequence, dtype=np.float32)
        if random.random() < 0.5:
            sequence[:, 0::3] *= -1   # x坐标翻转
        return {
            "x": torch.from_numpy(sequence),   # shape: (T, 63)
            "y": torch.tensor(label, dtype=torch.long),
            "video": data.get("video", ""),
            "label_name": data.get("label_name", ""),
        }