from __future__ import annotations

import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm


FILE = Path(__file__).resolve()
ROOT = FILE.parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))


@dataclass
class BuildClipsConfig:
    train_segments_csv: Path
    test_segments_csv: Path

    train_landmarks_dir: Path
    test_landmarks_dir: Path

    train_output_dir: Path
    test_output_dir: Path

    train_index_file: Path
    test_index_file: Path

    sequence_length: int
    min_valid_frames: int
    skip_background: bool
    remap_label_to_zero_based: bool

    background_name: str
    background_id: int


def load_yaml_config(config_path: str | Path) -> BuildClipsConfig:
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if cfg is None or not isinstance(cfg, dict):
        raise ValueError(f"YAML 配置文件为空或格式错误: {config_path}")

    outputs_cfg = cfg["outputs"]
    classes_cfg = cfg["classes"]
    clips_cfg = cfg.get("clips", {})
    landmarks_cfg = cfg.get("landmarks", {})

    annotation_dir = Path(outputs_cfg["annotation_dir"])
    cache_dir = Path(outputs_cfg["cache_dir"])

    train_landmarks_dir = Path(
        landmarks_cfg.get("train_output_dir", cache_dir / "landmarks" / "train")
    )
    test_landmarks_dir = Path(
        landmarks_cfg.get("test_output_dir", cache_dir / "landmarks" / "test")
    )

    return BuildClipsConfig(
        train_segments_csv=annotation_dir / "train_segments.csv",
        test_segments_csv=annotation_dir / "test_segments.csv",
        train_landmarks_dir=train_landmarks_dir,
        test_landmarks_dir=test_landmarks_dir,
        train_output_dir=Path(clips_cfg.get("train_output_dir", cache_dir / "clips" / "train")),
        test_output_dir=Path(clips_cfg.get("test_output_dir", cache_dir / "clips" / "test")),
        train_index_file=Path(clips_cfg.get("train_index_file", annotation_dir / "clip_index_train.csv")),
        test_index_file=Path(clips_cfg.get("test_index_file", annotation_dir / "clip_index_test.csv")),
        sequence_length=int(clips_cfg.get("sequence_length", 32)),
        min_valid_frames=int(clips_cfg.get("min_valid_frames", 8)),
        skip_background=bool(clips_cfg.get("skip_background", False)),
        remap_label_to_zero_based=bool(clips_cfg.get("remap_label_to_zero_based", True)),
        background_name=str(classes_cfg["background_name"]),
        background_id=int(classes_cfg["background_id"]),
    )


def load_segments(segments_csv: Path) -> pd.DataFrame:
    if not segments_csv.exists():
        raise FileNotFoundError(f"找不到 segments csv: {segments_csv}")

    df = pd.read_csv(segments_csv, encoding="utf-8-sig")
    required_cols = {
        "video",
        "label_name",
        "label_id",
        "start_frame",
        "end_frame",
        "num_frames",
        "split",
    }
    if not required_cols.issubset(set(df.columns)):
        raise ValueError(f"{segments_csv} 缺少必要列: {required_cols}")

    return df


def load_landmark_pkl(pkl_path: Path) -> Dict:
    if not pkl_path.exists():
        raise FileNotFoundError(f"找不到关键点 pkl: {pkl_path}")

    with pkl_path.open("rb") as f:
        data = pickle.load(f)

    if "frames" not in data:
        raise ValueError(f"关键点 pkl 结构错误，缺少 frames: {pkl_path}")

    return data


def build_frame_dict(video_data: Dict) -> Dict[int, Dict]:
    """
    把 frames 列表转成 frame_idx -> frame_record 字典，便于按帧号查找。
    """
    frame_dict: Dict[int, Dict] = {}
    for item in video_data["frames"]:
        frame_idx = int(item["frame_idx"])
        frame_dict[frame_idx] = item
    return frame_dict


def landmarks_to_vector(landmarks: List[List[float]]) -> np.ndarray:
    """
    21 个点，每个点 [x, y, z] -> shape (63,)
    """
    arr = np.asarray(landmarks, dtype=np.float32)
    if arr.shape != (21, 3):
        raise ValueError(f"单帧 landmarks 形状异常，应为 (21,3)，实际为 {arr.shape}")
    return arr.reshape(-1)


def normalize_landmark_vector(vec: np.ndarray) -> np.ndarray:
    """
    对单帧 63 维向量做一个轻量归一化：
    1. 以 wrist(第0点)为原点
    2. 用手的整体尺度做缩放

    输入:
        vec: shape (63,)
    输出:
        shape (63,)
    """
    pts = vec.reshape(21, 3).copy()

    wrist = pts[0].copy()
    pts = pts - wrist

    scale = np.linalg.norm(pts[:, :2], axis=1).max()
    if scale > 1e-6:
        pts = pts / scale

    return pts.reshape(-1).astype(np.float32)


def collect_segment_frames(
    frame_dict: Dict[int, Dict],
    start_frame: int,
    end_frame: int,
) -> Tuple[List[int], List[np.ndarray]]:
    """
    在一个动作段内，收集有效关键点帧。

    只保留：
    - 存在于 pkl 中
    - detected=True
    - landmarks 非空
    """
    valid_frame_indices: List[int] = []
    valid_vectors: List[np.ndarray] = []

    for frame_idx in range(start_frame, end_frame + 1):
        item = frame_dict.get(frame_idx)
        if item is None:
            continue
        if not bool(item.get("detected", False)):
            continue
        landmarks = item.get("landmarks", None)
        if landmarks is None:
            continue

        vec = landmarks_to_vector(landmarks)
        vec = normalize_landmark_vector(vec)

        valid_frame_indices.append(frame_idx)
        valid_vectors.append(vec)

    return valid_frame_indices, valid_vectors


def resample_sequence(
    vectors: List[np.ndarray],
    target_len: int,
) -> np.ndarray:
    """
    把变长序列重采样到固定长度。
    使用等间隔索引采样。

    输入:
        vectors: List[(63,)]
    输出:
        ndarray: (target_len, 63)
    """
    if len(vectors) == 0:
        raise ValueError("空序列不能重采样")

    arr = np.stack(vectors, axis=0)  # (T, 63)
    src_len = arr.shape[0]

    if src_len == target_len:
        return arr.astype(np.float32)

    if src_len == 1:
        return np.repeat(arr, target_len, axis=0).astype(np.float32)

    indices = np.linspace(0, src_len - 1, num=target_len)
    indices = np.round(indices).astype(int)
    indices = np.clip(indices, 0, src_len - 1)

    sampled = arr[indices]
    return sampled.astype(np.float32)


def convert_label_id(label_id: int, zero_based: bool) -> int:
    """
    原始数据集标签是 1~14。
    如果 zero_based=True，则映射成 0~13。
    """
    return label_id - 1 if zero_based else label_id


def save_clip_pkl(obj: Dict, save_path: Path) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with save_path.open("wb") as f:
        pickle.dump(obj, f)


def process_split(
    split_name: str,
    segments_csv: Path,
    landmarks_dir: Path,
    output_dir: Path,
    index_file: Path,
    sequence_length: int,
    min_valid_frames: int,
    skip_background: bool,
    remap_label_to_zero_based: bool,
    background_name: str,
    background_id: int,
) -> None:
    segments_df = load_segments(segments_csv)
    output_dir.mkdir(parents=True, exist_ok=True)
    index_file.parent.mkdir(parents=True, exist_ok=True)

    records: List[Dict] = []
    missing_pkl = 0
    skipped_too_short = 0
    skipped_background = 0
    processed = 0

    grouped = segments_df.groupby("video")

    for video_name, video_segments in tqdm(grouped, desc=f"Build clips {split_name}"):
        pkl_path = landmarks_dir / f"{video_name}.pkl"
        if not pkl_path.exists():
            missing_pkl += len(video_segments)
            continue

        video_data = load_landmark_pkl(pkl_path)
        frame_dict = build_frame_dict(video_data)

        for seg_idx, row in video_segments.reset_index(drop=True).iterrows():
            label_name = str(row["label_name"])
            label_id = int(row["label_id"])

            if skip_background and (
                label_name == background_name or label_id == background_id
            ):
                skipped_background += 1
                continue

            start_frame = int(row["start_frame"])
            end_frame = int(row["end_frame"])
            num_frames = int(row["num_frames"])

            valid_frame_indices, valid_vectors = collect_segment_frames(
                frame_dict=frame_dict,
                start_frame=start_frame,
                end_frame=end_frame,
            )

            if len(valid_vectors) < min_valid_frames:
                skipped_too_short += 1
                continue

            seq = resample_sequence(valid_vectors, target_len=sequence_length)

            train_label = convert_label_id(label_id, remap_label_to_zero_based)

            clip_name = f"{video_name}_s{start_frame}_e{end_frame}_l{label_id}.pkl"
            clip_path = output_dir / clip_name

            clip_obj = {
                "video": video_name,
                "split": split_name,
                "label_name": label_name,
                "label_id_raw": label_id,
                "label_id_train": train_label,
                "start_frame": start_frame,
                "end_frame": end_frame,
                "num_frames_raw": num_frames,
                "valid_frame_count": len(valid_vectors),
                "valid_frame_indices": valid_frame_indices,
                "sequence_length": sequence_length,
                "feature_dim": int(seq.shape[1]),
                "sequence": seq,  # shape: (sequence_length, 63)
            }
            save_clip_pkl(clip_obj, clip_path)

            records.append(
                {
                    "clip_path": str(clip_path),
                    "video": video_name,
                    "split": split_name,
                    "label_name": label_name,
                    "label_id_raw": label_id,
                    "label_id_train": train_label,
                    "start_frame": start_frame,
                    "end_frame": end_frame,
                    "num_frames_raw": num_frames,
                    "valid_frame_count": len(valid_vectors),
                    "sequence_length": sequence_length,
                    "feature_dim": int(seq.shape[1]),
                }
            )
            processed += 1

    index_df = pd.DataFrame(records)
    index_df.to_csv(index_file, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 80)
    print(f"[SUMMARY] {split_name}")
    print("=" * 80)
    print(f"成功构建样本数: {processed}")
    print(f"缺失关键点 pkl 的片段数: {missing_pkl}")
    print(f"因有效帧过少跳过: {skipped_too_short}")
    print(f"因背景类跳过: {skipped_background}")
    print(f"索引文件已保存: {index_file}")

    if not index_df.empty:
        print("\n类别分布:")
        stat = (
            index_df.groupby(["label_id_train", "label_name"])
            .size()
            .reset_index(name="count")
            .sort_values(by="label_id_train")
        )
        print(stat.to_string(index=False))


def main(config_path: str | Path) -> None:
    cfg = load_yaml_config(config_path)

    process_split(
        split_name="train",
        segments_csv=cfg.train_segments_csv,
        landmarks_dir=cfg.train_landmarks_dir,
        output_dir=cfg.train_output_dir,
        index_file=cfg.train_index_file,
        sequence_length=cfg.sequence_length,
        min_valid_frames=cfg.min_valid_frames,
        skip_background=cfg.skip_background,
        remap_label_to_zero_based=cfg.remap_label_to_zero_based,
        background_name=cfg.background_name,
        background_id=cfg.background_id,
    )

    process_split(
        split_name="test",
        segments_csv=cfg.test_segments_csv,
        landmarks_dir=cfg.test_landmarks_dir,
        output_dir=cfg.test_output_dir,
        index_file=cfg.test_index_file,
        sequence_length=cfg.sequence_length,
        min_valid_frames=cfg.min_valid_frames,
        skip_background=cfg.skip_background,
        remap_label_to_zero_based=cfg.remap_label_to_zero_based,
        background_name=cfg.background_name,
        background_id=cfg.background_id,
    )

    print("[INFO] build_clips 全部完成。")


if __name__ == "__main__":
    default_config = ROOT / "detect" / "config" / "data.yaml"
    cfg_path = Path(sys.argv[1]) if len(sys.argv) > 1 else default_config
    main(cfg_path)