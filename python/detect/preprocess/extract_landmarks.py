from __future__ import annotations

import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set

import cv2
import pandas as pd
import yaml
from tqdm import tqdm

FILE = Path(__file__).resolve()
ROOT = FILE.parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from detect.third_party.mediapipe_wrapper import MediaPipeHandDetector


@dataclass
class ExtractConfig:
    train_video_dir: Path
    test_video_dir: Path
    train_segments_csv: Path
    test_segments_csv: Path
    train_output_dir: Path
    test_output_dir: Path
    visualize_dir: Path

    max_num_hands: int
    model_complexity: int
    min_detection_confidence: float
    min_tracking_confidence: float

    segment_buffer: int
    frame_step: int
    save_visualization: bool
    max_videos_per_split: int


def load_yaml_config(config_path: str | Path) -> ExtractConfig:
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if cfg is None or not isinstance(cfg, dict):
        raise ValueError(f"YAML 配置文件为空或格式错误: {config_path}")

    videos_cfg = cfg["videos"]
    outputs_cfg = cfg["outputs"]
    landmarks_cfg = cfg.get("landmarks", {})

    annotation_dir = Path(outputs_cfg["annotation_dir"])
    cache_dir = Path(outputs_cfg["cache_dir"])

    return ExtractConfig(
        train_video_dir=Path(videos_cfg["train_dir"]),
        test_video_dir=Path(videos_cfg["test_dir"]),
        train_segments_csv=annotation_dir / "train_segments.csv",
        test_segments_csv=annotation_dir / "test_segments.csv",
        train_output_dir=Path(landmarks_cfg.get("train_output_dir", cache_dir / "landmarks" / "train")),
        test_output_dir=Path(landmarks_cfg.get("test_output_dir", cache_dir / "landmarks" / "test")),
        visualize_dir=Path(landmarks_cfg.get("visualize_dir", cache_dir / "visualize")),
        max_num_hands=int(landmarks_cfg.get("max_num_hands", 1)),
        model_complexity=int(landmarks_cfg.get("model_complexity", 0)),
        min_detection_confidence=float(landmarks_cfg.get("min_detection_confidence", 0.5)),
        min_tracking_confidence=float(landmarks_cfg.get("min_tracking_confidence", 0.5)),
        segment_buffer=int(landmarks_cfg.get("segment_buffer", 5)),
        frame_step=max(1, int(landmarks_cfg.get("frame_step", 2))),
        save_visualization=bool(landmarks_cfg.get("save_visualization", False)),
        max_videos_per_split=int(landmarks_cfg.get("max_videos_per_split", 0)),
    )


def build_video_candidates(segments_csv: Path, max_videos: int = 0) -> List[str]:
    """
    从分段标注 CSV 中提取唯一视频名。
    """
    if not segments_csv.exists():
        raise FileNotFoundError(f"找不到标注 CSV: {segments_csv}")

    df = pd.read_csv(segments_csv, encoding="utf-8-sig")
    videos = sorted(df["video"].dropna().astype(str).unique().tolist())

    if max_videos > 0:
        videos = videos[:max_videos]

    return videos


def load_segments(segments_csv: Path) -> pd.DataFrame:
    """
    读取 train/test segments.csv。
    """
    if not segments_csv.exists():
        raise FileNotFoundError(f"找不到分段标注文件: {segments_csv}")

    df = pd.read_csv(segments_csv, encoding="utf-8-sig")
    required_cols = {"video", "start_frame", "end_frame"}
    if not required_cols.issubset(set(df.columns)):
        raise ValueError(f"{segments_csv} 缺少必要列: {required_cols}")

    return df


def find_video_file(video_dir: Path, video_name: str) -> Optional[Path]:
    """
    根据视频名寻找真实视频文件。
    """
    possible_suffixes = [".avi", ".mp4", ".mov", ".mkv"]
    for suffix in possible_suffixes:
        p = video_dir / f"{video_name}{suffix}"
        if p.exists():
            return p

    p = video_dir / video_name
    if p.exists():
        return p

    return None


def build_target_frame_set(video_segments: pd.DataFrame, buffer_size: int, frame_step: int) -> Set[int]:
    """
    根据一个视频的多个动作段，构造需要提取关键点的帧编号集合。

    例如一个动作是 100~130，buffer=5，则提取 95~135。
    再按 frame_step 进行降采样。
    """
    target_frames: Set[int] = set()

    for _, row in video_segments.iterrows():
        start_frame = max(1, int(row["start_frame"]) - buffer_size)
        end_frame = int(row["end_frame"]) + buffer_size

        for frame_idx in range(start_frame, end_frame + 1, frame_step):
            target_frames.add(frame_idx)

    return target_frames


def extract_single_video(
    video_path: Path,
    detector: MediaPipeHandDetector,
    target_frames: Set[int],
    save_vis: bool = False,
    vis_dir: Optional[Path] = None,
) -> Dict:
    """
    只对 target_frames 中指定的帧提取关键点。
    没被选中的帧不做 MediaPipe 检测，节约大量时间。
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frames_data = []
    frame_idx = 0

    vis_writer = None
    if save_vis and vis_dir is not None:
        vis_dir.mkdir(parents=True, exist_ok=True)
        vis_path = vis_dir / f"{video_path.stem}_vis.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vis_writer = cv2.VideoWriter(
            str(vis_path),
            fourcc,
            fps if fps > 0 else 30,
            (width, height),
        )

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1

        if frame_idx not in target_frames:
            continue

        result = detector.detect(frame)

        frame_record = {
            "frame_idx": frame_idx,
            "detected": result.detected,
            "handedness": result.handedness,
            "score": result.score,
            "landmarks": result.landmarks,
        }
        frames_data.append(frame_record)

        if vis_writer is not None:
            vis_frame = detector.draw_landmarks(frame, result)
            cv2.putText(
                vis_frame,
                f"frame: {frame_idx}",
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2,
            )
            vis_writer.write(vis_frame)

    cap.release()
    if vis_writer is not None:
        vis_writer.release()

    return {
        "video": video_path.stem,
        "video_path": str(video_path),
        "fps": float(fps),
        "num_frames": total_frames,
        "width": width,
        "height": height,
        "extracted_frame_count": len(frames_data),
        "target_frames": sorted(list(target_frames)),
        "frames": frames_data,
    }


def save_pickle(obj: Dict, save_path: Path) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with save_path.open("wb") as f:
        pickle.dump(obj, f)


def process_split(
    split_name: str,
    video_dir: Path,
    segments_csv: Path,
    output_dir: Path,
    detector: MediaPipeHandDetector,
    buffer_size: int,
    frame_step: int,
    save_visualization: bool,
    visualize_dir: Optional[Path],
    max_videos: int,
) -> None:
    """
    处理一个 split 的视频。
    """
    segments_df = load_segments(segments_csv)
    videos = build_video_candidates(segments_csv, max_videos=max_videos)

    print(f"[INFO] {split_name} split 共需处理 {len(videos)} 个视频")
    print(f"[INFO] buffer={buffer_size}, frame_step={frame_step}")

    missing_videos = []
    processed = 0
    skipped = 0

    for video_name in tqdm(videos, desc=f"Extract {split_name}"):
        video_path = find_video_file(video_dir, video_name)
        if video_path is None:
            missing_videos.append(video_name)
            continue

        save_path = output_dir / f"{video_name}.pkl"
        if save_path.exists():
            skipped += 1
            continue

        video_segments = segments_df[segments_df["video"] == video_name].copy()
        if video_segments.empty:
            continue

        target_frames = build_target_frame_set(
            video_segments=video_segments,
            buffer_size=buffer_size,
            frame_step=frame_step,
        )

        vis_dir = None
        if save_visualization and visualize_dir is not None:
            vis_dir = visualize_dir / split_name

        video_data = extract_single_video(
            video_path=video_path,
            detector=detector,
            target_frames=target_frames,
            save_vis=save_visualization,
            vis_dir=vis_dir,
        )

        save_pickle(video_data, save_path)
        processed += 1

    print(f"[INFO] {split_name} 提取完成")
    print(f"[INFO] 新处理视频数: {processed}")
    print(f"[INFO] 已跳过视频数: {skipped}")

    if missing_videos:
        print(f"[WARN] 缺失视频文件数: {len(missing_videos)}")
        print(f"[WARN] 示例: {missing_videos[:10]}")


def main(config_path: str | Path) -> None:
    cfg = load_yaml_config(config_path)

    cfg.train_output_dir.mkdir(parents=True, exist_ok=True)
    cfg.test_output_dir.mkdir(parents=True, exist_ok=True)
    cfg.visualize_dir.mkdir(parents=True, exist_ok=True)

    detector = MediaPipeHandDetector(
        max_num_hands=cfg.max_num_hands,
        model_complexity=cfg.model_complexity,
        min_detection_confidence=cfg.min_detection_confidence,
        min_tracking_confidence=cfg.min_tracking_confidence,
        static_image_mode=False,
    )

    try:
        process_split(
            split_name="train",
            video_dir=cfg.train_video_dir,
            segments_csv=cfg.train_segments_csv,
            output_dir=cfg.train_output_dir,
            detector=detector,
            buffer_size=cfg.segment_buffer,
            frame_step=cfg.frame_step,
            save_visualization=cfg.save_visualization,
            visualize_dir=cfg.visualize_dir,
            max_videos=cfg.max_videos_per_split,
        )
        
        process_split(
            split_name="test",
            video_dir=cfg.test_video_dir,
            segments_csv=cfg.test_segments_csv,
            output_dir=cfg.test_output_dir,
            detector=detector,
            buffer_size=cfg.segment_buffer,
            frame_step=cfg.frame_step,
            save_visualization=cfg.save_visualization,
            visualize_dir=cfg.visualize_dir,
            max_videos=cfg.max_videos_per_split,
        )
        
    finally:
        detector.close()

    print("[INFO] 全部关键点提取完成。")


if __name__ == "__main__":
    default_config = ROOT / "detect" / "config" / "data.yaml"
    cfg_path = Path(sys.argv[1]) if len(sys.argv) > 1 else default_config
    main(cfg_path)