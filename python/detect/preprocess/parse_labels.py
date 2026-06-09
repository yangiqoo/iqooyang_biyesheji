from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import yaml


@dataclass
class DatasetConfig:
    class_map_file: Path
    train_annot_file: Path
    test_annot_file: Path
    train_video_list_file: Path
    test_video_list_file: Path
    annotation_dir: Path
    background_name: str
    background_id: int
    num_classes: int


def load_yaml_config(config_path: str | Path) -> DatasetConfig:
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if cfg is None:
        raise ValueError(f"配置文件是空的，或 YAML 解析失败: {config_path}")

    if not isinstance(cfg, dict):
        raise ValueError(f"配置文件格式错误，顶层应为字典: {config_path}")

    if "labels" not in cfg or "outputs" not in cfg or "classes" not in cfg:
        raise ValueError(
            f"配置文件缺少必要字段，必须包含 labels / outputs / classes: {config_path}"
        )

    labels_cfg = cfg["labels"]
    outputs_cfg = cfg["outputs"]
    classes_cfg = cfg["classes"]

    return DatasetConfig(
        class_map_file=Path(labels_cfg["class_map_file"]),
        train_annot_file=Path(labels_cfg["train_annot_file"]),
        test_annot_file=Path(labels_cfg["test_annot_file"]),
        train_video_list_file=Path(labels_cfg["train_video_list_file"]),
        test_video_list_file=Path(labels_cfg["test_video_list_file"]),
        annotation_dir=Path(outputs_cfg["annotation_dir"]),
        background_name=str(classes_cfg["background_name"]),
        background_id=int(classes_cfg["background_id"]),
        num_classes=int(classes_cfg["num_classes"]),
    )


def load_class_map(class_map_file: Path) -> Tuple[Dict[int, str], Dict[str, int]]:
    """
    读取 classIdx.txt
    预期格式:
        id,label
        1,D0X
        2,B0A
        ...
    """
    if not class_map_file.exists():
        raise FileNotFoundError(f"类别映射文件不存在: {class_map_file}")

    id2label: Dict[int, str] = {}
    label2id: Dict[str, int] = {}

    with class_map_file.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required_fields = {"id", "label"}
        if reader.fieldnames is None or not required_fields.issubset(set(reader.fieldnames)):
            raise ValueError(
                f"classIdx.txt 表头不正确，期望包含 {required_fields}，实际得到 {reader.fieldnames}"
            )

        for row in reader:
            class_id = int(row["id"])
            label_name = row["label"].strip()

            if class_id in id2label:
                raise ValueError(f"类别 id 重复: {class_id}")
            if label_name in label2id:
                raise ValueError(f"类别名称重复: {label_name}")

            id2label[class_id] = label_name
            label2id[label_name] = class_id

    return id2label, label2id


def load_video_frame_counts(video_list_file: Path) -> Dict[str, int]:
    """
    读取 Video_TrainList.txt / Video_TestList.txt
    常见格式:
        1CM1_1_R_#217\t3855
    注意部分行可能有多余空白，因此使用 split() 兼容。
    """
    if not video_list_file.exists():
        raise FileNotFoundError(f"视频帧数文件不存在: {video_list_file}")

    video2frames: Dict[str, int] = {}

    with video_list_file.open("r", encoding="utf-8-sig") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue

            parts = line.split()
            if len(parts) < 2:
                raise ValueError(
                    f"{video_list_file.name} 第 {line_no} 行格式错误，至少应包含 video_name 和 total_frames: {raw_line!r}"
                )

            video_name = parts[0].strip()
            try:
                total_frames = int(parts[-1])
            except ValueError as e:
                raise ValueError(
                    f"{video_list_file.name} 第 {line_no} 行总帧数无法解析: {raw_line!r}"
                ) from e

            if video_name in video2frames:
                raise ValueError(f"{video_list_file.name} 中视频名重复: {video_name}")

            video2frames[video_name] = total_frames

    return video2frames


def load_annotation_segments(annot_file: Path, split: str) -> pd.DataFrame:
    """
    读取 Annot_TrainList.txt / Annot_TestList.txt
    预期每行:
        video,label_name,label_id,start_frame,end_frame,num_frames
    """
    if not annot_file.exists():
        raise FileNotFoundError(f"动作标注文件不存在: {annot_file}")

    records: List[dict] = []

    with annot_file.open("r", encoding="utf-8-sig") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue

            parts = [x.strip() for x in line.split(",")]
            if len(parts) != 6:
                raise ValueError(
                    f"{annot_file.name} 第 {line_no} 行格式错误，期望 6 列，实际 {len(parts)} 列: {raw_line!r}"
                )

            video_name, label_name, label_id, start_frame, end_frame, num_frames = parts

            try:
                label_id_int = int(label_id)
                start_frame_int = int(start_frame)
                end_frame_int = int(end_frame)
                num_frames_int = int(num_frames)
            except ValueError as e:
                raise ValueError(
                    f"{annot_file.name} 第 {line_no} 行数值字段解析失败: {raw_line!r}"
                ) from e

            records.append(
                {
                    "video": video_name,
                    "label_name": label_name,
                    "label_id": label_id_int,
                    "start_frame": start_frame_int,
                    "end_frame": end_frame_int,
                    "num_frames": num_frames_int,
                    "split": split,
                    "source_file": annot_file.name,
                    "line_no": line_no,
                }
            )

    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError(f"{annot_file} 中没有读取到任何有效标注。")

    return df


def merge_segments_with_video_info(
    segments_df: pd.DataFrame,
    video2frames: Dict[str, int],
) -> pd.DataFrame:
    df = segments_df.copy()
    df["total_frames"] = df["video"].map(video2frames)

    missing_videos = df[df["total_frames"].isna()]["video"].unique().tolist()
    if missing_videos:
        raise ValueError(
            f"以下视频在动作标注里出现，但在视频帧数文件里找不到: {missing_videos[:10]}"
            + (f" ... 共 {len(missing_videos)} 个" if len(missing_videos) > 10 else "")
        )

    df["total_frames"] = df["total_frames"].astype(int)
    return df


def validate_segments(
    df: pd.DataFrame,
    id2label: Dict[int, str],
    label2id: Dict[str, int],
    background_name: str,
    background_id: int,
    num_classes: int,
) -> List[str]:
    """
    返回 warning 列表。
    严重错误直接 raise。
    """
    warnings: List[str] = []

    if len(id2label) != num_classes:
        raise ValueError(
            f"类别数量不一致: 配置中 num_classes={num_classes}, 但 classIdx.txt 中读取到 {len(id2label)} 类"
        )

    if background_name not in label2id:
        raise ValueError(f"background_name={background_name} 不在类别表中")

    if background_id not in id2label:
        raise ValueError(f"background_id={background_id} 不在类别表中")

    if label2id[background_name] != background_id:
        raise ValueError(
            f"background_name/background_id 不匹配: {background_name}->{label2id[background_name]}, "
            f"但配置给的是 {background_id}"
        )

    for idx, row in df.iterrows():
        label_name = row["label_name"]
        label_id = int(row["label_id"])
        start_frame = int(row["start_frame"])
        end_frame = int(row["end_frame"])
        num_frames = int(row["num_frames"])
        total_frames = int(row["total_frames"])

        if label_name not in label2id:
            raise ValueError(
                f"未知标签名: {label_name} | video={row['video']} | line={row['line_no']}"
            )

        if label_id not in id2label:
            raise ValueError(
                f"未知标签 id: {label_id} | video={row['video']} | line={row['line_no']}"
            )

        if label2id[label_name] != label_id:
            raise ValueError(
                f"标签名和标签 id 不匹配: {label_name} != {label_id} "
                f"| 应为 {label2id[label_name]} | video={row['video']} | line={row['line_no']}"
            )

        if start_frame < 1:
            raise ValueError(
                f"start_frame 必须从 1 开始，当前为 {start_frame} | video={row['video']} | line={row['line_no']}"
            )

        if end_frame < start_frame:
            raise ValueError(
                f"end_frame < start_frame: {start_frame}-{end_frame} | video={row['video']} | line={row['line_no']}"
            )

        expected_num_frames = end_frame - start_frame + 1
        if num_frames != expected_num_frames:
            raise ValueError(
                f"num_frames 不一致: 标注为 {num_frames}, 但按区间应为 {expected_num_frames} "
                f"| video={row['video']} | line={row['line_no']}"
            )

        if end_frame > total_frames:
            raise ValueError(
                f"动作结束帧超过视频总帧数: end={end_frame}, total={total_frames} "
                f"| video={row['video']} | line={row['line_no']}"
            )

    # 检查同一视频内部片段顺序、重叠与间隙
    for video_name, group in df.groupby("video"):
        group = group.sort_values(by=["start_frame", "end_frame"]).reset_index(drop=True)

        prev_end = None
        for i, row in group.iterrows():
            s = int(row["start_frame"])
            e = int(row["end_frame"])

            if prev_end is not None:
                if s <= prev_end:
                    raise ValueError(
                        f"视频 {video_name} 存在重叠片段: 前一段 end={prev_end}, 当前 start={s}"
                    )
                if s > prev_end + 1:
                    warnings.append(
                        f"[警告] 视频 {video_name} 在帧 {prev_end + 1} 到 {s - 1} 存在未标注间隙。"
                    )

            prev_end = e

    return warnings


def save_annotations(train_df: pd.DataFrame, test_df: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    train_file = out_dir / "train_segments.csv"
    test_file = out_dir / "test_segments.csv"
    all_file = out_dir / "all_segments.csv"

    train_df.to_csv(train_file, index=False, encoding="utf-8-sig")
    test_df.to_csv(test_file, index=False, encoding="utf-8-sig")

    all_df = pd.concat([train_df, test_df], axis=0, ignore_index=True)
    all_df.to_csv(all_file, index=False, encoding="utf-8-sig")

    print(f"[INFO] 已保存训练标注: {train_file}")
    print(f"[INFO] 已保存测试标注: {test_file}")
    print(f"[INFO] 已保存总标注:   {all_file}")


def summarize_annotations(df: pd.DataFrame, split_name: str) -> None:
    print("\n" + "=" * 80)
    print(f"[SUMMARY] {split_name}")
    print("=" * 80)

    print(f"片段总数: {len(df)}")
    print(f"视频数量: {df['video'].nunique()}")
    print(f"最短片段帧数: {df['num_frames'].min()}")
    print(f"最长片段帧数: {df['num_frames'].max()}")
    print(f"平均片段帧数: {df['num_frames'].mean():.2f}")

    class_stats = (
        df.groupby(["label_id", "label_name"])["num_frames"]
        .agg(["count", "mean", "min", "max"])
        .reset_index()
        .sort_values(by="label_id")
    )

    print("\n每类统计:")
    print(class_stats.to_string(index=False))


def build_standard_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    统一输出列顺序，方便后续模块直接读取。
    """
    columns = [
        "video",
        "label_name",
        "label_id",
        "start_frame",
        "end_frame",
        "num_frames",
        "total_frames",
        "split",
        "source_file",
        "line_no",
    ]
    return df[columns].copy()


def main(config_path: str | Path) -> None:
    cfg = load_yaml_config(config_path)

    print("[INFO] 开始解析 IPN_HAND 标注...")
    print(f"[INFO] 配置文件: {config_path}")

    id2label, label2id = load_class_map(cfg.class_map_file)
    print(f"[INFO] 读取类别数: {len(id2label)}")

    train_video2frames = load_video_frame_counts(cfg.train_video_list_file)
    test_video2frames = load_video_frame_counts(cfg.test_video_list_file)
    print(f"[INFO] 训练视频数: {len(train_video2frames)}")
    print(f"[INFO] 测试视频数: {len(test_video2frames)}")

    train_df = load_annotation_segments(cfg.train_annot_file, split="train")
    test_df = load_annotation_segments(cfg.test_annot_file, split="test")

    train_df = merge_segments_with_video_info(train_df, train_video2frames)
    test_df = merge_segments_with_video_info(test_df, test_video2frames)

    train_warnings = validate_segments(
        train_df,
        id2label=id2label,
        label2id=label2id,
        background_name=cfg.background_name,
        background_id=cfg.background_id,
        num_classes=cfg.num_classes,
    )

    test_warnings = validate_segments(
        test_df,
        id2label=id2label,
        label2id=label2id,
        background_name=cfg.background_name,
        background_id=cfg.background_id,
        num_classes=cfg.num_classes,
    )

    train_df = build_standard_columns(train_df)
    test_df = build_standard_columns(test_df)

    save_annotations(train_df, test_df, cfg.annotation_dir)

    summarize_annotations(train_df, "TRAIN")
    summarize_annotations(test_df, "TEST")

    all_warnings = train_warnings + test_warnings
    if all_warnings:
        print("\n" + "=" * 80)
        print("[WARNINGS]")
        print("=" * 80)
        for msg in all_warnings[:50]:
            print(msg)
        if len(all_warnings) > 50:
            print(f"... 其余警告共 {len(all_warnings) - 50} 条")

    print("\n[INFO] 标注解析完成。")


if __name__ == "__main__":
    # 允许直接运行:
    # python detect/preprocess/parse_labels.py
    default_config = Path(__file__).resolve().parents[1] / "config" / "data.yaml"

    if len(sys.argv) > 1:
        cfg_path = Path(sys.argv[1])
    else:
        cfg_path = default_config

    main(cfg_path)