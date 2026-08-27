"""Subject-independent dataset splitting for deepfake detection."""

import argparse
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple


def collect_video_frames(processed_dir: Path) -> Dict[str, Dict[str, List[Path]]]:
    """Collect all video IDs and their frames per class."""
    data: Dict[str, Dict[str, List[Path]]] = {"real": defaultdict(list), "fake": defaultdict(list)}

    for class_name in ["real", "fake"]:
        class_dir = processed_dir / class_name
        if not class_dir.exists():
            continue

        for video_dir in class_dir.iterdir():
            if video_dir.is_dir():
                video_id = video_dir.name
                frames = sorted(video_dir.glob("frame_*.jpg"))
                if frames:
                    data[class_name][video_id] = frames

    return data


def split_video_ids(
    video_ids: List[str], train_ratio: float, val_ratio: float, seed: int = 42
) -> Tuple[List[str], List[str], List[str]]:
    """Split video IDs into train/val/test sets."""
    random.seed(seed)
    shuffled = video_ids.copy()
    random.shuffle(shuffled)

    n_total = len(shuffled)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_ids = shuffled[:n_train]
    val_ids = shuffled[n_train : n_train + n_val]
    test_ids = shuffled[n_train + n_val :]

    return train_ids, val_ids, test_ids


def copy_frames(
    video_id: str,
    frames: List[Path],
    split_name: str,
    class_name: str,
    output_dir: Path,
) -> int:
    """Copy frames to the appropriate split directory."""
    dest_dir = output_dir / split_name / class_name / video_id
    dest_dir.mkdir(parents=True, exist_ok=True)

    for idx, frame_path in enumerate(frames):
        dest_path = dest_dir / f"frame_{idx:06d}.jpg"
        shutil.copy2(frame_path, dest_path)

    return len(frames)


def split_data(
    processed_dir: Path,
    output_dir: Path,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> None:
    """Perform subject-independent dataset splitting."""
    data = collect_video_frames(processed_dir)

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "train": {"real": {"videos": 0, "frames": 0}, "fake": {"videos": 0, "frames": 0}},
        "val": {"real": {"videos": 0, "frames": 0}, "fake": {"videos": 0, "frames": 0}},
        "test": {"real": {"videos": 0, "frames": 0}, "fake": {"videos": 0, "frames": 0}},
    }

    for class_name in ["real", "fake"]:
        video_ids = list(data[class_name].keys())
        train_ids, val_ids, test_ids = split_video_ids(video_ids, train_ratio, val_ratio, seed)

        for video_id in train_ids:
            frames = data[class_name][video_id]
            n = copy_frames(video_id, frames, "train", class_name, output_dir)
            summary["train"][class_name]["videos"] += 1
            summary["train"][class_name]["frames"] += n

        for video_id in val_ids:
            frames = data[class_name][video_id]
            n = copy_frames(video_id, frames, "val", class_name, output_dir)
            summary["val"][class_name]["videos"] += 1
            summary["val"][class_name]["frames"] += n

        for video_id in test_ids:
            frames = data[class_name][video_id]
            n = copy_frames(video_id, frames, "test", class_name, output_dir)
            summary["test"][class_name]["videos"] += 1
            summary["test"][class_name]["frames"] += n

    print_split_summary(summary)


def print_split_summary(summary: Dict) -> None:
    """Print a clean summary table of the split."""
    print("\n" + "=" * 80)
    print("DATASET SPLIT SUMMARY")
    print("=" * 80)
    print(f"{'Split':<10} {'Class':<10} {'Videos':>8} {'Frames':>10}")
    print("-" * 80)

    total_videos = 0
    total_frames = 0

    for split in ["train", "val", "test"]:
        for class_name in ["real", "fake"]:
            v = summary[split][class_name]["videos"]
            f = summary[split][class_name]["frames"]
            print(f"{split:<10} {class_name:<10} {v:>8} {f:>10}")
            total_videos += v
            total_frames += f

    print("-" * 80)
    print(f"{'TOTAL':<20} {total_videos:>8} {total_frames:>10}")
    print("=" * 80)


def main() -> None:
    parser = argparse.ArgumentParser(description="Subject-independent dataset splitting")
    parser.add_argument(
        "--processed_dir",
        type=str,
        default="data/processed",
        help="Directory containing processed face frames",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/splits",
        help="Output directory for train/val/test splits",
    )
    parser.add_argument(
        "--train_ratio",
        type=float,
        default=0.7,
        help="Training set ratio",
    )
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.15,
        help="Validation set ratio",
    )
    parser.add_argument(
        "--test_ratio",
        type=float,
        default=0.15,
        help="Test set ratio",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )

    args = parser.parse_args()

    if abs(args.train_ratio + args.val_ratio + args.test_ratio - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")

    split_data(
        processed_dir=Path(args.processed_dir),
        output_dir=Path(args.output_dir),
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()