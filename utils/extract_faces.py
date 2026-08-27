"""Face extraction from videos using MTCNN."""

import argparse
import os
from pathlib import Path
from typing import Optional

import cv2
import torch
from facenet_pytorch import MTCNN
from tqdm import tqdm


def get_device(device_arg: str) -> torch.device:
    """Determine the device to use based on the argument."""
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def expand_bbox(
    bbox: list[float], frame_width: int, frame_height: int, alpha: float
) -> tuple[int, int, int, int]:
    """Expand bounding box by margin factor alpha, clamped within frame dimensions."""
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1
    margin_w = w * alpha
    margin_h = h * alpha

    x1 = max(0, int(x1 - margin_w))
    y1 = max(0, int(y1 - margin_h))
    x2 = min(frame_width, int(x2 + margin_w))
    y2 = min(frame_height, int(y2 + margin_h))

    return x1, y1, x2, y2


def process_video(
    video_path: Path,
    output_dir: Path,
    mtcnn: MTCNN,
    stride: int,
    alpha: float,
    img_size: int,
    max_frames: Optional[int] = None,
) -> int:
    """Extract faces from a single video and save as images."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Warning: Could not open video {video_path}")
        return 0

    frame_count = 0
    saved_count = 0
    video_id = video_path.stem

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % stride != 0:
            frame_count += 1
            continue

        if max_frames is not None and saved_count >= max_frames:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width = frame_rgb.shape[:2]

        boxes, _ = mtcnn.detect(frame_rgb)

        if boxes is not None and len(boxes) > 0:
            bbox = boxes[0].tolist()
            x1, y1, x2, y2 = expand_bbox(bbox, width, height, alpha)

            face = frame_rgb[y1:y2, x1:x2]
            if face.size > 0:
                face_resized = cv2.resize(face, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
                face_bgr = cv2.cvtColor(face_resized, cv2.COLOR_RGB2BGR)

                output_path = output_dir / f"frame_{saved_count:06d}.jpg"
                cv2.imwrite(str(output_path), face_bgr)
                saved_count += 1

        frame_count += 1

    cap.release()
    return saved_count


def extract_faces(
    raw_dir: Path,
    processed_dir: Path,
    max_videos: Optional[int],
    stride: int,
    alpha: float,
    img_size: int,
    device: torch.device,
) -> None:
    """Extract faces from all videos in raw_dir and save to processed_dir."""
    real_dir = raw_dir / "real"
    fake_dir = raw_dir / "fake"

    processed_real = processed_dir / "real"
    processed_fake = processed_dir / "fake"

    processed_real.mkdir(parents=True, exist_ok=True)
    processed_fake.mkdir(parents=True, exist_ok=True)

    mtcnn = MTCNN(keep_all=False, post_process=False, device=device)

    for class_name, input_dir, output_base in [
        ("real", real_dir, processed_real),
        ("fake", fake_dir, processed_fake),
    ]:
        video_files = sorted(input_dir.glob("*.mp4"))

        if max_videos is not None:
            video_files = video_files[:max_videos]

        print(f"Processing {len(video_files)} {class_name} videos...")

        for video_path in tqdm(video_files, desc=f"Extracting {class_name} faces"):
            video_id = video_path.stem
            output_dir = output_base / video_id
            output_dir.mkdir(parents=True, exist_ok=True)

            process_video(
                video_path=video_path,
                output_dir=output_dir,
                mtcnn=mtcnn,
                stride=stride,
                alpha=alpha,
                img_size=img_size,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract faces from videos using MTCNN")
    parser.add_argument(
        "--raw_dir",
        type=str,
        default="data/raw",
        help="Directory containing raw videos (real/ and fake/ subdirs)",
    )
    parser.add_argument(
        "--processed_dir",
        type=str,
        default="data/processed",
        help="Output directory for extracted face frames",
    )
    parser.add_argument(
        "--max_videos",
        type=int,
        default=None,
        help="Maximum number of videos to process per class (for testing)",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=10,
        help="Frame sampling stride",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.3,
        help="Bounding box margin expansion factor",
    )
    parser.add_argument(
        "--img_size",
        type=int,
        default=256,
        help="Target output resolution",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Device to use for MTCNN",
    )

    args = parser.parse_args()

    device = get_device(args.device)
    print(f"Using device: {device}")

    extract_faces(
        raw_dir=Path(args.raw_dir),
        processed_dir=Path(args.processed_dir),
        max_videos=args.max_videos,
        stride=args.stride,
        alpha=args.alpha,
        img_size=args.img_size,
        device=device,
    )

    print("Face extraction complete!")


if __name__ == "__main__":
    main()