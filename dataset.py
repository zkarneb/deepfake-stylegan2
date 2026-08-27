"""Deepfake detection dataset and dataloader utilities."""

import os
from pathlib import Path
from typing import Dict, Tuple, Optional

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image


class DeepfakeDataset(Dataset):
    """Dataset for deepfake detection loading face crops from split directories."""

    def __init__(
        self,
        split_dir: Path,
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        """
        Args:
            split_dir: Path to split directory (e.g., data/splits/train).
            transform: Torchvision transforms to apply.
        """
        self.samples: list[tuple[Path, float, str]] = []
        self.transform = transform

        for class_name in ["real", "fake"]:
            class_dir = split_dir / class_name
            if not class_dir.exists():
                continue

            label = 0.0 if class_name == "real" else 1.0

            for video_dir in class_dir.iterdir():
                if not video_dir.is_dir():
                    continue
                video_id = video_dir.name

                for frame_path in sorted(video_dir.glob("frame_*.jpg")):
                    self.samples.append((frame_path, label, video_id))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str, Path]:
        frame_path, label, video_id = self.samples[idx]

        image = Image.open(frame_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label_tensor = torch.tensor(label, dtype=torch.float32)

        return image, label_tensor, video_id, frame_path


def get_train_transform(img_size: int = 256) -> transforms.Compose:
    """Training transforms with augmentation."""
    return transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


def get_eval_transform(img_size: int = 256) -> transforms.Compose:
    """Validation/test transforms without augmentation."""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


def get_dataloaders(
    data_dir: str = "data/splits",
    batch_size: int = 32,
    num_workers: int = 2,
    pin_memory: bool = True,
) -> Dict[str, DataLoader]:
    """
    Create train, val, and test dataloaders.

    Args:
        data_dir: Root directory containing train/val/test splits.
        batch_size: Batch size for all loaders.
        num_workers: Number of worker processes.
        pin_memory: Whether to pin memory for GPU transfer.

    Returns:
        Dictionary with 'train', 'val', 'test' DataLoaders.
    """
    data_path = Path(data_dir)

    train_dataset = DeepfakeDataset(
        split_dir=data_path / "train",
        transform=get_train_transform(),
    )
    val_dataset = DeepfakeDataset(
        split_dir=data_path / "val",
        transform=get_eval_transform(),
    )
    test_dataset = DeepfakeDataset(
        split_dir=data_path / "test",
        transform=get_eval_transform(),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
    }


if __name__ == "__main__":
    import sys

    print("Testing dataset module...")

    data_dir = Path("data/splits")
    if not data_dir.exists():
        print(f"Split directory not found: {data_dir}")
        print("Run utils/split_data.py first to create splits.")
        sys.exit(1)

    loaders = get_dataloaders(data_dir=str(data_dir), batch_size=4, num_workers=0)

    for split_name, loader in loaders.items():
        print(f"\n{split_name}: {len(loader.dataset)} samples, {len(loader)} batches")
        batch = next(iter(loader))
        images, labels, video_ids, frame_paths = batch
        print(f"  Image tensor shape: {images.shape}")
        print(f"  Label tensor shape: {labels.shape}")
        print(f"  Labels: {labels}")
        print(f"  Video IDs: {video_ids[:2]}...")
        print(f"  Frame paths: {frame_paths[:2]}...")

        assert images.shape[1:] == (3, 256, 256), f"Expected [B, 3, 256, 256], got {images.shape}"
        assert labels.shape == (images.shape[0],), f"Label shape mismatch: {labels.shape}"
        assert labels.dtype == torch.float32, f"Expected float32, got {labels.dtype}"
        assert images.min() >= -1.0 and images.max() <= 1.0, "Images not normalized to [-1, 1]"

    print("\nAll tests passed!")