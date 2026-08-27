"""Generate synthetic face crops using pretrained StyleGAN2 Generator."""

import argparse
import os
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
import cv2
from tqdm import tqdm

from models import StyleGAN2Generator, get_model


def denormalize_to_bgr(image_tensor: torch.Tensor) -> torch.Tensor:
    """Convert normalized [-1, 1] RGB tensor to [0, 255] BGR numpy array."""
    # image_tensor: [C, H, W] in range [-1, 1]
    img = image_tensor.cpu().clamp(-1, 1)
    img = (img + 1) * 127.5  # [-1, 1] -> [0, 255]
    img = img.permute(1, 2, 0).byte().numpy()  # [H, W, C] RGB
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img


def generate_synthetic(
    num_samples: int,
    output_dir: Path,
    batch_size: int,
    device: torch.device,
    checkpoint_path: Optional[str] = None,
    seed: Optional[int] = None,
) -> None:
    """Generate synthetic face crops using StyleGAN2 Generator."""
    if seed is not None:
        torch.manual_seed(seed)

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading generator...")
    generator = get_model(
        pretrained=checkpoint_path is not None,
        checkpoint_path=checkpoint_path,
        device=device,
    )
    generator.eval()

    total_generated = 0
    pbar = tqdm(total=num_samples, desc="Generating synthetic faces")

    with torch.no_grad():
        while total_generated < num_samples:
            current_batch = min(batch_size, num_samples - total_generated)

            z = generator.sample_latent(current_batch, device)
            images = generator(z, noise_mode="random")

            for i in range(current_batch):
                img_tensor = images[i]
                img_bgr = denormalize_to_bgr(img_tensor)

                frame_idx = total_generated + i
                filename = f"frame_{frame_idx:06d}.jpg"
                output_path = output_dir / filename

                cv2.imwrite(str(output_path), img_bgr)

            total_generated += current_batch
            pbar.update(current_batch)

    pbar.close()
    print(f"\nGenerated {total_generated} synthetic face crops in {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic faces with StyleGAN2")
    parser.add_argument(
        "--num_samples",
        type=int,
        default=2000,
        help="Number of synthetic samples to generate",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/processed/fake/synthetic_gan",
        help="Output directory for generated frames",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Batch size for generation",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Device to use for generation",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to pretrained generator checkpoint",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility",
    )

    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    print(f"Using device: {device}")

    generate_synthetic(
        num_samples=args.num_samples,
        output_dir=Path(args.output_dir),
        batch_size=args.batch_size,
        device=device,
        checkpoint_path=args.checkpoint,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()