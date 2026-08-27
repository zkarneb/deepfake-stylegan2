"""Deepfake Detection Models."""

from .discriminator import StyleGAN2Discriminator, get_model as get_discriminator
from .generator import (
    StyleGAN2Generator,
    get_model as get_generator,
    load_pretrained_generator,
)

__all__ = [
    "StyleGAN2Discriminator",
    "StyleGAN2Generator",
    "get_discriminator",
    "get_generator",
    "load_pretrained_generator",
]


def get_model(model_type: str = "discriminator", **kwargs):
    """Factory function to create models."""
    if model_type == "discriminator":
        return get_discriminator(**kwargs)
    elif model_type == "generator":
        return get_generator(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")