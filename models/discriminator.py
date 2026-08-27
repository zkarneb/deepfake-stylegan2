"""StyleGAN2 Discriminator for Deepfake Detection."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class EqualizedConv2d(nn.Module):
    """Equalized Learning Rate Conv2d."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.randn(out_channels, in_channels, kernel_size, kernel_size)
        )
        self.scale = (1.0 / (in_channels * kernel_size * kernel_size)) ** 0.5
        self.stride = stride
        self.padding = padding
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(
            x, self.weight * self.scale, self.bias, self.stride, self.padding
        )


class EqualizedLinear(nn.Module):
    """Equalized Learning Rate Linear layer."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.scale = (1.0 / in_features) ** 0.5
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight * self.scale, self.bias)


class BlurPool(nn.Module):
    """Blur + Downsample (StyleGAN2 style)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        kernel = torch.tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=torch.float32)
        kernel = kernel / kernel.sum()
        self.register_buffer("kernel", kernel.unsqueeze(0).unsqueeze(0))
        self.channels = channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel = self.kernel.repeat(self.channels, 1, 1, 1)
        x = F.conv2d(x, kernel, padding=1, groups=self.channels)
        return x[:, :, ::2, ::2]


class ResBlockDown(nn.Module):
    """Residual Downsampling Block (StyleGAN2 style)."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.skip = EqualizedConv2d(in_channels, out_channels, 1)
        self.blur_pool = BlurPool(in_channels)

        self.conv1 = EqualizedConv2d(in_channels, in_channels, 3, padding=1)
        self.conv2 = EqualizedConv2d(in_channels, out_channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Residual path
        residual = self.blur_pool(x)
        residual = self.skip(residual)

        # Main path
        x = self.conv1(x)
        x = F.leaky_relu(x, negative_slope=0.2)
        x = self.blur_pool(x)
        x = self.conv2(x)
        x = F.leaky_relu(x, negative_slope=0.2)

        return (x + residual) * (1 / 2**0.5)


class MinibatchStdDev(nn.Module):
    """Minibatch Standard Deviation Layer."""

    def __init__(self, group_size: int = 4, num_features: int = 1) -> None:
        super().__init__()
        self.group_size = group_size
        self.num_features = num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        group_size = min(self.group_size, batch)

        y = x.view(group_size, -1, self.num_features, channels // self.num_features, height, width)
        y = y - y.mean(dim=0, keepdim=True)
        y = (y ** 2).mean(dim=0) ** 0.5
        y = y.mean(dim=[2, 3, 4], keepdim=True).squeeze(2)
        y = y.repeat(group_size, 1, height, width)

        return torch.cat([x, y], dim=1)


class StyleGAN2Discriminator(nn.Module):
    """StyleGAN2 Discriminator adapted for binary classification."""

    def __init__(
        self,
        img_channels: int = 3,
        base_channels: int = 64,
        max_channels: int = 512,
        img_resolution: int = 256,
        use_minibatch_std: bool = True,
    ) -> None:
        super().__init__()

        self.img_resolution = img_resolution

        # FromRGB layer
        self.from_rgb = EqualizedConv2d(img_channels, base_channels, 1)

        # Calculate channel progression
        num_blocks = int(torch.log2(torch.tensor(img_resolution))) - 2  # 256 -> 4 blocks
        channels = [base_channels]
        for i in range(num_blocks):
            ch = min(base_channels * (2 ** (i + 1)), max_channels)
            channels.append(ch)

        # Downsampling blocks
        self.blocks = nn.ModuleList()
        for i in range(len(channels) - 1):
            self.blocks.append(ResBlockDown(channels[i], channels[i + 1]))

        # Minibatch stddev layer
        self.use_minibatch_std = use_minibatch_std
        if use_minibatch_std:
            self.minibatch_std = MinibatchStdDev()
            final_channels = channels[-1] + 1
        else:
            final_channels = channels[-1]

        # Final layers
        self.final_conv = EqualizedConv2d(final_channels, max_channels, 3, padding=1)
        self.final_linear = EqualizedLinear(max_channels * 4 * 4, 1)

        # Initialize weights
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (EqualizedConv2d, EqualizedLinear)):
                nn.init.normal_(m.weight, mean=0.0, std=1.0)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # FromRGB
        x = self.from_rgb(x)
        x = F.leaky_relu(x, negative_slope=0.2)

        # Downsampling blocks
        for block in self.blocks:
            x = block(x)

        # Minibatch stddev
        if self.use_minibatch_std:
            x = self.minibatch_std(x)

        # Final conv
        x = self.final_conv(x)
        x = F.leaky_relu(x, negative_slope=0.2)

        # Flatten and classify
        x = x.view(x.shape[0], -1)
        x = self.final_linear(x)

        return x


def get_model(pretrained: bool = False, **kwargs) -> StyleGAN2Discriminator:
    """Factory function to create StyleGAN2Discriminator."""
    model = StyleGAN2Discriminator(**kwargs)
    if pretrained:
        # TODO: Load pretrained weights if available
        pass
    return model


if __name__ == "__main__":
    print("Testing StyleGAN2Discriminator...")

    model = StyleGAN2Discriminator()
    print(f"Model:\n{model}")

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # Test forward pass
    x = torch.randn(2, 3, 256, 256)
    with torch.no_grad():
        out = model(x)

    print(f"\nInput shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Output: {out}")

    assert out.shape == torch.Size([2, 1]), f"Expected [2, 1], got {out.shape}"
    print("\n✓ All tests passed!")