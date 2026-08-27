"""StyleGAN2 Generator for synthetic face generation."""

import torch
import torch.nn as nn
import torch.nn.functional as F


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


class PixelNorm(nn.Module):
    """Pixel-wise feature vector normalization."""

    def __init__(self, epsilon: float = 1e-8) -> None:
        super().__init__()
        self.epsilon = epsilon

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(torch.mean(x ** 2, dim=1, keepdim=True) + self.epsilon)


class MappingNetwork(nn.Module):
    """Mapping network: z (512) -> w (512) with 8 layers."""

    def __init__(
        self,
        z_dim: int = 512,
        w_dim: int = 512,
        num_layers: int = 8,
        lr_mul: float = 0.01,
    ) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.w_dim = w_dim
        self.num_layers = num_layers
        self.lr_mul = lr_mul

        layers = []
        for i in range(num_layers):
            in_dim = z_dim if i == 0 else w_dim
            out_dim = w_dim
            layers.append(
                EqualizedLinear(in_dim, out_dim, bias=True)
            )
            if i < num_layers - 1:
                layers.append(nn.LeakyReLU(negative_slope=0.2))
        self.net = nn.Sequential(*layers)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, EqualizedLinear):
                nn.init.normal_(m.weight, mean=0.0, std=1.0)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = PixelNorm()(z)
        return self.net(x)


class ModulatedConv2d(nn.Module):
    """Modulated Convolution (StyleGAN2)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        w_dim: int = 512,
        demodulate: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.demodulate = demodulate

        self.weight = nn.Parameter(
            torch.randn(out_channels, in_channels, kernel_size, kernel_size)
        )
        self.modulation = EqualizedLinear(w_dim, in_channels, bias=True)
        self.modulation.bias.data.fill_(1.0)

    def forward(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        demodulate: Optional[bool] = None,
    ) -> torch.Tensor:
        batch, in_channels, height, width = x.shape

        style = self.modulation(w)
        weight = self.weight.unsqueeze(0)
        weight = weight * style.view(batch, 1, in_channels, 1, 1)

        if demodulate is None:
            demodulate = self.demodulate
        if demodulate:
            dcoefs = (weight ** 2).sum(dim=[2, 3, 4]) ** 0.5 + 1e-8
            weight = weight / dcoefs.view(batch, self.out_channels, 1, 1, 1)

        weight = weight.view(batch * self.out_channels, in_channels, self.kernel_size, self.kernel_size)
        x = x.view(1, batch * in_channels, height, width)
        x = F.conv2d(x, weight, padding=self.kernel_size // 2, groups=batch)
        x = x.view(batch, self.out_channels, height, width)

        return x


class NoiseInjection(nn.Module):
    """Add learned per-channel noise."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        if noise is None:
            batch, _, height, width = x.shape
            noise = torch.randn(batch, 1, height, width, device=x.device, dtype=x.dtype)
        return x + self.weight.view(1, -1, 1, 1) * noise


class ToRGB(nn.Module):
    """Convert features to RGB output."""

    def __init__(self, in_channels: int, w_dim: int = 512) -> None:
        super().__init__()
        self.modulated_conv = ModulatedConv2d(in_channels, 3, 1, w_dim, demodulate=False)
        self.bias = nn.Parameter(torch.zeros(3))

    def forward(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        skip: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.modulated_conv(x, w)
        x = x + self.bias.view(1, -1, 1, 1)
        if skip is not None:
            x = x + skip
        return x


class SynthesisBlock(nn.Module):
    """Single synthesis block (upsample + conv + noise + activation)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        w_dim: int = 512,
        img_size: int = 256,
    ) -> None:
        super().__init__()
        self.img_size = img_size

        self.num_conv = 2 if in_channels == out_channels else 1
        self.conv1 = ModulatedConv2d(in_channels, out_channels, 3, w_dim)
        self.noise1 = NoiseInjection(out_channels)
        self.act1 = nn.LeakyReLU(negative_slope=0.2)

        if self.num_conv == 2:
            self.conv2 = ModulatedConv2d(out_channels, out_channels, 3, w_dim)
            self.noise2 = NoiseInjection(out_channels)
            self.act2 = nn.LeakyReLU(negative_slope=0.2)

        self.to_rgb = ToRGB(out_channels, w_dim)

    def forward(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        skip: Optional[torch.Tensor] = None,
        noise_mode: str = "random",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.num_conv == 1:
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x = self.conv1(x, w)
            x = self.noise1(x)
            x = self.act1(x)
        else:
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x = self.conv1(x, w)
            x = self.noise1(x)
            x = self.act1(x)
            x = self.conv2(x, w)
            x = self.noise2(x)
            x = self.act2(x)

        rgb = self.to_rgb(x, w, skip)
        return x, rgb


class SynthesisNetwork(nn.Module):
    """StyleGAN2 Synthesis Network for 256x256 images."""

    def __init__(
        self,
        w_dim: int = 512,
        img_resolution: int = 256,
        img_channels: int = 3,
        channel_base: int = 32768,
        channel_max: int = 512,
    ) -> None:
        super().__init__()
        self.w_dim = w_dim
        self.img_resolution = img_resolution
        self.img_channels = img_channels

        # Calculate channels per resolution
        self.block_resolutions = [4 * 2**i for i in range(int(torch.log2(torch.tensor(img_resolution))) - 1)]
        channels = {}
        for res in self.block_resolutions:
            channels[res] = min(channel_base // res, channel_max)

        # Constant input
        self.const = nn.Parameter(torch.randn(1, channels[4], 4, 4))

        # First block (4x4 -> 8x8)
        self.num_ws = 0
        self.blocks = nn.ModuleDict()

        for i, res in enumerate(self.block_resolutions):
            in_channels = channels[res] if i == 0 else channels[self.block_resolutions[i - 1]]
            out_channels = channels[res]
            block = SynthesisBlock(in_channels, out_channels, w_dim, res)
            self.blocks[str(res)] = block
            self.num_ws += block.num_conv

        self.num_ws *= 2  # Two conv layers per block (except first)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (EqualizedConv2d, EqualizedLinear, ModulatedConv2d)):
                nn.init.normal_(m.weight, mean=0.0, std=1.0)
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        ws: torch.Tensor,
        noise_mode: str = "random",
        force_fp32: bool = False,
    ) -> torch.Tensor:
        batch = ws.shape[0]
        ws = ws.to(torch.float32) if force_fp32 else ws

        x = self.const.repeat(batch, 1, 1, 1)
        rgb = None

        ws_idx = 0
        for res, block in self.blocks.items():
            w = ws[:, ws_idx] if ws.ndim == 3 else ws
            ws_idx += 1

            x, rgb = block(x, w, skip=rgb, noise_mode=noise_mode)

        return rgb


class StyleGAN2Generator(nn.Module):
    """StyleGAN2 Generator: MappingNetwork + SynthesisNetwork."""

    def __init__(
        self,
        z_dim: int = 512,
        w_dim: int = 512,
        img_resolution: int = 256,
        img_channels: int = 3,
        mapping_layers: int = 8,
        channel_base: int = 32768,
        channel_max: int = 512,
    ) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.w_dim = w_dim
        self.img_resolution = img_resolution
        self.img_channels = img_channels

        self.mapping = MappingNetwork(z_dim, w_dim, mapping_layers)
        self.synthesis = SynthesisNetwork(
            w_dim, img_resolution, img_channels, channel_base, channel_max
        )

    def forward(
        self,
        z: torch.Tensor,
        noise_mode: str = "random",
        force_fp32: bool = False,
    ) -> torch.Tensor:
        ws = self.mapping(z)
        # Broadcast ws to match number of synthesis layers
        ws = ws.unsqueeze(1).repeat(1, self.synthesis.num_ws, 1)
        return self.synthesis(ws, noise_mode=noise_mode, force_fp32=force_fp32)

    def sample_latent(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Sample latent vectors z from standard normal distribution."""
        return torch.randn(batch_size, self.z_dim, device=device)


def load_pretrained_generator(
    checkpoint_path: str,
    device: torch.device,
    **kwargs,
) -> StyleGAN2Generator:
    """Load pretrained generator weights from checkpoint."""
    model = StyleGAN2Generator(**kwargs).to(device)
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def get_model(
    pretrained: bool = False,
    checkpoint_path: Optional[str] = None,
    device: Optional[torch.device] = None,
    **kwargs,
) -> StyleGAN2Generator:
    """Factory function to create StyleGAN2Generator."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = StyleGAN2Generator(**kwargs).to(device)

    if pretrained and checkpoint_path:
        state_dict = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state_dict)

    model.eval()
    return model


if __name__ == "__main__":
    from typing import Optional

    print("Testing StyleGAN2Generator...")

    device = torch.device("cpu")
    model = StyleGAN2Generator().to(device)
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    z = torch.randn(2, 512, device=device)
    with torch.no_grad():
        img = model(z)

    print(f"Input z shape: {z.shape}")
    print(f"Output image shape: {img.shape}")
    print(f"Output range: [{img.min():.3f}, {img.max():.3f}]")

    assert img.shape == torch.Size([2, 3, 256, 256]), f"Expected [2, 3, 256, 256], got {img.shape}"
    assert img.min() >= -1.0 and img.max() <= 1.0, "Images not in [-1, 1] range"

    print("\n✓ All tests passed!")