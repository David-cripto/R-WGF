"""One-step CIFAR-10 U-Net. Layer names follow the original EMA checkpoint."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def norm(channels):
    return nn.GroupNorm(min(channels // 4, 32), channels, eps=1e-6)


class Projection(nn.Module):
    """Pointwise linear map with the score_sde_pytorch NiN initialization."""
    def __init__(self, cin, cout, scale=0.1):
        super().__init__()
        bound = math.sqrt(6 * scale / (cin + cout))
        self.W = nn.Parameter((torch.rand(cin, cout) * 2 - 1) * bound)
        self.b = nn.Parameter(torch.zeros(cout))

    def forward(self, x):
        y = torch.einsum("bhwi,ik->bhwk", x.movedim(1, -1), self.W) + self.b
        return y.movedim(-1, 1)


class Attention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.GroupNorm_0 = norm(channels)
        self.NIN_0 = Projection(channels, channels)
        self.NIN_1 = Projection(channels, channels)
        self.NIN_2 = Projection(channels, channels)
        self.NIN_3 = Projection(channels, channels, scale=1e-10)

    def forward(self, x):
        h = self.GroupNorm_0(x)
        q, k, v = self.NIN_0(h), self.NIN_1(h), self.NIN_2(h)
        scores = torch.einsum("bchw,bcij->bhwij", q, k) * x.size(1) ** -0.5
        weights = scores.flatten(3).softmax(-1).view_as(scores)
        out = torch.einsum("bhwij,bcij->bchw", weights, v)
        return (x + self.NIN_3(out)) / math.sqrt(2)


class Residual(nn.Module):
    def __init__(self, cin, cout, time_dim):
        super().__init__()
        self.groupnorm0 = norm(cin)
        self.conv0 = nn.Conv2d(cin, cout, 3, padding=1)
        self.dense0 = nn.Linear(time_dim, cout)
        nn.init.zeros_(self.dense0.bias)
        self.groupnorm1 = norm(cout)
        self.dropout0 = nn.Dropout(0.1)
        self.conv1 = nn.Conv2d(cout, cout, 3, padding=1)
        self.nin = Projection(cin, cout) if cin != cout else nn.Identity()

    def forward(self, x, time):
        h = self.conv0(F.silu(self.groupnorm0(x)))
        h = h + self.dense0(F.silu(time))[:, :, None, None]
        h = self.conv1(self.dropout0(F.silu(self.groupnorm1(h))))
        return (self.nin(x) + h) / math.sqrt(2)


class Resize(nn.Module):
    def __init__(self, channels, up):
        super().__init__()
        self.up = up
        self.conv = nn.Conv2d(channels, channels, 3, stride=1 if up else 2, padding=int(up))

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2) if self.up else F.pad(x, (0, 1, 0, 1)))


class UNet(nn.Module):
    def __init__(self, width=128, blocks=2):
        super().__init__()
        time_dim = 4 * width
        self.temb_modules = nn.ModuleList([nn.Linear(width, time_dim), nn.Linear(time_dim, time_dim)])
        for layer in self.temb_modules:
            nn.init.zeros_(layer.bias)
        self.input_conv = nn.Conv2d(3, width, 3, padding=1)
        levels = [width, 2 * width, 2 * width, 2 * width]
        c, skips = width, [width]
        self.downsampling_modules = nn.ModuleList()
        for i, out in enumerate(levels):
            for _ in range(blocks):
                self.downsampling_modules.append(Residual(c, out, time_dim))
                c = out
                skips.append(c)
                if i == 1:
                    self.downsampling_modules.append(Attention(c))
            if i < len(levels) - 1:
                self.downsampling_modules.append(Resize(c, up=False))
                skips.append(c)

        self.middle_modules = nn.ModuleList([Residual(c, c, time_dim), Attention(c), Residual(c, c, time_dim)])
        self.upsampling_modules = nn.ModuleList()
        for i in reversed(range(len(levels))):
            for _ in range(blocks + 1):
                self.upsampling_modules.append(Residual(c + skips.pop(), levels[i], time_dim))
                c = levels[i]
                if i == 1:
                    self.upsampling_modules.append(Attention(c))
            if i:
                self.upsampling_modules.append(Resize(c, up=True))
        self.output_modules = nn.ModuleList([norm(c), nn.Conv2d(c, 6, 3, padding=1)])

    def forward(self, x):
        # The one-step source always uses alpha=0.001.
        half = self.temb_modules[0].in_features // 2
        freq = torch.arange(half, device=x.device, dtype=torch.float32)
        sigma = -torch.full((len(x), 1), 0.001, device=x.device).log()
        phase = sigma * 1000 * (freq * (-math.log(10000) / (half - 1))).exp()
        time = self.temb_modules[0](torch.cat([phase.sin(), phase.cos()], 1))
        time = self.temb_modules[1](F.silu(time))

        h = self.input_conv(x)
        skips = [h]
        for layer in self.downsampling_modules:
            h = layer(h, time) if isinstance(layer, Residual) else layer(h)
            if isinstance(layer, Attention):
                skips[-1] = h
            else:
                skips.append(h)
        for layer in self.middle_modules:
            h = layer(h, time) if isinstance(layer, Residual) else layer(h)
        for layer in self.upsampling_modules:
            if isinstance(layer, Residual):
                h = layer(torch.cat([h, skips.pop()], 1), time)
            else:
                h = layer(h)

        # Discretized logistic with scale bounded to [0.5, 8] intensity bins.
        offset, scale = self.output_modules[1](F.silu(self.output_modules[0](h))).chunk(2, dim=1)
        mu = (x + offset).tanh().reshape(len(x), -1, 1)
        inv = 128 / (0.5 + 7.5 * scale.float().sigmoid().reshape_as(mu))
        bins = torch.linspace(-1 + 1/256, 1 - 1/256, 256, device=x.device)
        left = F.logsigmoid((bins - 1/256 - mu) * inv)
        right = F.logsigmoid((bins + 1/256 - mu) * inv)
        return (right + torch.log1p(-(left - right).exp() + 1e-6)).log_softmax(-1)


def build_model(tiny=False):
    return UNet(width=8, blocks=1) if tiny else UNet()


def draw(model, count, rng):
    z = torch.randn(count, 3, 32, 32, generator=rng, device=next(model.parameters()).device)
    # Preserve the original conversion through continuous pixel coordinates.
    with torch.autocast(z.device.type, enabled=False):
        return model((z + 1) - 1)
