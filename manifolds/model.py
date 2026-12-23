"""One-step generators for the unconditional tasks in Section 5.4."""
import torch
from torch import nn

from . import geometry

# State dimension, hidden width and number of affine layers.
MODELS = {
    "proline": (2, 512, 4),
    "rna": (7, 512, 6),
    "fisher": (9, 512, 4),
    "swiss": (9, 1024, 8),
    "se3x4": (48, 512, 6),
}


def prior(task, n, device="cpu", rng=None):
    if task in geometry.TORI:
        return torch.rand(n, MODELS[task][0], device=device, generator=rng) * 2 * torch.pi
    if task in geometry.ROTATIONS:
        # Match Geomstats 2.6.0: correct only the determinant, not the QR diagonal.
        noise = torch.normal(0., 1., (n, 3, 3), generator=rng)
        q = torch.linalg.qr(noise).Q
        q[torch.linalg.det(q) < 0, :, -1] *= -1
        return q.to(device)
    r = geometry.quaternion_matrix(torch.randn(n, 4, 4, device=device, generator=rng))
    t = torch.randn(n, 4, 3, device=device, generator=rng)
    return geometry.pack(r, t)


class TimeLinear(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.linear = nn.Linear(inputs, outputs)
        self.t = nn.Linear(1, outputs, bias=False)
        self.r = nn.Linear(1, outputs, bias=False)
        nn.init.zeros_(self.t.weight)
        nn.init.zeros_(self.r.weight)

    def forward(self, x, r, t):
        return self.linear(x) + self.t(t) + self.r(r)


class TimeSwish(nn.Module):
    def __init__(self, width):
        super().__init__()

        def scale():
            return nn.Sequential(nn.Linear(1, 64), nn.Softplus(), nn.Linear(64, width), nn.Softplus())

        self.beta = scale()
        self.gamma = scale()

    def forward(self, x, r, t):
        return x * torch.sigmoid(x * (self.beta(t) - self.gamma(r)))


class Generator(nn.Module):
    def __init__(self, task):
        super().__init__()
        self.task = task
        dim, width, depth = MODELS[task]
        self.layers = nn.ModuleList([TimeLinear(dim, width)])
        for i in range(1, depth):
            self.layers.append(TimeSwish(width))
            self.layers.append(TimeLinear(width, dim if i == depth - 1 else width))

    def forward(self, z):
        x = z.flatten(1)
        r, t = x.new_zeros(len(z), 1), x.new_ones(len(z), 1)
        for layer in self.layers:
            x = layer(x, r, t)
        v = x.reshape_as(z)
        if self.task in geometry.ROTATIONS:
            # The rotation-only network predicts body coordinates.
            v = z @ geometry.skew(v)
        elif self.task == "se3x4":
            v = geometry.tangent(self.task, z, v)
        return geometry.exp(self.task, z, -v)
