"""Evaluate one-step samples against the held-out test split."""
import json
import math
from pathlib import Path

import torch

from . import data, geometry
from .loss import distances
from .sample import arguments, load_model, sample


def mmd2(x, y, kernel):
    """Average over all ordered pairs, including the diagonal."""
    def mean(a, b):
        total = a.new_zeros((), dtype=torch.float64)
        for block in a.split(512):
            total += kernel(block, b).sum(dtype=torch.float64)
        return total / (len(a) * len(b))

    return mean(x, x) + mean(y, y) - 2 * mean(x, y)


def torus_kernel(x, y):
    delta = (x[:, None] - y).abs()
    wrapped = torch.minimum(delta, 2 * math.pi - delta)
    return (-wrapped.square()).exp().mean(-1)


def rotation_kernel(x, y):
    # Match the RMF evaluator's linear extension of arccos at ±0.999.
    cosine = (x.flatten(1) @ y.flatten(1).T - 1) / 2
    bounded = cosine.clamp(-0.999, 0.999)
    angle = bounded.acos() - (cosine - bounded) / math.sqrt(1 - 0.999**2)
    return (-angle.square()).exp()


@torch.no_grad()
def evaluate(model, real, *, validation=False):
    task = model.task
    generated = sample(model, len(real), 12345 if validation else 23456)
    real = real.to(generated)
    x = geometry.embed(task, generated).double()
    y = geometry.embed(task, real).double()
    variance = data.VARIANCE[task]
    joint = mmd2(x, y, lambda a, b: (-distances(a, b) / (2 * variance)).exp())
    scores = {"joint_mmd2": joint.item()}
    if task != "se3x4" and not validation:
        kernel = torus_kernel if task in geometry.TORI else rotation_kernel
        value = mmd2(generated, real, kernel).item()
        # The legacy kernel can give a negative estimate with no real square root.
        scores["mmd"] = math.sqrt(value) if value >= 0 else None
    return scores


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/manifolds"))
    args = parser.parse_args()
    model = load_model(args)
    _, _, test = data.load(args.task, args.data)
    print(json.dumps(evaluate(model, test), indent=2, allow_nan=False))
