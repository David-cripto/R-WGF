"""Generate angles, rotation matrices or four-pose configurations in one pass."""
import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file

from .model import Generator, MODELS, prior


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("task", choices=MODELS)
    parser.add_argument("--weights", type=Path, help="Defaults to outputs/<task>/final.safetensors")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def load_model(args):
    path = args.weights or Path("outputs") / args.task / "final.safetensors"
    model = Generator(args.task)
    model.load_state_dict(load_file(str(path)))
    return model.to(args.device).eval()


@torch.no_grad()
def sample(model, count, seed):
    # Draw on CPU so validation and test use the same fixed panels on every device.
    z = prior(model.task, count, rng=torch.Generator().manual_seed(seed))
    return model(z.to(next(model.parameters()).device))


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("samples.pt"))
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    samples = sample(load_model(args), args.samples, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(samples.cpu(), args.output)
    print(args.output, tuple(samples.shape))
