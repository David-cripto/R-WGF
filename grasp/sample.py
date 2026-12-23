"""Generate one-step grasps in physical coordinates for a test object."""
import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from manifolds.geometry import unpack
from .data import ROOT
from .model import build_model, generate, prior

METHODS = ("mmd", "sinkhorn", "kl")


def arguments(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--data", type=Path, default=ROOT)
    p.add_argument("--weights", type=Path, default=Path("outputs/grasp/final.safetensors"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, help="Override the test seed for this run")
    return p


def load(args):
    data = torch.load(args.data / "processed.pt", weights_only=True, mmap=True)
    model = build_model(args.device)
    model.load_state_dict(load_file(str(args.weights)))
    seed = args.seed
    if seed is None:
        with safe_open(str(args.weights), framework="pt") as f:
            meta = f.metadata() or {}
        if "method" not in meta or "seed" not in meta:
            raise ValueError("Pass --seed for weights without run metadata")
        seed = 2026111100 + 10 * METHODS.index(meta["method"]) + int(meta["seed"])
    return model.eval(), data, seed


@torch.inference_mode()
def samples(model, data, ids, seed, count=20, *, validation=False):
    # The paper used fresh FP64 priors cast to FP32 at test time.
    device = next(model.parameters()).device
    rng = np.random.RandomState(seed)
    generator = torch.Generator().manual_seed(seed)
    dtype = torch.float32 if validation else torch.float64
    low, high = data["low"].to(device), data["high"].to(device)
    for oid in ids:
        obj = data["objects"][oid]
        z = prior(count, "cpu", rng, dtype=dtype, generator=generator).float()
        r, t = unpack(generate(model, z.to(device), obj))
        world = 0.5 * (t + 1) * (high - low) + low + obj["centroid"].to(device)
        if not torch.isfinite(world).all():
            raise FloatingPointError("Non-finite translation")
        yield oid, r.cpu(), world.cpu()


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--object", type=int, default=0, help="Index in the test split")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path("grasps.npz"))
    args = parser.parse_args()
    model, data, seed = load(args)
    if args.samples < 1 or not 0 <= args.object < len(data["test"]):
        parser.error("Provide a positive sample count and a valid test object index")
    oid = data["test"][args.object]
    _, rotation, position = next(samples(model, data, [oid], seed, args.samples))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, object_id=oid, rotations=rotation.numpy(), translations=position.numpy())
    print(args.output)
