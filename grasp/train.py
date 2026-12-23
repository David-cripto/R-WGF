"""Train a conditional grasp generator on ACRONYM for ten epochs."""
import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from manifolds.loss import rwgf_loss
from .data import ROOT
from .evaluate import evaluate
from .model import build_model, generate, prior
from .sample import METHODS


def batches(data, seed, epoch):
    """Shuffle poses per object, then shuffle the groups of 32 across objects."""
    rng = torch.Generator().manual_seed(seed * 1_000_003 + epoch)
    groups = []
    for oid in sorted(data["train"]):
        n = len(data["objects"][oid]["poses"])
        order = torch.randperm(n, generator=rng)
        padded = order[torch.arange((n + 31) // 32 * 32) % n]
        groups.extend((oid, rows) for rows in padded.split(32))
    order = torch.randperm(len(groups), generator=rng).tolist()
    order += [order[i % len(order)] for i in range(-len(order) % 8)]
    return [[groups[k] for k in order[i:i+8]] for i in range(0, len(order), 8)]


def train(args):
    data = torch.load(args.data / "processed.pt", weights_only=True, mmap=True)
    args.out.mkdir(parents=True, exist_ok=True)
    last = args.out / "last.pt"
    if not args.resume and (last.exists() or any(args.out.glob("*.safetensors"))):
        raise FileExistsError("Use --resume or change --out")
    rng = np.random.RandomState(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model = build_model(device)
    noise = torch.Generator(device=device)
    noise.set_state(torch.cuda.get_rng_state(device) if device.type == "cuda" else torch.get_rng_state())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=3e-9)
    per_epoch = len(batches(data, args.seed, 0))
    total = 10 * per_epoch
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=1e-4, total_steps=total, pct_start=0.1, anneal_strategy="linear",
        div_factor=3, final_div_factor=float("inf"))
    meta = dict(method=args.method, seed=str(args.seed))
    start, best = 0, -1.0
    if args.resume:
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["meta"] != meta or state["scheduler"]["total_steps"] != total:
            raise ValueError("Resume with the same method, seed and dataset")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        rng.set_state(state["rng"])
        noise.set_state(state["noise"])
        start, best = state["step"], state["best"]
    stop = total if args.steps is None else args.steps
    if not start < stop <= total:
        raise ValueError(f"--steps must be in [{start + 1}, {total}]")

    for step in range(start, stop):
        epoch, offset = divmod(step, per_epoch)
        if step == start or offset == 0:
            groups = batches(data, args.seed, epoch)
        opt.zero_grad(set_to_none=True)
        mean = 0.0
        for oid, rows in groups[offset]:
            obj = data["objects"][oid]
            real = obj["poses"][rows].to(device)
            query = generate(model, prior(256, device, rng, generator=noise), obj)
            with torch.no_grad():
                ref = generate(model, prior(256, device, rng, generator=noise), obj)
            loss = rwgf_loss("grasp", query, real, ref, args.method, data["variance"])
            (loss / 8).backward()
            mean += loss.detach() / 8
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        done = step + 1
        if done == 1 or done % 100 == 0 or done == stop:
            print(f"step={done} loss={mean.item():.8g}", flush=True)
        if done % per_epoch == 0:
            scores = evaluate(model.eval(), data, args.data, 12345, "val")
            model.train()
            print(f"epoch={epoch+1} {scores}", flush=True)
            if scores["success_at20"] > best:
                best = scores["success_at20"]
                save_file(model.state_dict(), args.out / "best.safetensors", metadata=meta)
        if done % 100 == 0 or done % per_epoch == 0 or done == stop:
            name, keys, *rest = rng.get_state()
            torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), scheduler=scheduler.state_dict(),
                            rng=(name, keys.tolist(), *rest), noise=noise.get_state(), step=done, best=best,
                            meta=meta), last.with_suffix(".tmp"))
            last.with_suffix(".tmp").replace(last)
    save_file(model.state_dict(), args.out / "final.safetensors", metadata=meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=Path("outputs/grasp"))
    p.add_argument("--method", choices=METHODS, default="sinkhorn")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, help="Stop after this total number of updates")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--resume", action="store_true")
    train(p.parse_args())
