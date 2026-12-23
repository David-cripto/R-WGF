"""Train a one-step R-WGF generator on a single GPU or CPU."""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from . import data
from .evaluate import evaluate
from .loss import rwgf_loss
from .model import Generator, MODELS, prior


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=MODELS)
    parser.add_argument("--method", choices=["sinkhorn", "mmd", "kl"], default="sinkhorn")
    parser.add_argument("--data", type=Path, default=Path("data/manifolds"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--val-every", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.out = args.out or Path("outputs") / args.task
    if args.seed < 0 or min(args.steps, args.val_every, args.batch) < 1:
        parser.error("Use a nonnegative seed and positive step and batch counts")
    return args


def train(args):
    task, device = args.task, torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    last = args.out / "last.pt"
    if not args.resume and (last.exists() or any(args.out.glob("*.safetensors"))):
        raise FileExistsError(f"Found weights in {args.out}. Use --resume or choose a new --out.")

    train_data, val, _ = data.load(task, args.data)
    torch.manual_seed(args.seed)
    model = Generator(task).to(device)
    lr = 5e-4 if task == "swiss" else 1e-4
    decay = 1e-2 if task == "rna" else 1e-3
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20_000, eta_min=1e-6)

    start, best = 0, float("inf")
    setup = (task, args.method, args.seed, args.batch, device.type)
    if args.resume:
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["setup"] != setup or state["step"] >= args.steps:
            raise ValueError("Keep the original settings and set --steps above the saved step")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start, best = state["step"], state["best"]
        torch.set_rng_state(state["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        del state

    batches = data.batches(train_data, task, args.batch, args.seed, start)
    for step in range(start + 1, args.steps + 1):
        real = next(batches).to(device)
        optimizer.zero_grad(set_to_none=True)
        query = model(prior(task, args.batch, device))
        with torch.no_grad():
            reference = model(prior(task, args.batch, device))
        loss = rwgf_loss(task, query, real, reference, args.method, data.VARIANCE[task])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at step {step}")
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step == start + 1 or step % 50 == 0 or step == args.steps:
            print(f"step={step} loss={loss.item():.8g}", flush=True)
        if step % args.val_every and step != args.steps:
            continue

        scores = evaluate(model, val, validation=True)
        print(json.dumps({"step": step, **scores}, allow_nan=False), flush=True)
        score = float(torch.tensor(scores["joint_mmd2"], dtype=torch.float32))
        if score < best:
            best = score
            save_file(model.state_dict(), args.out / "best.safetensors")
        if step == args.steps:
            save_file(model.state_dict(), args.out / "final.safetensors")
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(), step=step, best=best, setup=setup,
                        rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None),
                   args.out / "last.tmp")
        (args.out / "last.tmp").replace(last)


if __name__ == "__main__":
    train(arguments())
