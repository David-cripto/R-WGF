"""One generator, a frozen feature network and one R-WGF-Sinkhorn update."""
import argparse
import copy
import hashlib
import json
import os
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch.nn.parallel import DistributedDataParallel

import data
from evaluate import metric, validate
from sample import generator


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["lm1b", "cifar10"])
    p.add_argument("--data", type=Path, help="Packed LM1B training directory or CIFAR-10 download root")
    p.add_argument("--out", type=Path)
    p.add_argument("--steps", type=int, help="Total optimizer updates, including any resumed steps")
    p.add_argument("--batch", type=int, default=64, help="One local transport block")
    p.add_argument("--global-batch", type=int, default=8192)
    p.add_argument("--val-every", type=int, default=500)
    p.add_argument("--val-samples", type=int)
    p.add_argument("--reference", type=Path, help="CIFAR-10 Inception statistics")
    p.add_argument("--resume", action="store_true", help="Resume from OUT/last.pt")
    p.add_argument("--flm", type=Path, help="Local LM1B initialization instead of the Hub")
    p.add_argument("--bert", type=Path, help="Local BERT-large directory instead of the Hub")
    args = p.parse_args(argv)
    text = args.task == "lm1b"
    if args.data is None:
        args.data = Path("data/lm1b_train_bs128_wrapped.dat" if text else "data")
    args.reference = args.reference or args.data / "cifar10-fid.npz"
    args.out = args.out or Path("outputs") / args.task
    if args.steps is None:
        args.steps = 15500 if text else 300000
    if args.val_samples is None:
        args.val_samples = 128 if text else 5000
    if min(args.steps, args.val_samples, args.val_every) < 1 or not 2 <= args.batch <= 64:
        p.error("Use positive step and validation counts and a local batch between 2 and 64")
    if not text and args.val_samples < 10:
        p.error("CIFAR-10 Inception Score requires at least 10 samples")
    return args


def lm_seed(rank, step, micro, stream, block=0):
    # Same independent noise, dropout, FIFO and categorical streams as the paper.
    key = f"wflow_ot64_v5:1:{rank}:{step}:{micro}:{stream}:{block}"
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "big") % (2**63 - 1)


def objective(net, model, loss_fn, real, bank, task, rank, step, micro, accum):
    """Use the live network for both draws. Only the query receives gradients."""
    device, count = real.device, len(real)
    draw = generator(task).draw
    if task == "cifar10":
        seed = 1 + 10_000_019 * (step * accum + micro) + 1_000_003 * (rank + 1)
        torch.manual_seed(seed)
        live = draw(net, count, torch.Generator(device=device).manual_seed(seed))
        with torch.no_grad():
            reference = draw(model, count, torch.Generator(device=device).manual_seed(seed + 97))
        return loss_fn(live, reference, real, None), bank

    def rng(stream):
        return torch.Generator(device=device).manual_seed(lm_seed(rank, step, micro, stream))

    if not ((real[:, 0] == 101) & (real[:, -1] == 101)).all():
        raise ValueError("Packed LM1B rows must begin and end with [CLS]")
    bank = torch.cat((bank, real))[-2048:]
    real = bank[torch.randperm(len(bank), device=device, generator=rng(3))[:count]]
    with torch.no_grad():
        torch.manual_seed(lm_seed(rank, step, micro, 1002, -1))
        reference = draw(model, count, rng(2))
    torch.manual_seed(lm_seed(rank, step, micro, 1001, -1))
    live = draw(net, count, rng(1))
    return loss_fn(live, reference, real, (rng(4), rng(5))), bank


def train(args, *, tiny=False, dataset=None):
    text = args.task == "lm1b"
    rank, world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    accum, remainder = divmod(args.global_batch, args.batch * world)
    if not accum or remainder:
        raise ValueError("Global batch must be divisible by batch × world size")
    args.out.mkdir(parents=True, exist_ok=True)
    last = args.out / "last.pt"
    if not args.resume and (last.exists() or any(args.out.glob("*.safetensors"))):
        raise FileExistsError(f"Found weights in {args.out}. Use --resume or choose a new --out.")
    if dataset is None:
        dataset = data.lm1b(args.data) if text else data.cifar10(args.data)

    torch.manual_seed(1)
    task = generator(args.task)
    model = task.build_model(tiny=tiny)
    if text and not tiny and not args.resume:
        from huggingface_hub import hf_hub_download
        flm = args.flm or hf_hub_download("david3684/FLM-B-LM1B", "model.safetensors",
                                        revision="cd0ca433d11d9392494de8122f3b63cc996fd4ce")
        task.initialize(model, flm)
    model.to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    lr, warmup = (3e-5, 750) if text else (3e-4, 5000)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0)
    layout = (args.task, args.batch, args.global_batch, world)
    start, best = 0, float("inf")
    if args.resume:
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["layout"] != layout:
            raise ValueError("Resume with the original task, batch sizes and world size")
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["optimizer"])
        start, best = state["step"], state["best"]
        del state
    if args.steps <= start:
        raise ValueError("--steps must exceed the last completed step")
    net = model
    if world > 1:
        net = DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None)
    if text:
        from lm1b.loss import build_loss
        loss_fn = build_loss(device, tiny=tiny, teacher_path=args.bert)
    else:
        from cifar10.loss import build_loss
        loss_fn = build_loss(device, tiny=tiny)
    if rank == 0:
        scorer = metric(args.task, device, args.reference, tiny=tiny)

    # Rebuild the local queue from the same shuffled batches on resume.
    # The paper reset it once, after update 3,000.
    since_reset = start - 3000 if start >= 3000 else start
    replay = min(since_reset * accum, (2048 + args.batch - 1) // args.batch) if text else 0
    stream = data.batches(dataset, args.batch, rank, world, start * accum - replay,
                          text=text, accum=accum)
    bank = torch.empty(0, 128, dtype=torch.long, device=device)
    if replay:
        bank = torch.cat([next(stream) for _ in range(replay)])[-2048:].to(device).long()
    for step in range(start, args.steps):
        if text and step == 3000:
            bank = bank[:0]
        opt.zero_grad(set_to_none=True)
        total = torch.zeros((), device=device)
        for micro in range(accum):
            real = next(stream).to(device).long()
            sync = world == 1 or micro + 1 == accum
            with nullcontext() if sync else net.no_sync():
                loss, bank = objective(net, model, loss_fn, real, bank, args.task, rank, step, micro, accum)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss")
                (loss / accum).backward()
            total += loss.detach() / accum
            del loss

        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = lr * min(step / warmup, 1)
        opt.step()
        done = step + 1
        decay = min(0.9999, (1 + done) / (10 + done))
        with torch.no_grad():
            for avg, param in zip(ema.parameters(), model.parameters(), strict=True):
                avg.sub_((1 - decay) * (avg - param))
        if world > 1:
            dist.all_reduce(total)
        if rank == 0 and (done <= start + 3 or done % 50 == 0 or done == args.steps):
            print(f"step={done} loss={total.item()/world:.8g} grad_norm={norm.item():.7g}", flush=True)
        if done % args.val_every and done != args.steps:
            continue
        if rank == 0:
            scores = validate(args.task, ema, scorer, args.val_samples, tiny=tiny)
            print(json.dumps({"step": done, **scores}, allow_nan=False), flush=True)
            score = scores["gen_ppl" if text else "fid"]
            if score < best:
                best = float(score)
                save_file(ema.state_dict(), args.out / "best.safetensors", metadata={"step": str(done)})
            if done == args.steps:
                save_file(ema.state_dict(), args.out / "final.safetensors", metadata={"step": str(done)})
            torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), ema=ema.state_dict(),
                            step=done, best=best, layout=layout), args.out / "last.tmp")
            (args.out / "last.tmp").replace(last)
        if world > 1:
            dist.barrier()


if __name__ == "__main__":
    args = arguments()
    if "LOCAL_RANK" in os.environ:
        if torch.cuda.is_available():
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    try:
        train(args)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
