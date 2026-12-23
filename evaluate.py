"""Score the EMA generator using the paper's argmax decoding protocol."""
import json
import math
import torch
from pathlib import Path
from statistics import mean, stdev

from sample import arguments, load_model, sample, tokenizer


def metric(task, device, reference, tiny=False):
    if task == "lm1b":
        from lm1b.metrics import build_metric
        return build_metric(device, tokenizer=None if tiny else tokenizer(), tiny=tiny)
    from cifar10.metrics import build_metric
    if not tiny and not Path(reference).is_file():
        raise FileNotFoundError(f"Missing FID statistics at {reference}. See the CIFAR-10 setup in README.md.")
    return build_metric(device, reference=reference, tiny=tiny)


@torch.no_grad()
def validate(task, ema, scorer, samples, *, tiny=False):
    """Training selects on 128 sequences or CIFAR-10 seed 1. Paper evaluation is separate."""
    if task == "lm1b":
        ids = sample(task, ema, samples, seed=32260860, batch_size=2)
        return scorer(ids, per_rank=2)
    if tiny or samples != 5000:
        return scorer(sample(task, ema, samples, seed=1, batch_size=64))
    # Reproduce the eight validation ranks, including the random numbers
    # consumed by the paired categorical decoder after each argmax batch.
    from cifar10.model import draw
    device = next(ema.parameters()).device
    panels = []
    for rank in range(8):
        rng = torch.Generator(device=device).manual_seed(1 + 1_000_003 * rank)
        batches = []
        for _ in range(math.ceil(625 / 64)):
            logp = draw(ema, 64, rng)
            batches.append(logp.argmax(-1).byte().cpu())
            torch.rand(logp.shape, dtype=logp.dtype, device=device, generator=rng)
        panels.append(torch.cat(batches)[:625])
    # The original IS splits followed the gather order of 8 ranks × 50 images.
    images = torch.cat(panels)
    ordered = [x.view(-1, 8, 3072).transpose(0, 1).flatten(0, 1) for x in images.split(400)]
    return scorer(torch.cat(ordered))


def evaluate(task, model, scorer, samples=None, batch=None, seed=None):
    text = task == "lm1b"
    n = samples if samples is not None else (1024 if text else 5000)
    size = batch if batch is not None else (16 if text else 500)
    seeds = [seed] if seed is not None else ([32260860] if text else range(2, 7))
    scores = {s: scorer(sample(task, model, n, s, size)) for s in seeds}
    result = dict(samples_per_seed=n, batch_size=size, scores=scores)
    if len(scores) > 1:
        for key in next(iter(scores.values())):
            values = [row[key] for row in scores.values()]
            result[key] = dict(mean=mean(values), std=stdev(values))
    return result


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--reference", type=Path, default=Path("data/cifar10-fid.npz"))
    args = parser.parse_args()
    model = load_model(args.task, args.weights, args.device)
    scorer = metric(args.task, args.device, args.reference)
    results = evaluate(args.task, model, scorer, args.samples, args.batch, args.seed)
    print(json.dumps(results, indent=2, allow_nan=False))
