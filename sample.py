"""Sample with one generator pass. No feature network or external scorer is needed."""
import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file

LM1B = "kekchpek/R-WGF-Sinkhorn-LM1B"
REVISION = "4f666c16667f401e3178fdaa489513af0175fefa"


def generator(task):
    if task == "lm1b":
        from lm1b import model
    else:
        from cifar10 import model
    return model


def tokenizer():
    from transformers import BertTokenizer
    return BertTokenizer.from_pretrained("bert-base-uncased", revision="86b5e0934494bd15c9632b12f734a8a67f723594")


def load_model(task, weights, device, tiny=False):
    if weights is None:
        if task == "cifar10":
            raise ValueError("Pass the CIFAR-10 EMA file with --weights PATH")
        from huggingface_hub import hf_hub_download
        weights = hf_hub_download(LM1B, "model.safetensors", revision=REVISION)
    model = generator(task).build_model(tiny=tiny)
    model.load_state_dict(load_file(str(weights)), strict=True)
    return model.to(device).eval()


@torch.no_grad()
def sample(task, model, count, seed, batch_size):
    """LM1B uses one noise stream per panel. CIFAR-10 continues a single stream."""
    if count < 1 or batch_size < 1:
        raise ValueError("Sample count and batch size must be positive")
    device = next(model.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed)
    draw = generator(task).draw
    batches = []
    for i, start in enumerate(range(0, count, batch_size)):
        if task == "lm1b":
            rng.manual_seed(seed + i)
        logp = draw(model, min(batch_size, count - start), rng)
        if not torch.isfinite(logp.amax(-1)).all():
            raise FloatingPointError("Non-finite predictions")
        ids = logp.argmax(-1)
        batches.append((ids.byte() if task == "cifar10" else ids).cpu())
        del logp
    return torch.cat(batches)


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("task", choices=["lm1b", "cifar10"])
    parser.add_argument("--weights", type=Path, help="EMA safetensors. Defaults to the released LM1B weights.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--samples", type=int)
    parser.add_argument("--batch", type=int)
    return parser


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--output", type=Path, default=Path("samples.png"), help="CIFAR-10 image grid")
    args = parser.parse_args()
    text = args.task == "lm1b"
    model = load_model(args.task, args.weights, args.device)
    seed = args.seed if args.seed is not None else (32260860 if text else 2)
    n = args.samples if args.samples is not None else (1 if text else 8)
    ids = sample(args.task, model, n, seed, 8 if args.batch is None else args.batch)
    if text:
        for sentence in tokenizer().batch_decode(ids):
            print(sentence)
    else:
        from torchvision.utils import save_image
        args.output.parent.mkdir(parents=True, exist_ok=True)
        save_image(ids.reshape(-1, 3, 32, 32).float() / 255, args.output)
        print(args.output)
