"""CIFAR-10 in CHW order and fixed-length LM1B WordPiece sequences."""
import argparse
import re
from pathlib import Path

import torch


def cifar10(root, download=False):
    from torchvision.datasets import CIFAR10
    images = CIFAR10(str(root), train=True, download=download).data
    x = torch.from_numpy(images).permute(0, 3, 1, 2)
    return torch.cat((x, x.flip(-1))).flatten(1)


def lm1b(path):
    from datasets import load_from_disk
    dataset = load_from_disk(str(path)).with_format("torch", columns=["input_ids"])
    if dataset[0]["input_ids"].shape != (128,):
        raise ValueError("Expected packed length-128 LM1B training examples")
    return dataset


def batches(data, batch, rank, world, start, *, text, accum):
    """Shuffle each epoch, then shard complete batches without materializing the corpus."""
    # LM1B drops incomplete optimizer updates, CIFAR-10 drops incomplete batches.
    group = accum if text else 1
    steps = len(data) // (batch * world * group) * group
    if not steps:
        raise ValueError("Dataset is too small for one training batch")
    epoch, skip = divmod(start, steps)
    while True:
        order = torch.randperm(len(data), generator=torch.Generator().manual_seed(epoch + int(text)))
        order = order[:steps * world * batch].view(steps, batch, world)
        for idx in order[skip:, :, rank]:
            if isinstance(data, torch.Tensor):
                yield data[idx]
            else:
                yield data[idx.tolist()]["input_ids"]
        epoch += 1
        skip = 0


def lm1b_detokenizer(x):
    x = x.replace('http : / / ', 'http://')
    x = x.replace('https : / / ', 'https://')
    x = re.sub(r' \'(\w+)', r"'\1", x)
    x = re.sub(r' (\w+) \. ', r' \1. ', x)
    x = re.sub(r' (\w+) \.$', r' \1.', x)
    x = x.replace(' ? ', '? ')
    x = re.sub(r' \?$', '?', x)
    x = x.replace(' ! ', '! ')
    x = re.sub(r' \!$', '!', x)
    x = x.replace(' , ', ', ')
    x = x.replace(' : ', ': ')
    x = x.replace(' ; ', '; ')
    x = x.replace(' / ', '/')
    x = re.sub(r'\" ([^\"]+) \"', r'"\1"', x)
    x = re.sub(r'\' ([^\']+) \'', r"'\1'", x)
    x = re.sub(r'\( ([^\(\)]+) \)', r"(\1)", x)
    x = re.sub(r'\[ ([^\[\]]+) \]', r"[\1]", x)
    x = x.replace('$ ', '$')
    x = x.replace('£ ', '£')
    return x


def pack_lm1b(files, path, workers):
    from datasets import load_dataset
    from sample import tokenizer
    bert = tokenizer()

    def pack(batch):
        sentences = [lm1b_detokenizer(x) for x in batch["text"]]
        rows = bert(sentences, add_special_tokens=False, return_attention_mask=False,
                    return_token_type_ids=False)["input_ids"]
        # The original preprocessing used [CLS] for all three boundaries.
        tokens = [token for row in rows for token in row + [101]]
        return {"input_ids": [[101, *tokens[i:i + 126], 101]
                              for i in range(0, len(tokens) - 125, 126)]}

    lines = load_dataset("text", data_files=files, split="train")
    packed = lines.map(pack, batched=True, batch_size=1000, num_proc=workers, remove_columns=["text"])
    if not len(packed):
        raise ValueError("No complete LM1B sequences")
    packed.save_to_disk(str(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["lm1b", "cifar10"])
    parser.add_argument("files", nargs="*", help="LM1B training shards, one sentence per line")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    text = args.task == "lm1b"
    path = args.data / ("lm1b_train_bs128_wrapped.dat" if text else "cifar10-fid.npz")
    if path.exists():
        parser.error(f"Already present: {path}")
    if text:
        if not args.files:
            parser.error("Supply the LM1B training files")
        pack_lm1b(args.files, path, args.workers)
    else:
        from cifar10.metrics import prepare_reference
        prepare_reference(cifar10(args.data, download=True), path, "cuda" if torch.cuda.is_available() else "cpu")
    print(path)
