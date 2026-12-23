"""PairFlow CIFAR-10 FID and Inception Score on flattened CHW images."""
from pathlib import Path

import numpy as np
import torch
from pytorch_image_generation_metrics.core import (
    calculate_frechet_inception_distance, calculate_inception_score,
)
from pytorch_image_generation_metrics.inception import InceptionV3


@torch.inference_mode()
def _features(ids, model, device):
    # Extract on the caller's rank only. The package's distributed wrapper
    # would require the other training ranks to enter its collectives.
    feats, probs = [], []
    for batch in ids.split(50):
        x = batch.reshape(-1, 3, 32, 32).float().div_(255).to(device)
        if model is None:  # Offline tests use RGB means in place of Inception.
            f = x.mean((2, 3))
            p = f.softmax(-1)
        else:
            f, p = model(x)
        feats.append(f.flatten(1).cpu().numpy())
        probs.append(p.cpu().numpy())
    return np.concatenate(feats).astype(np.float64), np.concatenate(probs).astype(np.float64)


def prepare_reference(ids, path, device):
    """Save the training split statistics, including horizontal flips."""
    images = ids.reshape(-1, 3, 32, 32)
    if len(images) == 50_000:
        images = torch.cat((images, images.flip(-1)))
    if len(images) != 100_000 or images.dtype != torch.uint8:
        raise ValueError("Expected the original or augmented uint8 CIFAR-10 training set")
    model = InceptionV3([3, 4]).to(device).eval()
    feats, _ = _features(images, model, device)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, mu=feats.mean(0), sigma=np.cov(feats, rowvar=False))


def build_metric(device, tokenizer=None, reference=None, tiny=False):
    """Use the same Inception blocks, NumPy covariance and SciPy FID as Table 3."""
    if tiny:
        model, mean, cov = None, np.full(3, 0.5), np.eye(3) / 12
    else:
        with np.load(reference, allow_pickle=False) as stats:
            mean, cov = stats["mu"], stats["sigma"]
        model = InceptionV3([3, 4]).to(device).eval()

    def evaluate(ids):
        if len(ids) < (2 if tiny else 10):
            raise ValueError("Need at least two test images or ten images for full Inception Score")
        feats, probs = _features(ids, model, device)
        score, _ = calculate_inception_score(probs, splits=1 if tiny else 10, use_torch=False)
        fid = calculate_frechet_inception_distance(feats, mean, cov, use_torch=False)
        if not np.isfinite([fid, score]).all():
            raise ValueError("Non-finite FID or Inception Score")
        return {"fid": fid, "is_mean": score}

    return evaluate
