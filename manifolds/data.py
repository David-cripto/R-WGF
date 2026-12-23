"""Fixed data splits and minibatches for the five unconditional manifold tasks."""
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch.nn.functional import normalize

from .geometry import hat, quaternion_matrix


# Median squared embedding distances for 65,536 distinct-index training pairs (seed 42).
VARIANCE = {
    "proline": 1.7970015969282884,
    "rna": 1.6306876204706249,
    "fisher": 3.0629107372035635,
    "swiss": 0.3099687490351434,
    "se3x4": 29.581588496729683,
}

SOURCE = "https://raw.githubusercontent.com/haolsun/Riemannian_MeanFlow/45d96bcd09a271ea3a770b2014865dabbac9eeeb/rmf/data"
SHA256 = {
    "top500/aggregated_angles.tsv": "2b4ade7b2433f812625c77c29fa06cf18f9fb188886ac8708e8a20afd42101db",
    "rna/aggregated_angles.tsv": "45aecd3f1289bd22efbaf760fe9e9fb32570e0a4f8d431ea2d00f04515065a9f",
    "raw/fisher24_train.npy": "727142127e79a5d262d3fd478b17d40b6d86ba1e1fc3e9ec56fcafeb69e73a6d",
    "raw/fisher24_test.npy": "c81220c27f8c596e9f43bc80ae60c76b9a6ce90ff6e00fb4a7785c916034094b",
}


def download(root, name):
    path = Path(root) / name
    if path.exists():
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != SHA256[name]:
                raise ValueError(f"Checksum mismatch for {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(f"{SOURCE}/{name}", str(path), hash_prefix=SHA256[name])
    return path


def angles(task, root):
    folder = "top500" if task == "proline" else "rna"
    with download(root, f"{folder}/aggregated_angles.tsv").open() as f:
        rows = csv.reader(f, delimiter="\t")
        if task == "proline":
            degrees = [row[1:3] for row in rows if row[3] == "Proline"]
        else:
            degrees = [row[2:] for row in rows]
    return torch.from_numpy(np.asarray(degrees, dtype=np.float32) % 360 * np.pi / 180)


def swiss_roll():
    """Rotate the positive y-axis onto directions along a noisy spiral."""
    rng = torch.Generator().manual_seed(42)
    t = 3 * torch.pi * (1 - torch.rand(40_000, generator=rng))
    x = t * t.cos() + 0.01 * torch.randn(t.shape, generator=rng)
    z = t * t.sin() + 0.01 * torch.randn(t.shape, generator=rng)
    direction = normalize(torch.stack((x, torch.full_like(x, 10), z), 1))
    axis = torch.linalg.cross(torch.tensor([[0., 1., 0.]]), direction)
    angle = direction[:, 1:2].clamp(-1, 1).acos()
    return Rotation.from_rotvec(normalize(axis) * angle).as_matrix()


def poses():
    """Four frames share a mode, global orientation and translation (Appendix B.8)."""
    w = torch.tensor([[0, 0, 0], [.55, .2, -.15], [-.25, .65, .2], [.2, -.2, .75]],
                     dtype=torch.float64).repeat(8, 1, 1)
    a = torch.tensor([[-.9, -.6, 0], [.9, -.6, 0], [0, .9, .2], [.2, .1, 1]],
                     dtype=torch.float64).repeat(8, 1, 1)
    for j in range(3):
        sign = (2 * ((torch.arange(8) >> j) & 1) - 1).double()
        w[:, j + 1, j] += .45 * sign
        a[:, j + 1, j] += .30 * sign

    rng = torch.Generator().manual_seed(20261108)

    def normal(*shape):
        return torch.randn(40_000, *shape, generator=rng, dtype=torch.float64)

    mode = torch.randint(8, (40_000,), generator=rng)
    global_rotation = quaternion_matrix(normal(4))
    shift = .6 * normal(1, 3)
    noise = torch.linalg.matrix_exp(hat(.12 * normal(4, 3)))
    rotation = global_rotation[:, None] @ torch.linalg.matrix_exp(hat(w))[mode] @ noise
    offset = (rotation @ a[mode, :, :, None]).squeeze(-1)
    translation = shift + offset + .12 * normal(4, 3)
    return torch.cat((rotation.flatten(-2), translation), -1).float()


def load(task, root=Path("data/manifolds")):
    if task in ("proline", "rna"):
        data = angles(task, root)
    elif task in ("fisher", "swiss"):
        if task == "fisher":
            files = ("raw/fisher24_train.npy", "raw/fisher24_test.npy")
            rotations = np.concatenate([np.load(download(root, f)) for f in files])
        else:
            rotations = swiss_roll()
        order = np.random.RandomState(0).permutation(len(rotations))
        data = torch.from_numpy(rotations[order[:40_000]]).float()
    elif task == "se3x4":
        data = poses()
    else:
        raise ValueError(f"Unknown dataset: {task}")
    order = torch.randperm(len(data), generator=torch.Generator().manual_seed(42))
    n = len(data) // 10
    return data[order].split((len(data) - 2 * n, n, n))


def batches(train, task, batch, seed, start=0):
    repeats = {"proline": 18, "rna": 14}.get(task, 1)
    size = len(train) * repeats
    if not 1 <= batch <= size:
        raise ValueError(f"Batch size must be between 1 and {size}")
    steps = size // batch
    epoch, skip = divmod(start, steps)
    while True:
        key = np.random.SeedSequence([seed, epoch]).generate_state(1)[0]
        order = torch.randperm(size, generator=torch.Generator().manual_seed(int(key)))
        for ids in order[:steps * batch].view(steps, batch)[skip:]:
            yield train[ids % len(train)]
        epoch, skip = epoch + 1, 0
