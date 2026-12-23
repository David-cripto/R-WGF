"""Prepare the 2,000 ACRONYM objects used in the paper."""
import argparse
import hashlib
import random
import subprocess
import tempfile
from pathlib import Path

import torch

from manifolds.geometry import check_rotation, embed, pack

ROOT = Path("data/acronym")
NAMES_SHA = "ef97d12f78ce6d78645ccc7793d33fe0004a36e4de55cfd50ffef26dd16c4c60"


def selected_files(root):
    names = sorted(p.name for p in (root / "grasp").glob("*.h5"))
    if hashlib.sha256("\n".join(names).encode()).hexdigest() != NAMES_SHA:
        raise ValueError(f"Expected the 8,836 original ACRONYM HDF5 files in {root / 'grasp'}")
    indices = Path(__file__).with_name("indices.txt").read_text().split()
    return [names[int(i)] for i in indices]


def process_mesh(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        watertight = Path(tmp) / "watertight.obj"
        final = Path(tmp) / "model.obj"
        subprocess.run(["manifold", source, watertight, "-s"], check=True)
        subprocess.run(["simplify", "-i", watertight, "-o", final, "-m", "-r", "0.02"], check=True)
        final.replace(target)


def read_object(root, name, raw):
    import h5py
    from src.data.data_manager import GraspCache

    with h5py.File(root / "grasp" / name) as h5:
        mesh = Path(h5["object/file"][()].decode())
    if mesh.is_absolute() or ".." in mesh.parts or mesh.parts[0] != "meshes":
        raise ValueError(f"Unexpected mesh path in {name}")
    if not (root / mesh).is_file():
        if raw is None:
            raise FileNotFoundError(f"Missing {mesh}. Supply --raw with the ShapeNetSem OBJ directory.")
        process_mesh(raw / mesh.name, root / mesh)
    _, item, *_ = GraspCache.process_one_file((name, str(root), 32))
    poses = torch.as_tensor(item.transforms).float()
    sdf = torch.as_tensor(item.sdf).float()
    check_rotation(poses[:, :3, :3])
    if len(poses) < 32 or sdf.shape != (32, 32, 32) or not sdf.isfinite().all():
        raise ValueError(f"Invalid poses or SDF for {name}")
    return mesh.stem, dict(poses=pack(poses[:, :3, :3], poses[:, :3, 3]), sdf=sdf,
                           scale=float(item.normalization_scale), centroid=torch.tensor(item.centroid).float(),
                           mesh=str(mesh), mesh_scale=float(item.dataset_mesh_scale))


def variance(objects, train):
    """Median squared distance between distinct successful grasps of the same object."""
    rng = torch.Generator().manual_seed(42)
    counts = torch.randint(len(train), (65536,), generator=rng).bincount(minlength=len(train))
    distances = []
    for oid, count in zip(train, counts.tolist()):
        x = embed("grasp", objects[oid]["poses"].double())
        i = torch.randint(len(x), (count,), generator=rng)
        j = torch.randint(len(x) - 1, (count,), generator=rng)
        j += (j >= i).long()
        distances.append((x[i] - x[j]).square().sum(1))
    return torch.cat(distances).median().item()


def prepare(root, raw):
    objects = {}
    for i, name in enumerate(selected_files(root), 1):
        oid, obj = read_object(root, name, raw)
        objects[oid] = obj
        if i % 100 == 0:
            print(f"Prepared {i} objects", flush=True)
    if len(objects) != 2000:
        raise ValueError("Expected 2,000 distinct objects")
    ids = sorted(objects)
    random.Random(42).shuffle(ids)
    val, test, train = ids[:200], ids[200:400], ids[400:]
    t = torch.cat([objects[k]["poses"][:, 9:] for k in train])
    low, high = t.amin(0), t.amax(0)
    for obj in objects.values():
        poses = obj["poses"]
        poses[:, 9:] = 2 * (poses[:, 9:] - low) / (high - low) - 1
    return dict(objects=objects, train=train, val=val, test=test, low=low, high=high,
                variance=variance(objects, train))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT)
    p.add_argument("--raw", type=Path, help="Directory containing ShapeNetSem OBJ files")
    args = p.parse_args()
    data = prepare(args.data, args.raw)
    torch.save(data, args.data / "processed.pt")
    print(f"Kernel variance: {data['variance']:.6f}")
