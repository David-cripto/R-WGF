"""Measure Success@20 and per-grasp success with the RMF collision evaluator."""
import json

from .sample import arguments, load, samples


def evaluate(model, data, root, seed, split="test"):
    from src.core.visualize import check_collision

    ids = data[split]
    objects = grasps = 0
    for oid, r, t in samples(model, data, ids, seed, validation=split == "val"):
        obj = data["objects"][oid]
        collision, _, _, inside = check_collision(r, t, str(root / obj["mesh"]), obj["mesh_scale"])
        good = [not c and bool(g) for c, g in zip(collision, inside, strict=True)]
        if len(good) != 20:
            raise ValueError("Expected 20 collision checks per object")
        objects += any(good)
        grasps += sum(good)
    return {"success_at20": objects / len(ids), "per_grasp_success": grasps / (20 * len(ids))}


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    model, data, seed = load(args)
    print(json.dumps(evaluate(model, data, args.data, seed), indent=2))
