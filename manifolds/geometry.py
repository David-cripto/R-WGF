"""Flat tori, rotations and products of rotations and translations."""
import math

import torch

TORI = ("proline", "rna")
ROTATIONS = ("fisher", "swiss")


def hat(v):
    x, y, z = v.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).unflatten(-1, (3, 3))


def skew(a):
    return (a - a.mT) / 2


def quaternion_matrix(q):
    """Convert a batch of Gaussian wxyz vectors to Haar rotations."""
    w, x, y, z = torch.nn.functional.normalize(q, dim=-1).unbind(-1)
    return torch.stack((
        1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w),
        2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w),
        2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y),
    ), -1).unflatten(-1, (3, 3))


@torch.no_grad()
def check_rotation(r):
    eye = torch.eye(3, device=r.device, dtype=r.dtype)
    orth = torch.linalg.matrix_norm(r.mT @ r - eye).max()
    det = (torch.linalg.det(r) - 1).abs().max()
    if not (torch.maximum(orth, det) <= 1e-4):
        raise FloatingPointError("Invalid rotation matrix")


def rotation_exp(r, v):
    """Rodrigues' formula in double precision, including the limit at zero."""
    a = skew(r.double().mT @ v.double())
    angle = torch.linalg.matrix_norm(a, keepdim=True) / math.sqrt(2)
    eye = torch.eye(3, device=r.device, dtype=a.dtype)
    step = eye + torch.sinc(angle / math.pi) * a
    step = step + 0.5 * torch.sinc(angle / (2 * math.pi)).square() * (a @ a)
    return (r.double() @ step).to(r.dtype)


def pack(r, t):
    return torch.cat((r.flatten(-2), t), -1)


def unpack(x):
    return x[..., :9].unflatten(-1, (3, 3)), x[..., 9:]


def translation_weight(task):
    return 7 / 3 if task == "grasp" else 1.0


def embed(task, x):
    if task in TORI:
        return torch.cat((x.cos(), x.sin()), -1)
    if task in ROTATIONS:
        return x.flatten(1) / math.sqrt(2)
    r, t = unpack(x)
    return pack(r / math.sqrt(2), t * math.sqrt(translation_weight(task))).flatten(1)


def tangent(task, x, v, *, gradient=False):
    """The rotation metric gives a factor of two only for raised gradients."""
    if task in TORI:
        return v
    r, a = (x, v) if task in ROTATIONS else (unpack(x)[0], unpack(v)[0])
    vr = r @ skew(r.mT @ a)
    if gradient:
        vr = 2 * vr
    if task in ROTATIONS:
        return vr
    vt = v[..., 9:] / translation_weight(task) if gradient else v[..., 9:]
    return pack(vr, vt)


def exp(task, x, v, *, teacher=False):
    if task in TORI:
        return (x + v) % (2 * math.pi)
    if task in ROTATIONS:
        if teacher:
            return x @ torch.linalg.matrix_exp(x.mT @ v)
        out = rotation_exp(x, v)
        check_rotation(out)
        return out
    r, t = unpack(x)
    vr, vt = unpack(v)
    out = rotation_exp(r, vr)
    check_rotation(out)
    return pack(out, t + vt)


def norm(task, x, v):
    if task in TORI:
        return torch.linalg.vector_norm(v, dim=-1)
    if task in ROTATIONS:
        return (0.5 * (x.mT @ v).square().sum((-2, -1))).sqrt()
    r, _ = unpack(x)
    vr, vt = unpack(v)
    rotation = 0.5 * (r.mT @ vr).square().sum((-2, -1))
    translation = translation_weight(task) * vt.square().sum(-1)
    return (rotation + translation).reshape(len(x), -1).sum(1).sqrt()


def rotation_distance2(r, s):
    # Teacher angles are at most 0.25 radians. atan2 stays accurate near zero.
    relative = r.mT @ s
    sine = torch.linalg.matrix_norm(skew(relative)) / math.sqrt(2)
    cosine = (relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    return torch.atan2(sine, cosine).square()


def distance2(task, x, target):
    if task in TORI:
        delta = target - x
        return torch.atan2(delta.sin(), delta.cos()).square().sum(-1)
    if task in ROTATIONS:
        return rotation_distance2(x, target)
    r, t = unpack(x)
    s, u = unpack(target)
    errors = rotation_distance2(r, s) + translation_weight(task) * (t - u).square().sum(-1)
    return errors.reshape(len(x), -1).sum(1)
