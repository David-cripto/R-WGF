"""R-WGF-Sinkhorn on the 3,072 pixel-channel simplices (Appendix B.3)."""
import hashlib
import math
from pathlib import Path

import torch
from torch.nn import functional as F

URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth"
SHA256 = "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"


def load_dino(device):
    path = Path(torch.hub.get_dir()) / "checkpoints" / URL.split("/")[-1]
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        torch.hub.download_url_to_file(URL, str(path), hash_prefix=SHA256)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"Unexpected DINOv2 checkpoint at {path}")
    return torch.load(path, weights_only=True, map_location=device)


def dino_stages(rgb, weights):
    """Frozen ViT-S/14 using Meta's original DINOv2 weights and patch interpolation.

    See github.com/facebookresearch/dinov2, revision 7764ea0. We retain the
    0.1 spatial interpolation offset and use PyTorch attention, as in training.
    """
    if weights is None:  # Small offline fixture for exercising the same map loss.
        yield F.avg_pool2d(rgb, 8).flatten(2).transpose(1, 2)
        return
    mean = rgb.new_tensor([0.485, 0.456, 0.406])[:, None, None]
    std = rgb.new_tensor([0.229, 0.224, 0.225])[:, None, None]
    images = F.interpolate(rgb, (224, 224), mode="bilinear", align_corners=False, antialias=True)
    patches = F.conv2d((images - mean) / std, weights["patch_embed.proj.weight"],
                       weights["patch_embed.proj.bias"], stride=14).flatten(2).transpose(1, 2)
    pos = weights["pos_embed"]
    grid = pos[:, 1:].reshape(1, 37, 37, 384).permute(0, 3, 1, 2)
    grid = F.interpolate(grid, scale_factor=16.1 / 37, mode="bicubic", align_corners=False)
    tokens = torch.cat([weights["cls_token"].expand(len(rgb), -1, -1), patches], dim=1)
    x = tokens + torch.cat([pos[:, :1], grid.flatten(2).transpose(1, 2)], dim=1)
    yield x[:, 1:]

    def linear(h, name):
        return F.linear(h, weights[name + ".weight"], weights[name + ".bias"])

    def norm(h, name):
        return F.layer_norm(h, (384,), weights[name + ".weight"], weights[name + ".bias"], eps=1e-6)

    for i in range(12):
        block = f"blocks.{i}."
        qkv = linear(norm(x, block + "norm1"), block + "attn.qkv")
        q, k, v = qkv.view(len(x), 257, 3, 6, 64).permute(2, 0, 3, 1, 4)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape_as(x)
        x = x + weights[block + "ls1.gamma"] * linear(attn, block + "attn.proj")
        hidden = F.gelu(linear(norm(x, block + "norm2"), block + "mlp.fc1"))
        x = x + weights[block + "ls2.gamma"] * linear(hidden, block + "mlp.fc2")
        if (i + 1) % 2 == 0:
            yield x[:, 1:]
    yield norm(x, "norm")[:, 1:]


def maps(rgb, weights):
    """Two RGB maps and seven maps per DINO stage, all shaped [B, positions, D]."""
    yield rgb.flatten(1)[:, None]
    yield (rgb.square().mean((2, 3)) + 1e-6).sqrt()[:, None]
    for patches in dino_stages(rgb, weights):
        batch, positions, channels = patches.shape
        side = math.isqrt(positions)
        yield patches
        for window in (side, 2, 4):
            n = side // window
            groups = patches.reshape(batch, n, window, n, window, channels)
            groups = groups.transpose(2, 3).reshape(batch, n * n, window * window, channels)
            mean = groups.mean(2)
            yield mean
            yield ((groups - mean[:, :, None]).square().mean(2) + 1e-6).sqrt()


def transport(cross, negative, query_variance, channels):
    """Independent cross and self couplings at each position, one scale per map."""
    radius2 = 2 * (query_variance.double() + negative.double().mean() + cross.double().mean()) / 3
    scale2 = (radius2.clamp_min(1e-6) / channels).sqrt().clamp_min(1e-3).square()
    log_kernel = -torch.stack([cross, negative]).double() / (0.05 * channels * scale2)
    log_mass = -math.log(cross.size(-1))
    v = torch.zeros_like(log_kernel[..., 0, :])
    for _ in range(10):
        u = log_mass - torch.logsumexp(log_kernel + v.unsqueeze(-2), dim=-1)
        v = log_mass - torch.logsumexp(log_kernel + u.unsqueeze(-1), dim=-2)
        shift = u.mean(-1, keepdim=True)
        u, v = u - shift, v + shift
    plans = (u.unsqueeze(-1) + log_kernel + v.unsqueeze(-2)).exp().float()
    plus, minus = plans / plans.sum(-1, keepdim=True).clamp_min(1e-30)
    return plus, minus, scale2


@torch.no_grad()
def feature_gradient(query, data, reference):
    """Gradient of cross minus self cost with the two couplings held fixed."""
    q, d, r = (x.transpose(0, 1) for x in (query, data, reference))
    costs = 0.5 * torch.cdist(q, torch.cat([d, r], 1)).square()
    variance = (query.square().sum(-1).mean(0) - query.mean(0).square().sum(-1)).mean()
    plus, minus, scale2 = transport(*costs.chunk(2, -1), variance, q.size(-1))
    gradient = q * (plus.sum(-1, True) - minus.sum(-1, True)) - plus @ d + minus @ r
    return gradient.transpose(0, 1) / (len(q) * scale2)


def covectors(p, reference, real, weights):
    """One categorical covector per map. Only the input of the frozen encoder needs gradients."""
    batch, sites, classes = p.shape
    x = p.clamp_min(1e-30).sqrt()
    r = reference.clamp_min(1e-30).sqrt()
    # Hellinger affinity to hard targets only uses the observed intensity per site.
    index = real[None, :, :, None].expand(batch, -1, -1, -1)
    chosen = x[:, None].expand(-1, batch, -1, -1).gather(-1, index)
    cross = 1 - chosen.squeeze(-1).sum(-1) / sites
    negative = 1 - x.flatten(1) @ r.flatten(1).T / sites
    variance = 1 - x.mean(0).square().sum() / sites
    plus, minus, scale2 = transport(cross, negative, variance, sites * classes)
    histogram = torch.zeros_like(x)
    histogram.scatter_add_(2, real.T.expand(batch, -1, -1), plus[:, None].expand(-1, sites, -1))
    yield ((minus @ r.flatten(1)).view_as(p) - histogram) / (2 * sites * x) / scale2
    del x, r, histogram, chosen

    # RMS of intensity-weighted Hellinger coordinates per channel.
    values = torch.linspace(0, 1, classes, device=p.device)
    squared = values.square()

    def rms(moment):
        return (moment.reshape(batch, 3, -1).mean(2) + 1e-6).sqrt()[:, None]

    moment = (p * squared).sum(-1).requires_grad_()
    query = rms(moment)
    grad = feature_gradient(query, rms(squared[real]), rms((reference * squared).sum(-1)))
    yield torch.autograd.grad(query, moment, grad)[0].unsqueeze(-1) * squared

    # Pull gradients back through expected RGB, one map at a time.
    rgb = (p * values).sum(-1).reshape(batch, 3, 32, 32).requires_grad_()
    supports = torch.cat([(reference * values).sum(-1), real.float() / 255]).view(-1, 3, 32, 32)
    for query, support in zip(maps(rgb, weights), maps(supports, weights), strict=True):
        ref, data = support.chunk(2)
        grad = feature_gradient(query, data, ref)
        image_grad, = torch.autograd.grad(query, rgb, grad, retain_graph=True)
        yield image_grad.reshape(batch, sites, 1) * values


def build_loss(device, tiny=False):
    weights = None if tiny else load_dino(device)

    def loss(log_probs, reference_log_probs, real_ids, rng):
        p = log_probs.detach().float().exp()
        reference = reference_log_probs.detach().float().exp()
        student = (log_probs.float().log_softmax(-1).exp() + 1e-8).sqrt()
        root_sum = torch.zeros_like(p)
        normalizer = 1 + p.size(-1) * 1e-8
        total = 0
        for count, g in enumerate(covectors(p, reference, real_ids.long(), weights), start=1):
            with torch.no_grad():
                # Fisher–Rao RMS is local to this map and microbatch.
                velocity = -p * (g - (p * g).sum(-1, keepdim=True))
                square = (velocity.square() / p.clamp_min(1e-30)).sum(-1)
                speed = square.double().mean().sqrt().clamp_min(1e-8).float()
                target = (torch.softmax(log_probs - 1e-5 * g / speed, -1) + 1e-8).sqrt()
                root_sum.add_(target)
                total += (target - student).square().sum(-1).mean()
        # All maps share a student. Differentiate their mean loss just once,
        # dropping the constant target-only term from the backward graph.
        mean_target = root_sum / count
        distance = student.square().sum(-1) - 2 * (student * mean_target).sum(-1)
        surrogate = (0.5 * distance.mean(-1) / normalizer).mean()
        return 0.5 * total / (count * normalizer) + (surrogate - surrogate.detach())

    return loss
