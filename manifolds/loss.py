"""R-WGF with separate real and current-model reference batches."""
import math

import torch

from . import geometry


def distances(x, y):
    return x.square().sum(1)[:, None] + y.square().sum(1)[None, :] - 2 * (x @ y.T)


def relax(old, optimum, eps, omega=1.9):
    """Fall back to a plain Sinkhorn update if over-relaxation loses dual ascent."""
    s = (optimum - old) / eps
    normal = (s + torch.expm1(-s)).mean()
    gain = (omega * s + torch.expm1(-s) - torch.expm1((omega - 1) * s)).mean()
    accept = torch.isfinite(gain) & (gain >= 0.5 * omega * (2 - omega) * normal.clamp_min(0))
    return torch.where(accept, old + omega * (optimum - old), optimum)


@torch.no_grad()
def sinkhorn(cost, eps=0.05, tol=1e-4, iterations=5000):
    """Balanced transport between two uniform measures, possibly of different sizes."""
    n, m = cost.shape
    log_a, log_b = -math.log(n), -math.log(m)
    c = cost / eps
    g = c.new_zeros(m)
    f = -eps * torch.logsumexp(log_b - c, 1)
    for i in range(iterations):
        g_star = -eps * torch.logsumexp((log_a + f / eps)[:, None] - c, 0)
        g = relax(g, g_star, eps)
        f_star = -eps * torch.logsumexp(log_b + g / eps - c, 1)
        row = ((log_a + (f - f_star) / eps).exp() - 1 / n).abs().sum()
        col = ((log_b + (g - g_star) / eps).exp() - 1 / m).abs().sum()
        if i == iterations - 1 or torch.maximum(row, col) <= tol:
            plan = (log_a + log_b + (f[:, None] + g) / eps - c).exp()
            row = (plan.sum(1) - 1 / n).abs().sum()
            col = (plan.sum(0) - 1 / m).abs().sum()
            if torch.maximum(row, col) <= tol:
                return plan
        f = relax(f, f_star, eps)
        shift = f.mean()
        f, g = f - shift, g + shift
    raise RuntimeError(f"Sinkhorn failed to converge after {iterations} iterations")


def field(task, query, real, reference, method, variance):
    """Differentiate only the query locations. Each chunk sees both full banks."""
    x = query.detach()
    y = geometry.embed(task, real.detach())
    z = geometry.embed(task, reference.detach())
    if method == "sinkhorn":
        q = geometry.embed(task, x)
        cross = sinkhorn(distances(q, y) / variance)
        repulsion = sinkhorn(distances(q, z) / variance)

    gradients = []
    for start in range(0, len(x), 512):
        chunk = slice(start, start + 512)
        with torch.enable_grad():
            points = x[chunk].requires_grad_(True)
            features = geometry.embed(task, points)
            a, b = distances(features, y), distances(features, z)
            if method == "sinkhorn":
                potential = ((a * cross[chunk]).sum() - (b * repulsion[chunk]).sum()) / variance
            elif method == "mmd":
                attraction = (-a / (2 * variance)).exp().mean(1)
                repulsion = (-b / (2 * variance)).exp().mean(1)
                potential = (repulsion - attraction).sum() / len(x)
            elif method == "kl":
                # Constant density normalizers cancel in the query derivative.
                shift = torch.minimum(a.amin(1), b.amin(1)).detach()[:, None]
                log_p = torch.logsumexp((shift - a) / (2 * variance), 1)
                log_q = torch.logsumexp((shift - b) / (2 * variance), 1)
                potential = (log_q - log_p).sum() / len(x)
            else:
                raise ValueError(f"Unknown objective {method}")
            gradients.append(torch.autograd.grad(potential, points)[0])
    return -len(x) * geometry.tangent(task, x, torch.cat(gradients), gradient=True)


def rwgf_loss(task, query, real, reference, method, variance):
    with torch.no_grad():
        velocity = field(task, query, real, reference, method, variance)
        speed = geometry.norm(task, query, velocity).max()
        eta = min(0.05, 0.25 / (float(speed) + 1e-12))
        target = geometry.exp(task, query, eta * velocity, teacher=True)
    return (geometry.distance2(task, query, target) / (2 * eta)).mean()
