"""LM1B R-WGF-Sinkhorn. One local minibatch is one OT block."""
import math

import torch
from .model import valid_vocab


def _plans(qq, real, fresh, dim):
    """Balanced transport at each position with a common scale per feature map."""
    qq.diagonal(dim1=-2, dim2=-1).zero_()
    means = [cost.mean(dtype=torch.float64) for cost in (qq, fresh, real)]
    scale2 = (sum(means) / (3 * (1 + 1e-8) * dim)).clamp_min(1e-6).float()
    cost = torch.stack([real, fresh]) / (2 * scale2)
    kernel = -cost.double() / (0.05 * dim)
    log_mass = -math.log(qq.size(-1))
    v = torch.zeros_like(kernel[..., :1, :])
    for _ in range(10):
        u = log_mass - torch.logsumexp(kernel + v, -1, keepdim=True)
        v = log_mass - torch.logsumexp(kernel + u, -2, keepdim=True)
        shift = v.mean(-1, keepdim=True)
        u, v = u + shift, v - shift
    plan = (kernel + u + v).exp()
    conditional = plan / plan.sum(-1, keepdim=True).clamp_min(1e-12)
    return conditional[0].float(), conditional[1].float(), scale2


def _distance(x, y):
    return (x.square().sum(-1, keepdim=True) + y.square().sum(-1).unsqueeze(-2)
            - 2 * (x @ y.transpose(-1, -2))).clamp_min_(0)


@torch.no_grad()
def _cotangent(query, real, fresh):
    """Positive cost gradient minus independent self cost gradient."""
    q, r, n = (x.transpose(0, 1) for x in (query, real, fresh))
    a, b, scale2 = _plans(_distance(q, q), _distance(q, r), _distance(q, n), q.size(-1))
    g = a.sum(-1, keepdim=True) * q - a @ r
    g.sub_(b.sum(-1, keepdim=True) * q).add_(b @ n)
    return (g / (scale2 * q.size(0))).transpose(0, 1)


def _views(x):
    """Seven feature maps. Include the last partial window with its true size."""
    yield x
    for width in (x.size(1), 2, 4):
        stop = x.size(1) // width * width
        groups = [x[:, :stop].unflatten(1, (stop // width, width))]
        if stop < x.size(1):
            groups.append(x[:, None, stop:])
        means = [g.mean(2, keepdim=True) for g in groups]
        yield torch.cat(means, 1).squeeze(2)
        variances = [(g - m).square().mean(2) for g, m in zip(groups, means)]
        yield (torch.cat(variances, 1) + 1e-6).sqrt()


def _sample(p, rng):
    chunks = p.flatten(0, 1).split(512)
    return torch.cat([torch.multinomial(c, 1, replacement=True, generator=rng)
                      for c in chunks]).view(p.shape[:2])


@torch.enable_grad()
def _bert_gradients(teacher, query, real, fresh):
    """At a sampled one-hot input, project the BERT gradient back through its embedding."""
    def encode(embeddings):
        hidden = teacher(inputs_embeds=embeddings, attention_mask=torch.ones_like(query),
                         output_hidden_states=True).hidden_states
        return [hidden[i][:, :-1].float() for i in (6, 12, 18, 24)]

    embed = teacher.get_input_embeddings()
    positive, negative = encode(embed(real)), encode(embed(fresh))
    x = embed(query).detach().requires_grad_()
    layers = encode(x)
    projection = embed.weight.float().T
    for q, r, n in zip(layers, positive, negative):
        for view, pos, neg in zip(_views(q), _views(r), _views(n)):
            g, = torch.autograd.grad(view, x, _cotangent(view, pos, neg), retain_graph=True)
            yield g.float() @ projection


def _rms_gradient(query, real, fresh, valid):
    """Derivative of sqrt(4 * mean(one_hot) + 1e-6) with respect to one_hot."""
    def rms(ids):
        counts = torch.zeros(len(ids), len(valid), device=ids.device)
        counts.scatter_add_(1, ids, torch.ones_like(ids, dtype=torch.float32))
        return (4 * counts[:, None, valid] / ids.size(1) + 1e-6).sqrt()

    q = rms(query)
    g = _cotangent(q, rms(real), rms(fresh))
    grad = q.new_zeros(len(q), 1, len(valid))
    grad[..., valid] = 2 * g / q / query.size(1)
    return grad


def _hellinger(p, real, negative, valid):
    """Full-sequence transport in 2*sqrt(p) coordinates, with sparse real tokens."""
    batch, length, _ = p.shape
    root, other = p.sqrt(), negative.sqrt()
    q, n = root.flatten(1), other.flatten(1)
    qq = 4 * _distance(q, q)
    soft = 4 * _distance(q, n)
    index = real.T[None].expand(batch, -1, -1)
    affinity = root.gather(2, index).sum(1)
    hard = 4 * (q.square().sum(1, keepdim=True) + length - 2 * affinity).clamp_min_(0)
    a, b, scale2 = _plans(qq, hard, soft, length * int(valid.sum()))
    # Difference of the two conditional barycenters, projected onto the sphere.
    tangent = -(b @ n).view_as(p)
    tangent.scatter_add_(2, index, a[:, None, :].expand_as(index))
    tangent.mul_(2 / scale2).masked_fill_(p == 0, 0)
    radial = (root * tangent).sum(-1, True, dtype=torch.float64) / p.sum(-1, True, dtype=torch.float64)
    tangent.addcmul_(root, radial.float(), value=-1)
    return root * tangent, tangent.square().sum(dtype=torch.float64)


def _fisher(p, g):
    mass = p.sum(-1, True, dtype=torch.float64)
    center = (p * g).sum(-1, True, dtype=torch.float64) / mass
    direction = center.float() - g
    return p * direction, (p * direction.square()).sum(dtype=torch.float64)


def _delta(p, velocity, energy, valid):
    mass = p.sum(-1, True, dtype=torch.float64)
    radial = velocity.sum(-1, True, dtype=torch.float64) / mass
    velocity.addcmul_(p, radial.float(), value=-1)
    rms = (energy / (p.size(0) * p.size(1))).sqrt().clamp_min(1e-12)
    target = (p + 1e-3 * (velocity / rms.float())).clamp_min_(1e-8).masked_fill_(~valid, 0)
    target.div_(target.sum(-1, keepdim=True))
    return p.clamp_min(1e-12).sqrt() - target.clamp_min_(1e-12).sqrt_()


def _fields(teacher, p, negative, real, valid, rng):
    query_rng, neg_rng = rng if isinstance(rng, tuple) else (rng, rng)
    fresh = _sample(negative, neg_rng)
    query = _sample(p, query_rng)
    for g in _bert_gradients(teacher, query, real, fresh):
        yield _fisher(p, g)
        del g
    yield _fisher(p, _rms_gradient(query, real, fresh, valid))
    yield _hellinger(p, real, negative, valid)


def build_loss(device, tiny=False, *, teacher_path=None):
    from transformers import BertConfig, BertModel

    if tiny:
        config = BertConfig(vocab_size=256, hidden_size=16, num_hidden_layers=24,
                            num_attention_heads=2, intermediate_size=32)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(123)
            teacher = BertModel(config, add_pooling_layer=False)
    else:
        teacher = BertModel.from_pretrained(
            teacher_path or "google-bert/bert-large-uncased", add_pooling_layer=False,
            revision=None if teacher_path else "6da4b6a26a1877e173fca3225479512db81a5e5b",
            dtype=torch.bfloat16, use_safetensors=True)
    teacher.to(device).eval().requires_grad_(False)
    valid = valid_vocab(teacher.config.vocab_size, device)

    def loss(log_probs, reference_log_probs, real_ids, rng):
        if not ((real_ids >= 0) & (real_ids < len(valid))).all() or not valid[real_ids].all():
            raise ValueError("Training data includes a banned WordPiece ID")
        p = log_probs.exp()
        with torch.no_grad():
            ref = reference_log_probs.detach().exp()
            total = p.new_zeros(())
            residual = torch.zeros_like(p)
            # Each map has its own target. Accumulate the exact loss and its
            # derivative in root space without storing 30 full vocabulary tensors.
            for velocity, energy in _fields(teacher, p.detach(), ref, real_ids, valid, rng):
                delta = _delta(p.detach(), velocity, energy, valid)
                total += delta.square().sum()
                residual.add_(delta)
                del delta, velocity
        root = p.clamp_min(1e-12).sqrt()
        correction = 2 * ((root - root.detach()) * residual).sum()
        return (total + correction) / (30 * p.size(0) * p.size(1))

    return loss
