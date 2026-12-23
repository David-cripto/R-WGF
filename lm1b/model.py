"""One-step LM1B DDiT. Module names match FLM-B and the published EMA."""
import math
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
import torch.nn.functional as F


def valid_vocab(vocab_size, device):
    # BERT uncased reserves IDs 0–99 and 102–998. Keep [UNK] and [CLS].
    ids = torch.arange(vocab_size, device=device)
    first_word = 104 if vocab_size == 256 else 999
    return (ids == 100) | (ids == 101) | (ids >= first_word)


class TimeEmbedding(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(256, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, t):
        freq = torch.exp(-math.log(10000) * torch.arange(128, device=t.device).float() / 128)
        phase = t[:, None] * freq
        return self.mlp(torch.cat([phase.cos(), phase.sin()], dim=-1))


class Rotary(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("inv_freq", 1 / (10000 ** (torch.arange(0, width, 2).float() / width)))

    def forward(self, x):
        angles = torch.outer(torch.arange(x.shape[1], device=x.device).float(), self.inv_freq)
        angles = angles.repeat(1, 2)[None, :, None]
        return angles.cos(), angles.sin()


def rotate(x, angles):
    left, right = x.chunk(2, dim=-1)
    cos, sin = angles
    return x * cos.to(x.dtype) + torch.cat([-right, left], -1) * sin.to(x.dtype)


class Norm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x, shift, scale):
        y = F.layer_norm(x.float(), (x.size(-1),)) * self.weight
        return y * (1 + scale) + shift


class Block(nn.Module):
    def __init__(self, width, heads, cond):
        super().__init__()
        self.heads = heads
        self.norm1 = Norm(width)
        self.attn_qkv = nn.Linear(width, 3 * width, bias=False)
        self.attn_out = nn.Linear(width, width, bias=False)
        self.norm2 = Norm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(approximate="tanh"),
                                 nn.Linear(4 * width, width))
        self.adaLN_modulation = nn.Linear(cond, 6 * width)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, cond, angles):
        a, b, gate1, c, d, gate2 = self.adaLN_modulation(cond)[:, None].chunk(6, -1)
        qkv = self.attn_qkv(self.norm1(x, a, b))
        q, k, v = qkv.unflatten(-1, (3, self.heads, -1)).unbind(2)
        q, k = rotate(q, angles).transpose(1, 2), rotate(k, angles).transpose(1, 2)
        scores = torch.einsum("bhid,bhjd->bhij", q / math.sqrt(q.size(-1)), k)
        attn = (50 * torch.tanh(scores / 50)).softmax(-1)
        y = torch.einsum("bhij,bhjd->bhid", attn, v.transpose(1, 2))
        x = x + gate1 * self.dropout(self.attn_out(y.transpose(1, 2).flatten(2)))
        return x + gate2 * self.dropout(self.mlp(self.norm2(x, c, d)))


class DDiT(nn.Module):
    def __init__(self, vocab_size=30522, width=768, heads=12, depth=12, cond=128):
        super().__init__()
        self.vocab_size = vocab_size
        self.vocab_embed = nn.Module()
        self.vocab_embed.embedding = nn.Parameter(torch.empty(vocab_size, width))
        nn.init.kaiming_uniform_(self.vocab_embed.embedding, a=math.sqrt(5))
        self.sigma_map = TimeEmbedding(cond)
        self.sigma_map_prime = TimeEmbedding(cond)
        self.rotary_emb = Rotary(width // heads)
        self.blocks = nn.ModuleList(Block(width, heads, cond) for _ in range(depth))
        self.output_layer = nn.Module()
        self.output_layer.norm_final = Norm(width)
        self.output_layer.linear = nn.Linear(width, vocab_size)
        self.output_layer.adaLN_modulation = nn.Linear(cond, 2 * width)

    def forward(self, noise):
        x = torch.einsum("blv,ve->ble", noise, self.vocab_embed.embedding)
        t = noise.new_zeros(noise.size(0))
        cond = F.silu(self.sigma_map(t) + self.sigma_map_prime(t + 1))
        angles = self.rotary_emb(x)
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=self.vocab_size == 30522):
            for block in self.blocks:
                x = block(x, cond, angles)
            shift, scale = self.output_layer.adaLN_modulation(cond)[:, None].chunk(2, -1)
            logits = self.output_layer.linear(self.output_layer.norm_final(x, shift, scale))
        raw = (30 * torch.tanh(logits / 30)).log_softmax(-1)
        mask = valid_vocab(self.vocab_size, x.device)
        return raw.float().masked_fill(~mask, -torch.inf).log_softmax(-1)


def build_model(tiny=False):
    return DDiT(vocab_size=256, width=32, heads=4, depth=2, cond=16) if tiny else DDiT()


@torch.no_grad()
def initialize(model, path):
    """FLM has one time embedding. Start the new endpoint branch at zero."""
    path = Path(path)
    state = load_file(path / "model.safetensors" if path.is_dir() else path)
    if not any(k.startswith("sigma_map_prime.") for k in state):
        model.sigma_map_prime.mlp[2].weight.zero_()
        model.sigma_map_prime.mlp[2].bias.zero_()
        state.update({"sigma_map_prime." + k: v for k, v in model.sigma_map_prime.state_dict().items()})
    model.load_state_dict(state, strict=True)


def draw(model, count, rng):
    net = getattr(model, "module", model)
    noise = torch.randn(count, 128, net.vocab_size, generator=rng, device=rng.device)
    return model(noise)
