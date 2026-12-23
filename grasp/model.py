"""One-step SDF-conditioned generator using the RMF network."""
from collections import OrderedDict

import torch
from scipy.spatial.transform import Rotation
from torch import nn

from manifolds.geometry import exp, pack, unpack


def build_model(device):
    from src.core.config import DataConfig, ExperimentConfig, MLPModelConfig, TrainingConfig
    from src.models.velocity_mlp import VelocityNetwork

    cfg = ExperimentConfig(DataConfig("", []), MLPModelConfig.default(), TrainingConfig())
    cfg.model.hidden_dim = 1024
    cfg.model.num_hidden_layers = 4
    model = VelocityNetwork(cfg)
    # Use the native layers without the encoder's hardcoded .cuda() call.
    sdf = model.sdf_encoder
    model.sdf_encoder = nn.Sequential(OrderedDict(
        encoder=sdf.encoder, avg_pool=sdf.avg_pool, flatten=nn.Flatten()))
    return model.to(device)


def prior(count, device, rng, *, dtype=torch.float32, generator=None):
    rotation = Rotation.random(count, random_state=rng).as_matrix()
    r = torch.as_tensor(rotation, device=device, dtype=dtype)
    t = torch.randn(count, 3, device=device, dtype=dtype, generator=generator)
    return pack(r, t)


def generate(model, z, obj):
    rotation, position = unpack(z)
    sdf = obj["sdf"].to(z)[None, None]
    t = z.new_ones(len(z), 1)
    u, v = model(rotation, position, sdf, t, torch.zeros_like(t), z.new_tensor([obj["scale"]]))
    return exp("grasp", z, -pack(u, v))
