"""Shared helpers: config, V-JEPA 2 encoder wrapper, SD-VAE wrapper, feature normalisation."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parent
VAE_SCALE = 0.18215
ACTION_DIM = 3  # steer [-1,1], throttle [0,1], brake [0,1]


def load_config(path=None):
    with open(path or ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def resolve(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def device():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def norm_feats(z):
    """V-JEPA tokens -> layer-normalised float32. Used everywhere the predictor/decoder touch latents."""
    z = z.float()
    return F.layer_norm(z, (z.shape[-1],))


def ctrl_to_vec(ctrl):
    """carla.VehicleControl -> np.float32[3]."""
    return np.array([ctrl.steer, ctrl.throttle, ctrl.brake], dtype=np.float32)


class VJEPAEncoder:
    """Frozen V-JEPA 2 encoder. Each frame is encoded on its own (duplicated to fill one 2-frame tubelet),
    as in V-JEPA 2-AC, giving a (16x16)=256 x 1024 token grid per 256x256 frame."""

    MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def __init__(self, repo, dev, size=256, dtype=torch.float16):
        from transformers import AutoModel

        self.dev, self.size, self.dtype = dev, size, dtype
        self.model = AutoModel.from_pretrained(repo, dtype=dtype).to(dev).eval()
        self.mean, self.std = self.MEAN.to(dev), self.STD.to(dev)

    @torch.no_grad()
    def __call__(self, frames):
        """frames: uint8 (B,H,W,3) RGB (numpy or tensor) -> (B,256,1024) in self.dtype."""
        x = torch.as_tensor(np.ascontiguousarray(frames)).to(self.dev).permute(0, 3, 1, 2).float() / 255.0
        if x.shape[-1] != self.size or x.shape[-2] != self.size:
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", antialias=True, align_corners=False)
        x = (x - self.mean) / self.std
        x = x.unsqueeze(1).repeat(1, 2, 1, 1, 1).to(self.dtype)  # (B, T=2, C, H, W)
        out = self.model.get_vision_features(pixel_values_videos=x)
        if not torch.is_tensor(out):  # some transformers versions return a ModelOutput
            out = out.last_hidden_state
        return out


class SDVAE:
    """Stable Diffusion VAE: 256x256 RGB <-> 4x32x32 latent (scaled)."""

    def __init__(self, repo, dev, dtype=torch.float16):
        from diffusers import AutoencoderKL

        self.dev, self.dtype = dev, dtype
        self.vae = AutoencoderKL.from_pretrained(repo, torch_dtype=dtype).to(dev).eval()

    @torch.no_grad()
    def encode(self, frames):
        x = torch.as_tensor(np.ascontiguousarray(frames)).to(self.dev).permute(0, 3, 1, 2).to(self.dtype)
        x = x / 127.5 - 1.0
        return self.vae.encode(x).latent_dist.mean * VAE_SCALE

    @torch.no_grad()
    def decode(self, lat):
        x = self.vae.decode((lat / VAE_SCALE).to(self.dtype)).sample
        x = ((x.float().clamp(-1, 1) + 1) * 127.5).round().byte()
        return x.permute(0, 2, 3, 1).cpu().numpy()  # (B,H,W,3) RGB uint8
