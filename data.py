"""Datasets over cached latents (memory-mapped, so 30 GB of latents never has to fit in RAM)."""
import numpy as np
import torch
from torch.utils.data import Dataset

from common import resolve


def list_episodes(cfg, split, val_every):
    root = resolve(cfg["encode"]["out_dir"])
    eps = sorted(p for p in root.glob("ep_*") if (p / "done").exists())
    if split == "all":
        return eps
    if len(eps) < 2:
        return eps  # a single episode: nothing to hold out
    is_val = lambda i: val_every > 0 and i % val_every == val_every - 1
    if not any(is_val(i) for i in range(len(eps))):  # small datasets: hold out the last episode
        is_val = lambda i: i == len(eps) - 1
    return [e for i, e in enumerate(eps) if is_val(i) == (split == "val")]


class _MMapCache:
    def __init__(self, episodes):
        self.episodes = episodes
        self._cache = {}

    def arr(self, ep_i, name):
        key = (ep_i, name)
        if key not in self._cache:
            self._cache[key] = np.load(self.episodes[ep_i] / f"{name}.npy", mmap_mode="r")
        return self._cache[key]


def window_actions(ctrl, start, T, stride):
    """Action for transition frame f -> f+stride = mean of the controls that produced frames f+1..f+stride."""
    return np.stack([ctrl[start + k * stride + 1: start + (k + 1) * stride + 1].mean(0) for k in range(T)])


class SequenceDataset(Dataset):
    """(T+1) strided V-JEPA latents + T actions, for the predictor."""

    def __init__(self, episodes, T, stride, stationary_speed=0.0, stationary_keep=1.0, seed=0):
        """Windows where the car never exceeds `stationary_speed` m/s are kept with probability `stationary_keep`
        (they mostly teach "nothing changes")."""
        self.mm = _MMapCache(episodes)
        self.T, self.stride = T, stride
        metas = [np.load(e / "meta.npz") for e in episodes]
        self.ctrl = [m["ctrl"] for m in metas]
        span = T * stride
        rng = np.random.default_rng(seed)
        self.items, self.n_stationary_dropped = [], 0
        for i, m in enumerate(metas):
            speed = m["speed"]
            for s in range(len(speed) - span):
                if speed[s:s + span + 1].max() < stationary_speed and rng.random() >= stationary_keep:
                    self.n_stationary_dropped += 1
                    continue
                self.items.append((i, s))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        ep, s = self.items[idx]
        frames = s + self.stride * np.arange(self.T + 1)
        z = torch.from_numpy(np.ascontiguousarray(self.mm.arr(ep, "vjepa")[frames]))
        a = torch.from_numpy(window_actions(self.ctrl[ep], s, self.T, self.stride))
        return z, a


class FutureDataset(Dataset):
    """For decoder fine-tuning: T context latents, T-1+H actions, and VAE latents of the last context frame
    plus the next H strided frames (index 0 = now, k = k predictor steps ahead)."""

    def __init__(self, episodes, T, stride, H):
        self.mm = _MMapCache(episodes)
        self.T, self.stride, self.H = T, stride, H
        self.ctrl = [np.load(e / "meta.npz")["ctrl"] for e in episodes]
        span = (T - 1 + H) * stride
        self.items = [(i, s) for i, c in enumerate(self.ctrl) for s in range(len(c) - span)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        ep, s = self.items[idx]
        ctx = s + self.stride * np.arange(self.T)
        fut = s + self.stride * np.arange(self.T - 1, self.T + self.H)
        z = torch.from_numpy(np.ascontiguousarray(self.mm.arr(ep, "vjepa")[ctx]))
        v = torch.from_numpy(np.ascontiguousarray(self.mm.arr(ep, "vae")[fut]))
        a = torch.from_numpy(window_actions(self.ctrl[ep], s, self.T - 1 + self.H, self.stride))
        return z, a, v


class FrameDataset(Dataset):
    """Single frames: V-JEPA tokens (condition) + VAE latent (target), for the decoder."""

    def __init__(self, episodes):
        self.mm = _MMapCache(episodes)
        self.items = [(i, f) for i, e in enumerate(episodes) for f in range(len(np.load(e / "meta.npz")["ctrl"]))]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        ep, f = self.items[idx]
        z = torch.from_numpy(np.array(self.mm.arr(ep, "vjepa")[f]))
        v = torch.from_numpy(np.array(self.mm.arr(ep, "vae")[f]))
        return z, v
