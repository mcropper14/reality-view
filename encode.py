"""Encode recorded frames once with the frozen V-JEPA 2 encoder and the SD VAE; cache to disk.

data/latents/ep_xxxxx/
    vjepa.npy  (N, 256, 1024) float16   — world-model latent space
    vae.npy    (N, 4, 32, 32) float16   — pixel latent space the diffusion decoder generates into
    meta.npz                            — copied from the raw episode
    done                                — marker; finished episodes are skipped on re-run
"""
import argparse
import shutil
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from numpy.lib.format import open_memmap
from tqdm import tqdm

from common import SDVAE, VJEPAEncoder, device, load_config, resolve


def read_rgb(path):
    return cv2.imread(str(path), cv2.IMREAD_COLOR)[:, :, ::-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    ec = cfg["encode"]
    raw_dir, out_root = resolve(cfg["collect"]["out_dir"]), resolve(ec["out_dir"])
    out_root.mkdir(parents=True, exist_ok=True)

    todo = [ep for ep in sorted(raw_dir.glob("ep_*"))
            if (ep / "meta.npz").exists() and not (out_root / ep.name / "done").exists()]
    if not todo:
        print("Nothing to encode.")
        return

    dev = device()
    enc = VJEPAEncoder(ec["vjepa_repo"], dev, size=cfg["carla"]["image_size"])
    vae = SDVAE(ec["vae_repo"], dev)
    bs = ec["batch_size"]
    pool = ThreadPoolExecutor(8)

    for ep in tqdm(todo, desc="episodes"):
        n = len(np.load(ep / "meta.npz")["ctrl"])
        files = sorted((ep / "frames").glob("*.jpg"))[:n]
        assert len(files) == n, f"{ep}: {len(files)} frames but {n} controls"
        out = out_root / ep.name
        out.mkdir(exist_ok=True)
        zj = zv = None
        for b in range(0, n, bs):
            imgs = np.stack(list(pool.map(read_rgb, files[b:b + bs])))
            fj = enc(imgs).cpu().numpy().astype(np.float16)
            fv = vae.encode(imgs).cpu().numpy().astype(np.float16)
            if zj is None:
                zj = open_memmap(out / "vjepa.npy", mode="w+", dtype=np.float16, shape=(n, *fj.shape[1:]))
                zv = open_memmap(out / "vae.npy", mode="w+", dtype=np.float16, shape=(n, *fv.shape[1:]))
            zj[b:b + len(imgs)] = fj
            zv[b:b + len(imgs)] = fv
        zj.flush()
        zv.flush()
        del zj, zv
        shutil.copy(ep / "meta.npz", out / "meta.npz")
        (out / "done").touch()
    print(f"Encoded {len(todo)} episodes into {out_root}")


if __name__ == "__main__":
    main()
