"""Render a recorded episode to MP4, without CARLA:

    [ real (now) ]  [ model sees (now) ]  [ model dreams +1.0 s ]  [ real +1.0 s ]

The dream uses the controls that were actually applied, so panel 3 should look like panel 4.
Also prints a score (latent L1 of the dream vs. the real future, and the "nothing changes" baseline), which
makes runs comparable. For a fair comparison, render an episode that no run trained on, e.g.:

    python collect.py --towns Town03 --episodes-per-town 1 --out-dir data/test
    python render_episode.py data/test/ep_00000_Town03 --tag pilot7k \
        --predictor runs_pilot_7k/predictor/best.pt --decoder runs_pilot_7k/decoder/last.pt
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

from common import SDVAE, VJEPAEncoder, device, load_config, norm_feats, resolve
from data import window_actions
from models import load_decoder, load_predictor


def label(img, text):
    img = np.array(img, order="C")  # contiguous copy: the same real frame is shown twice (now and +H), so never draw in place
    cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episode", help="raw episode dir, e.g. data/test/ep_00000_Town03")
    ap.add_argument("--config", default=None)
    ap.add_argument("--predictor", default="runs/predictor/best.pt")
    ap.add_argument("--decoder", default=None, help="default: runs/decoder_ft/last.pt if it exists, else runs/decoder/last.pt")
    ap.add_argument("--tag", default="current", help="name for this run in the output file")
    ap.add_argument("--horizon", type=int, default=None, help="predictor steps ahead (default: live.dream_horizon)")
    ap.add_argument("--steps", type=int, default=12, help="diffusion sampling steps")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", default=None)
    ap.add_argument("--temperature", type=float, default=1.0,
                    help="flow predictor only: <1 = fewer hallucinations, less sharp (try 0.7)")
    args = ap.parse_args()
    if args.decoder is None:
        args.decoder = "runs/decoder_ft/last.pt" if resolve("runs/decoder_ft/last.pt").exists() else "runs/decoder/last.pt"
        print(f"decoder: {args.decoder}")

    cfg = load_config(args.config)
    dev = device()
    ep = resolve(args.episode)
    meta = np.load(ep / "meta.npz")
    ctrl = meta["ctrl"]
    n = len(ctrl) if not args.max_frames else min(len(ctrl), args.max_frames)
    files = sorted((ep / "frames").glob("*.jpg"))[:n]
    frames = np.stack([cv2.imread(str(f))[:, :, ::-1] for f in files])

    pred, ck = load_predictor(resolve(args.predictor), dev, temperature=args.temperature)
    dec, _ = load_decoder(resolve(args.decoder), dev)
    T, s = ck["context"], ck["stride"]
    H = args.horizon or cfg["live"]["dream_horizon"]
    enc = VJEPAEncoder(cfg["encode"]["vjepa_repo"], dev, size=cfg["carla"]["image_size"])
    vae = SDVAE(cfg["encode"]["vae_repo"], dev)

    z = torch.cat([norm_feats(enc(frames[i:i + 32])).half() for i in range(0, n, 32)])  # (n,N,E) on GPU
    del enc
    torch.cuda.empty_cache()

    first, last = (T - 1) * s, n - 1 - H * s
    if last < first:
        raise SystemExit(f"episode too short: need > {first + H * s + 1} frames, have {n}")
    ts = list(range(first, last + 1))
    grid = dec.grid * 2
    noise = torch.randn(1, 4, grid, grid, device=dev, generator=torch.Generator(dev).manual_seed(0))

    out = Path(args.out) if args.out else resolve("renders") / f"{ep.name}_{args.tag}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    size = frames.shape[1]
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), int(meta["fps"]) if "fps" in meta else 10,
                         (4 * size, size))
    dream_err, copy_err, detail = [], [], []
    with torch.no_grad():
        for b in tqdm(range(0, len(ts), args.batch), desc="rendering"):
            tb = ts[b:b + args.batch]
            B = len(tb)
            z_ctx = torch.stack([z[t - first:t + 1:s] for t in tb]).float()  # (B,T,N,E)
            acts = np.stack([window_actions(ctrl, t - first, T - 1 + H, s) for t in tb])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                fut = pred.rollout(z_ctx, torch.as_tensor(acts, device=dev).float(), max_ctx=T)[:, -1].float()
            true_fut = torch.stack([z[t + H * s] for t in tb]).float()
            dream_err += (fut - true_fut).abs().mean((1, 2)).tolist()
            copy_err += (z_ctx[:, -1] - true_fut).abs().mean((1, 2)).tolist()
            detail += (fut.std(dim=1).mean(-1) / true_fut.std(dim=1).mean(-1)).tolist()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lat = dec.sample(torch.cat([z_ctx[:, -1], fut]), steps=args.steps, noise=noise.expand(2 * B, -1, -1, -1))
            imgs = vae.decode(lat)
            for i, t in enumerate(tb):
                row = np.concatenate([
                    label(frames[t], "real"), label(imgs[i], "model sees"),
                    label(imgs[B + i], f"dream +{H * s / 10:.1f}s"), label(frames[t + H * s], f"real +{H * s / 10:.1f}s"),
                ], axis=1)
                vw.write(row[:, :, ::-1])
    vw.release()
    d, c = float(np.mean(dream_err)), float(np.mean(copy_err))
    print(f"wrote {out}")
    print(f"latent L1 at +{H * s / 10:.1f}s: dream {d:.4f}  vs  'nothing changes' {c:.4f}  "
          f"({100 * (1 - d / c):+.0f}% better; higher is better)")
    print(f"detail of the dream vs. reality: {np.mean(detail):.2f}  (1.00 = as detailed as reality; below = blurry; "
          f"L1 above rewards blur, so judge generative predictors by this and the video)")


if __name__ == "__main__":
    main()
