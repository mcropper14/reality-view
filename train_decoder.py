"""Train the diffusion decoder: V-JEPA 2 tokens -> SD-VAE latent -> 256x256 RGB.

Writes sample grids to runs/decoder/samples/ (left: ground truth, right: decoded from V-JEPA latents).
"""
import argparse
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader

from common import SDVAE, device, load_config, norm_feats, resolve
from data import FrameDataset, list_episodes
from models import LatentDecoder, cosine_lr, train_scheduler


@torch.no_grad()
def save_samples(ema, vae, batch, steps, path, dev):
    z, v = batch
    z = norm_feats(z.to(dev))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lat = ema.module.sample(z, steps=steps, generator=torch.Generator(dev).manual_seed(0))
    gen = vae.decode(lat)
    gt = vae.decode(v.to(dev))
    rows = [np.concatenate([g, p], axis=1) for g, p in zip(gt, gen)]
    cv2.imwrite(str(path), np.concatenate(rows, axis=0)[:, :, ::-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    dc = cfg["decoder"]
    dev = device()
    out = resolve(dc["out_dir"])
    (out / "samples").mkdir(parents=True, exist_ok=True)

    val_every = cfg["predictor"]["val_every_episode"]
    tr = FrameDataset(list_episodes(cfg, "train", val_every))
    va = FrameDataset(list_episodes(cfg, "val", val_every))
    print(f"train frames {len(tr)}  val frames {len(va)}")
    dl = DataLoader(tr, dc["batch_size"], shuffle=True, num_workers=dc["num_workers"], pin_memory=True,
                    drop_last=True, persistent_workers=True)
    g = torch.Generator().manual_seed(0)
    vis_idx = torch.randperm(len(va), generator=g)[:6].tolist()
    vis_batch = [torch.stack(x) for x in zip(*(va[i] for i in vis_idx))]

    z0, _ = tr[0]
    grid = int(round(z0.shape[0] ** 0.5))
    model = LatentDecoder(enc_dim=z0.shape[-1], grid=grid, cond_channels=dc["cond_channels"],
                          block_channels=dc["block_channels"]).to(dev)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(dc["ema"]))
    print(f"decoder params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=dc["lr"], weight_decay=0.01)
    sched = train_scheduler()
    step = 0
    if args.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        ema.module.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        print(f"resumed at step {step}")
    vae = SDVAE(cfg["encode"]["vae_repo"], dev)

    def save():
        torch.save(dict(model=model.state_dict(), ema=ema.module.state_dict(), opt=opt.state_dict(), step=step,
                        kwargs=model.kwargs), out / "last.pt")

    t0, start = time.time(), step
    data = iter(())
    while step < dc["steps"]:
        try:
            z, x0 = next(data)
        except StopIteration:
            data = iter(dl)
            continue
        z, x0 = norm_feats(z.to(dev, non_blocking=True)), x0.to(dev, non_blocking=True).float()
        B = z.shape[0]
        z = z + torch.randn_like(z) * dc["cond_noise"] * torch.rand(B, 1, 1, device=dev)
        noise = torch.randn_like(x0)
        t = torch.randint(0, sched.config.num_train_timesteps, (B,), device=dev)
        x_t = sched.add_noise(x0, noise, t)
        target = sched.get_velocity(x0, noise, t)
        for gr in opt.param_groups:
            gr["lr"] = dc["lr"] * cosine_lr(step, dc["warmup_steps"], dc["steps"])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.mse_loss(model(x_t, t, z).float(), target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema.update_parameters(model)
        step += 1

        if step % dc["log_every"] == 0:
            rate = (step - start) / (time.time() - t0)
            print(f"step {step:6d}  loss {loss.item():.4f}  {rate:.1f} it/s  eta {(dc['steps'] - step) / rate / 3600:.1f}h",
                  flush=True)
        if step % dc["sample_every"] == 0 or step == dc["steps"]:
            save()
            save_samples(ema, vae, vis_batch, dc["sample_steps"], out / "samples" / f"{step:07d}.jpg", dev)
            print(f"  saved checkpoint + samples/{step:07d}.jpg", flush=True)


if __name__ == "__main__":
    main()
