"""Fine-tune the diffusion decoder on the predictor's own (imperfect) latents.

The decoder was trained only on *real* V-JEPA latents. The predictor's dreams are blurrier ("averaged")
latents, so the decoder faithfully paints fog. Here the frozen predictor dreams 1..H steps ahead and the
decoder learns to map each dream to the *real* future frame, i.e. to render a sharp, plausible picture
from an uncertain prediction. A share of each batch still uses real latents, so "model sees" stays good.

    python finetune_decoder.py            # -> <decoder_ft.out_dir>/last.pt (+ samples/)

With `decoder_ft.dream_cache` set (needed for the slow flow predictor: ~4 s per batch of dreams), a bank of
dreams is generated once into data/dreams/<name>/ (resumable) and the decoder trains from it at full speed.

Samples: [ real future | old decoder on the dream | fine-tuned decoder on the dream ], at +H steps.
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
from data import FutureDataset, list_episodes
from models import cosine_lr, load_decoder, load_predictor, train_scheduler


@torch.no_grad()
def dream(pred, z, a, T):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return pred.rollout(z, a, max_ctx=T).float()  # (B,H,N,E)


@torch.no_grad()
def save_samples(old, ema, pred, vae, batch, T, steps, path, dev):
    z, a, v = batch
    z, a = norm_feats(z.to(dev)), a.to(dev).float()
    seed = getattr(pred, "seed", None)
    if hasattr(pred, "seed"):
        pred.seed = 0  # same flow noise every time, so sample sheets are comparable across steps
    fut = dream(pred, z, a, T)[:, -1]
    if hasattr(pred, "seed"):
        pred.seed = seed
    noise = torch.randn(1, 4, 32, 32, device=dev, generator=torch.Generator(dev).manual_seed(0))
    noise = noise.expand(len(z), -1, -1, -1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        before = old.sample(fut, steps=steps, noise=noise)
        after = ema.module.sample(fut, steps=steps, noise=noise)
    gt, b, af = vae.decode(v[:, -1].to(dev)), vae.decode(before), vae.decode(after)
    cv2.imwrite(str(path), np.concatenate([np.concatenate(r, axis=1) for r in zip(gt, b, af)], axis=0)[:, :, ::-1])


def build_cache(pred, dl, T, H, n, path, dev):
    """Dreams k~U(1..H) steps ahead for n training windows -> cond.npy (n,N,E) + target.npy (n,4,32,32).
    Resumable: progress is recorded after every batch, so a crash/suspend only loses the current batch."""
    path.mkdir(parents=True, exist_ok=True)
    z0, _, v0 = dl.dataset[0]
    shape_c = (n,) + tuple(z0.shape[1:])
    mode = "r+" if (path / "cond.npy").exists() else "w+"
    cond = np.lib.format.open_memmap(path / "cond.npy", mode=mode, dtype=np.float16, shape=shape_c)
    tgt = np.lib.format.open_memmap(path / "target.npy", mode=mode, dtype=np.float16, shape=(n,) + tuple(v0.shape[1:]))
    prog = path / "progress.txt"
    i = int(prog.read_text()) if prog.exists() and mode == "r+" else 0
    print(f"dream cache {path}: {i}/{n} done, generating the rest...", flush=True)
    t0, i0 = time.time(), i
    while i < n:
        for z, a, v in dl:
            if i >= n:
                break
            z, a = norm_feats(z.to(dev)), a.to(dev).float()
            m = min(len(z), n - i)
            k = int(torch.randint(1, H + 1, ()).item())
            fut = dream(pred, z[:m], a[:m, :T - 1 + k], T)[:, -1]
            cond[i:i + m] = fut.half().cpu().numpy()
            tgt[i:i + m] = v[:m, k].half().numpy()
            i += m
            prog.write_text(str(i))
            if (i // len(z)) % 50 == 0:
                rate = (i - i0) / (time.time() - t0)
                print(f"  dreams {i}/{n}  eta {(n - i) / rate / 3600:.1f}h", flush=True)
    cond.flush(), tgt.flush()
    (path / "done").touch()
    return np.load(path / "cond.npy", mmap_mode="r"), np.load(path / "target.npy", mmap_mode="r")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    fc = cfg["decoder_ft"]
    dev = device()
    out = resolve(fc["out_dir"])
    (out / "samples").mkdir(parents=True, exist_ok=True)

    pred, pck = load_predictor(resolve(fc["predictor"]), dev, temperature=fc.get("temperature", 1.0))
    if hasattr(pred, "seed"):
        pred.seed = None  # flow predictor: fresh noise each batch, so the decoder sees varied dreams
    for p in pred.parameters():
        p.requires_grad_(False)
    T, stride, H = pck["context"], pck["stride"], fc["horizon"]

    val_every = cfg["predictor"]["val_every_episode"]
    tr = FutureDataset(list_episodes(cfg, "train", val_every), T, stride, H)
    va = FutureDataset(list_episodes(cfg, "val", val_every), T, stride, H)
    print(f"train windows {len(tr)}  val windows {len(va)}  horizon {H} steps ({H * stride / cfg['carla']['fps']:.1f}s)")
    dl = DataLoader(tr, fc["batch_size"], shuffle=True, num_workers=fc["num_workers"], pin_memory=True,
                    drop_last=True, persistent_workers=True)
    vis_idx = torch.randperm(len(va), generator=torch.Generator().manual_seed(0))[:6].tolist()
    vis_batch = [torch.stack(x) for x in zip(*(va[i] for i in vis_idx))]

    old, _ = load_decoder(resolve(fc["init"]), dev, ema=True)  # frozen reference for the samples
    model, _ = load_decoder(resolve(fc["init"]), dev, ema=True)
    model.train()
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(fc["ema"]))
    opt = torch.optim.AdamW(model.parameters(), lr=fc["lr"], weight_decay=0.01)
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

    cache = None
    if fc.get("dream_cache"):
        tag = f"{resolve(fc['predictor']).parent.name}_{resolve(fc['predictor']).stem}_t{fc.get('temperature', 1.0)}_h{H}"
        cdir = resolve(fc["dream_cache"]) / tag
        if (cdir / "done").exists():
            cache = np.load(cdir / "cond.npy", mmap_mode="r"), np.load(cdir / "target.npy", mmap_mode="r")
        else:
            cache = build_cache(pred, dl, T, H, fc["cache_size"], cdir, dev)
        print(f"training from {len(cache[0])} cached dreams in {cdir}", flush=True)

    def save():
        torch.save(dict(model=model.state_dict(), ema=ema.module.state_dict(), opt=opt.state_dict(), step=step,
                        kwargs=model.kwargs, init=fc["init"], predictor=fc["predictor"]), out / "last.pt")

    save_samples(old, ema, pred, vae, vis_batch, T, cfg["decoder"]["sample_steps"], out / "samples" / "0000000.jpg", dev)
    t0, start = time.time(), step
    data = iter(())
    while step < fc["steps"]:
        try:
            z, a, v = next(data)
        except StopIteration:
            data = iter(dl)
            continue
        z, a = norm_feats(z.to(dev, non_blocking=True)), a.to(dev, non_blocking=True).float()
        v = v.to(dev, non_blocking=True).float()
        B = z.shape[0]

        # The (shuffled) batch is split: the first n_real samples condition on the real latent of "now"; the rest
        # on a dream k steps ahead (one k per batch, so shapes stay fixed and only k rollout steps are run),
        # with the real frame k steps ahead as the target.
        n_real = int(round(B * fc["real_prob"]))
        if cache is not None:
            idx = np.sort(np.random.choice(len(cache[0]), B - n_real, replace=False))
            fut = torch.from_numpy(cache[0][idx]).to(dev).float()
            fut_x0 = torch.from_numpy(cache[1][idx]).to(dev).float()
        else:
            k = int(torch.randint(1, H + 1, ()).item())
            fut = dream(pred, z[n_real:], a[n_real:, :T - 1 + k], T)[:, -1]
            fut_x0 = v[n_real:, k]
        cond = torch.cat([z[:n_real, -1], fut])
        x0 = torch.cat([v[:n_real, 0], fut_x0])
        cond = cond + torch.randn_like(cond) * fc["cond_noise"] * torch.rand(B, 1, 1, device=dev)

        noise = torch.randn_like(x0)
        t = torch.randint(0, sched.config.num_train_timesteps, (B,), device=dev)
        x_t = sched.add_noise(x0, noise, t)
        target = sched.get_velocity(x0, noise, t)
        for g in opt.param_groups:
            g["lr"] = fc["lr"] * cosine_lr(step, fc["warmup_steps"], fc["steps"])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.mse_loss(model(x_t, t, cond).float(), target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema.update_parameters(model)
        step += 1

        if step % fc["log_every"] == 0:
            rate = (step - start) / (time.time() - t0)
            print(f"step {step:6d}  loss {loss.item():.4f}  {rate:.1f} it/s  eta {(fc['steps'] - step) / rate / 3600:.1f}h",
                  flush=True)
        if step % fc["sample_every"] == 0 or step == fc["steps"]:
            save()
            save_samples(old, ema, pred, vae, vis_batch, T, cfg["decoder"]["sample_steps"],
                         out / "samples" / f"{step:07d}.jpg", dev)
            print(f"  saved checkpoint + samples/{step:07d}.jpg", flush=True)


if __name__ == "__main__":
    main()
