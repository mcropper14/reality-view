"""Train the generative (rectified-flow) predictor in V-JEPA latent space.

    python train_flow.py            # -> runs/flow/{best,last}.pt

Then use it anywhere a predictor is accepted, e.g.:
    python render_episode.py data/test/ep_00000_Town03 --tag flow \
        --predictor runs/flow/best.pt --decoder runs/decoder/last.pt

Eval line (one predictor step = 0.2 s ahead, on held-out episodes):
  flow_loss      the training objective (lower is better)
  l1_sample      L1 of a *sampled* next frame vs. the truth
  l1_mean        L1 of the deterministic predictor's mean guess (L1 rewards blur, so expect this to be lower)
  l1_copy        L1 of "nothing changes"
  detail_sample  spatial detail of the sample / of the truth (1.0 = as detailed as reality)
  detail_mean    same for the deterministic mean guess (< 1 = blurry)
"""
import argparse
import itertools
import time

import torch
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader

from common import device, load_config, norm_feats, resolve
from data import SequenceDataset, list_episodes
from models import FlowWorldModel, cosine_lr, load_predictor


def detail(x):
    """Spatial standard deviation of each channel across the token grid, averaged. Blur lowers it."""
    return x.float().std(dim=1).mean()


def flow_loss(model, z, a, mean, ctx_noise, gen=None):
    """z: (B,T+1,N,E) normalised; a: (B,T,A); mean: (B,N,E) or None."""
    B = z.shape[0]
    ctx, x1 = z[:, :-1], z[:, -1]
    if ctx_noise > 0:  # robustness to its own (imperfect) predictions when rolling out
        ctx = ctx + torch.randn(ctx.shape, device=z.device, generator=gen) * ctx_noise \
              * torch.rand(B, 1, 1, 1, device=z.device, generator=gen)
    x0 = torch.randn(x1.shape, device=z.device, generator=gen)
    t = torch.sigmoid(torch.randn(B, device=z.device, generator=gen))  # logit-normal: focus on the middle
    x_t = (1 - t)[:, None, None] * x0 + t[:, None, None] * x1
    v = model(x_t, t, ctx, a, mean)
    return F.mse_loss(v.float(), x1 - x0)


@torch.no_grad()
def evaluate(model, base, loader, use_mean, sample_steps, dev, max_batches=25):
    model.eval()
    gen = torch.Generator(dev).manual_seed(0)
    agg, n = {}, 0
    for z, a in itertools.islice(loader, max_batches):
        z, a = norm_feats(z.to(dev)), a.to(dev).float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            mean = base(z[:, :-1], a)[:, -1].float()
            fl = flow_loss(model, z, a, mean if use_mean else None, 0.0, gen)
            smp = model.sample(z[:, :-1], a, mean if use_mean else None, steps=sample_steps, generator=gen)
        truth = z[:, -1]
        m = dict(flow_loss=fl.item(), l1_sample=F.l1_loss(smp, truth).item(), l1_mean=F.l1_loss(mean, truth).item(),
                 l1_copy=F.l1_loss(z[:, -2], truth).item(),
                 detail_sample=(detail(smp) / detail(truth)).item(), detail_mean=(detail(mean) / detail(truth)).item())
        for k, v in m.items():
            agg[k] = agg.get(k, 0.0) + v
        n += 1
    model.train()
    return {k: v / max(1, n) for k, v in agg.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    fc, pc = cfg["flow"], cfg["predictor"]
    dev = device()
    out = resolve(fc["out_dir"])
    out.mkdir(parents=True, exist_ok=True)

    base, bck = load_predictor(resolve(fc["base"]), dev)
    for p in base.parameters():
        p.requires_grad_(False)
    T, stride = bck["context"], bck["stride"]

    st = dict(stationary_speed=pc.get("stationary_speed", 0.0), stationary_keep=pc.get("stationary_keep", 1.0))
    tr = SequenceDataset(list_episodes(cfg, "train", pc["val_every_episode"]), T, stride, **st)
    va = SequenceDataset(list_episodes(cfg, "val", pc["val_every_episode"]), T, stride, **st)
    print(f"train windows {len(tr)}  val windows {len(va)}")
    dl = DataLoader(tr, fc["batch_size"], shuffle=True, num_workers=fc["num_workers"], pin_memory=True,
                    drop_last=True, persistent_workers=True)
    vl = DataLoader(va, fc["batch_size"], shuffle=True, num_workers=2, pin_memory=True,
                    generator=torch.Generator().manual_seed(0))

    z0, _ = tr[0]
    model = FlowWorldModel(enc_dim=z0.shape[-1], n_tokens=z0.shape[-2], dim=fc["dim"], depth=fc["depth"],
                           heads=fc["heads"], max_frames=max(16, T + 1), dropout=fc["dropout"],
                           use_mean=fc["use_mean"]).to(dev)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(fc["ema"]))
    print(f"flow model params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M  (uses mean guess: {fc['use_mean']})")
    opt = torch.optim.AdamW(model.parameters(), lr=fc["lr"], weight_decay=fc["weight_decay"], betas=(0.9, 0.95))
    step = 0
    if args.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        ema.module.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        print(f"resumed at step {step}")

    def save(name):
        torch.save(dict(type="flow", model=model.state_dict(), ema=ema.module.state_dict(), opt=opt.state_dict(),
                        step=step, kwargs=model.kwargs, base=fc["base"], context=T, stride=stride,
                        sample_steps=fc["sample_steps"]), out / name)

    best = float("inf")
    t0, start = time.time(), step
    data = iter(())
    while step < fc["steps"]:
        try:
            z, a = next(data)
        except StopIteration:
            data = iter(dl)
            continue
        z, a = norm_feats(z.to(dev, non_blocking=True)), a.to(dev, non_blocking=True).float()
        for g in opt.param_groups:
            g["lr"] = fc["lr"] * cosine_lr(step, fc["warmup_steps"], fc["steps"])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            mean = None
            if fc["use_mean"]:
                with torch.no_grad():
                    mean = base(z[:, :-1], a)[:, -1].float()
            loss = flow_loss(model, z, a, mean, fc["ctx_noise"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema.update_parameters(model)
        step += 1

        if step % fc["log_every"] == 0:
            rate = (step - start) / (time.time() - t0)
            print(f"step {step:6d}  loss {loss.item():.4f}  lr {opt.param_groups[0]['lr']:.2e}  {rate:.1f} it/s"
                  f"  eta {(fc['steps'] - step) / rate / 3600:.1f}h", flush=True)
        if step % fc["eval_every"] == 0 or step == fc["steps"]:
            m = evaluate(ema.module, base, vl, fc["use_mean"], fc["sample_steps"], dev)
            print("  val " + "  ".join(f"{k} {v:.4f}" for k, v in m.items()), flush=True)
            save("last.pt")
            if m["flow_loss"] < best:
                best = m["flow_loss"]
                save("best.pt")


if __name__ == "__main__":
    main()
