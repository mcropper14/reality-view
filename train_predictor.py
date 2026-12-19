"""Train the action-conditioned latent world model on cached V-JEPA 2 latents.

Loss = L1 teacher-forcing (predict t+1 from true history) + L1 rollout (predict from own predictions).
Eval also reports:
  copy_baseline  — L1 of "next frame = current frame"; the model must beat this to have learned motion.
  action_effect  — how much predictions change when actions are shuffled; ~0 means actions are ignored.
"""
import argparse
import itertools
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common import device, load_config, norm_feats, resolve
from data import SequenceDataset, list_episodes
from models import WorldModel, cosine_lr


def losses(model, z, a, rollout_steps):
    T = a.shape[1]
    pred = model(z[:, :T], a)
    tf = F.l1_loss(pred, z[:, 1:])
    if rollout_steps >= 2:
        # Rollout from context c. Its first step equals the teacher-forced prediction at c-1 (causal mask),
        # so reuse it and only run the remaining steps.
        c = T + 1 - rollout_steps
        preds = [pred[:, c - 1:c]]
        zs = torch.cat([z[:, :c], preds[0]], dim=1)
        for _ in range(rollout_steps - 1):
            p = model(zs, a[:, :zs.shape[1]])[:, -1:]
            preds.append(p)
            zs = torch.cat([zs, p], dim=1)
        ro = F.l1_loss(torch.cat(preds, dim=1), z[:, c:])
    else:
        ro = torch.zeros((), device=z.device)
    return tf, ro, pred


@torch.no_grad()
def evaluate(model, loader, rollout_steps, dev, max_batches=50):
    model.eval()
    agg = dict(tf=0.0, rollout=0.0, copy_baseline=0.0, action_effect=0.0)
    n = 0
    for z, a in itertools.islice(loader, max_batches):
        z, a = norm_feats(z.to(dev, non_blocking=True)), a.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tf, ro, pred = losses(model, z, a, rollout_steps)
            shuffled = model(z[:, :-1], a[torch.randperm(a.shape[0], device=dev)])
        agg["tf"] += tf.item()
        agg["rollout"] += ro.item()
        agg["copy_baseline"] += F.l1_loss(z[:, :-1], z[:, 1:]).item()
        agg["action_effect"] += F.l1_loss(pred.float(), shuffled.float()).item()
        n += 1
    model.train()
    return {k: v / max(1, n) for k, v in agg.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    pc = cfg["predictor"]
    dev = device()
    out = resolve(pc["out_dir"])
    out.mkdir(parents=True, exist_ok=True)

    T, stride = pc["context"], pc["stride"]
    st = dict(stationary_speed=pc.get("stationary_speed", 0.0), stationary_keep=pc.get("stationary_keep", 1.0))
    tr = SequenceDataset(list_episodes(cfg, "train", pc["val_every_episode"]), T, stride, **st)
    va = SequenceDataset(list_episodes(cfg, "val", pc["val_every_episode"]), T, stride, **st)
    print(f"train windows {len(tr)}  val windows {len(va)}  "
          f"(skipped stationary: train {tr.n_stationary_dropped}, val {va.n_stationary_dropped})")
    dl = DataLoader(tr, pc["batch_size"], shuffle=True, num_workers=pc["num_workers"], pin_memory=True,
                    drop_last=True, persistent_workers=True)
    vl = DataLoader(va, pc["batch_size"], shuffle=True, num_workers=2, pin_memory=True)

    z0, _ = tr[0]
    model = WorldModel(enc_dim=z0.shape[-1], n_tokens=z0.shape[-2], dim=pc["dim"], depth=pc["depth"],
                       heads=pc["heads"], max_frames=max(16, T + 1), dropout=pc.get("dropout", 0.0)).to(dev)
    print(f"predictor params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=pc["lr"], weight_decay=pc["weight_decay"], betas=(0.9, 0.95))
    step = 0
    if args.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        print(f"resumed at step {step}")

    def save(name):
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step, kwargs=model.kwargs,
                        context=T, stride=stride), out / name)

    best = float("inf")
    t0 = time.time()
    data = iter(())
    model.train()
    while step < pc["steps"]:
        try:
            z, a = next(data)
        except StopIteration:
            data = iter(dl)
            continue
        z, a = norm_feats(z.to(dev, non_blocking=True)), a.to(dev, non_blocking=True)
        for g in opt.param_groups:
            g["lr"] = pc["lr"] * cosine_lr(step, pc["warmup_steps"], pc["steps"])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tf, ro, _ = losses(model, z, a, pc["rollout_steps"])
            loss = tf + ro
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1

        if step % pc["log_every"] == 0:
            el = time.time() - t0
            eta = el / step * (pc["steps"] - step) / 3600 if not args.resume else float("nan")
            print(f"step {step:6d}  tf {tf.item():.4f}  rollout {ro.item():.4f}  lr {opt.param_groups[0]['lr']:.2e}"
                  f"  {step / el:.1f} it/s  eta {eta:.1f}h", flush=True)
        if step % pc["eval_every"] == 0 or step == pc["steps"]:
            m = evaluate(model, vl, pc["rollout_steps"], dev)
            print("  val " + "  ".join(f"{k} {v:.4f}" for k, v in m.items()), flush=True)
            save("last.pt")
            if m["tf"] + m["rollout"] < best:
                best = m["tf"] + m["rollout"]
                save("best.pt")


if __name__ == "__main__":
    main()
