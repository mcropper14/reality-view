# Reality View: a learned world model inside CARLA

A small, single-GPU version of the "neural world simulator" idea:

```
camera frame ──► V-JEPA 2 encoder (frozen) ──► 16x16x1024 latent ─┐
                                                                   ├─► predictor (action-conditioned, ~40M)
steer/throttle/brake ──────────────────────────────────────────────┘        │
                                                                    predicted future latents
                                                                             │
                                          diffusion decoder (latent → SD-VAE latent → 256x256 RGB)
```

The predictor imagines the future in V-JEPA latent space, and the diffusion decoder makes those imaginings visible.
In **dream mode** CARLA is frozen and you drive entirely inside the model.

![demo](assets/demo.gif)

*Held-out test drive (Town03, never seen in training). Left: the **real** camera. Right: what the **model sees**,
i.e. the frame compressed into V-JEPA 2 latents and painted back by the diffusion decoder.*

## Setup (already done on this machine)

```bash
conda activate realityview      # python 3.12, torch cu128 (RTX 50xx), transformers, diffusers, carla 0.9.16
```

## Pipeline

Start CARLA in another terminal (use the same quality level for collection and live viewing):

```bash
~/CARLA_0.9.16/CarlaUE4.sh -RenderOffScreen
```

| Step | Command | Time on the RTX 5080 laptop (measured or estimated) | Output |
|---|---|---|---|
| 1. Collect | `python collect.py` | ~1–2 h for 40 episodes (~40k frames) | `data/raw/` (~1 GB of JPGs) |
| 2. Encode | `python encode.py` | ~10 min / 40k frames | `data/latents/` (~21 GB, 512 KB/frame) |
| 3. Predictor | `python train_predictor.py` | ~6 h (40k steps @ ~1.9 it/s) | `runs/predictor/best.pt` |
| 4. Decoder | `python train_decoder.py` | ~4 h (150k steps @ ~10 it/s) | `runs/decoder/last.pt` + `samples/` |
| 5. Live | `python live_view.py --town Town03` | ~200–300 ms/step | pygame window |
| 6. Video | `python render_episode.py data/test/ep_00000_Town03` | ~1 min | `renders/*.mp4` + score |

Steps 3 and 4 are independent, so you can run them one after another or (with lower batch sizes) together.
Both accept `--resume`. Collection and encoding can be re-run at any time to add more data; finished episodes are skipped.

Quick test before a long run: `python collect.py --towns Town10HD_Opt --episodes-per-town 1`.

## What to watch

- **Predictor `val` line.** `tf` / `rollout` must drop clearly below `copy_baseline` ("next frame = this frame").
  `action_effect` must be clearly above 0; if it stays near 0 the model ignores your steering. Fix that by
  raising `collect.perturb_prob` and collecting more data.
- **Decoder `samples/*.jpg`.** Left: ground truth, right: decoded from V-JEPA latents. Expect blurry layouts at
  ~10k steps and recognisable roads/cars/buildings by ~50k+.
- **Live panels.** "Model sees" checks the decoder; "Model dreams" checks the predictor (should drift in the
  direction you steer). Errors compound in dream mode, so expect it to melt after 5–15 s at first.

## Comparing runs

Record one test episode that no run trains on, then render it with each run's checkpoints:

```bash
python collect.py --towns Town03 --episodes-per-town 1 --out-dir data/test
python render_episode.py data/test/ep_00000_Town03 --tag pilot7k \
    --predictor runs_pilot_7k/predictor/best.pt --decoder runs_pilot_7k/decoder/last.pt
python render_episode.py data/test/ep_00000_Town03 --tag full40k
```

The video shows real | model sees | dream +1 s | real +1 s; the printed score is how much better the dream's
latents match the real future than "nothing changes" does (higher is better).

## Sharper dreams

Two optional add-ons on top of the basic pipeline:

- `python finetune_decoder.py` teaches the decoder to render the deterministic predictor's (blurry) dreams.
  Output: `runs/decoder_ft/`, which `live_view.py` and `render_episode.py` then use automatically.
- `python train_flow.py` trains a **generative** predictor: rectified flow in V-JEPA space that samples a
  plausible next frame instead of an averaged one (~3 h). Use it with the original decoder:
  `python render_episode.py data/test/ep_00000_Town03 --tag flow --predictor runs/flow/best.pt --decoder runs/decoder/last.pt`

`render_episode.py` prints two numbers: latent L1 (lower is closer, but it rewards blur) and **detail**
(1.00 = as detailed as reality). The deterministic predictor's 1 s dream has detail ≈ 0.50.

## Controls (live_view.py)

`W/S` throttle/brake · `A/D` steer · `P` autopilot · `M` dream mode (needs ~1.4 s of driving first) · `ESC` quit

## Files

- `config.yaml` — every setting (camera, towns, model sizes, training)
- `collect.py` — synchronous CARLA recording, autopilot + random takeovers for action diversity
- `encode.py` — caches V-JEPA 2 (`facebook/vjepa2-vitl-fpc64-256`) and SD-VAE latents
- `models.py` — `WorldModel` (block-causal transformer, V-JEPA 2-AC style) and `LatentDecoder` (UNet, v-pred)
- `train_predictor.py`, `train_decoder.py`, `live_view.py`, `render_episode.py`

## Next steps once this works

1. More data (100k+ frames) and longer `rollout_steps` (3–4) for more stable dreams.
2. More cameras: encode each view, add a camera embedding, and predict all views jointly.
3. Higher resolution: swap to the 384px V-JEPA 2 checkpoint (`facebook/vjepa2-vitl-fpc64-384` or larger).
4. Use the predictor for planning: score candidate action sequences by imagined outcomes.
