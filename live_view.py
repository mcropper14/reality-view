"""Live "reality view" in CARLA.

Panels:  [ CARLA camera ]  [ what the model sees (decoded V-JEPA latent) ]  [ what it dreams +N steps ahead ]

Keys:  W/S or arrows  throttle / brake      A/D or arrows  steer
       P   toggle autopilot
       M   dream mode: CARLA freezes and you keep driving *inside the world model* (pure imagination)
       ESC quit

Start CARLA first:  ~/CARLA_0.9.16/CarlaUE4.sh -RenderOffScreen
"""
import argparse
import random
import time
from collections import deque

import carla
import numpy as np
import pygame
import torch

from carla_utils import (attach_camera, destroy, get_image, image_to_bgr, load_town, set_async, set_sync,
                         spawn_ego, spawn_npcs)
from common import ACTION_DIM, SDVAE, VJEPAEncoder, ctrl_to_vec, device, load_config, norm_feats, resolve
from data import window_actions
from models import load_decoder, load_predictor


class Brain:
    def __init__(self, cfg, dev, predictor_ckpt, decoder_ckpt):
        self.dev, self.cfg = dev, cfg
        self.enc = VJEPAEncoder(cfg["encode"]["vjepa_repo"], dev, size=cfg["carla"]["image_size"])
        self.vae = SDVAE(cfg["encode"]["vae_repo"], dev)
        self.pred, ck = load_predictor(predictor_ckpt, dev)
        self.dec, _ = load_decoder(decoder_ckpt, dev)
        self.T, self.stride = ck["context"], ck["stride"]
        self.steps = cfg["live"]["sample_steps"]
        g = torch.Generator(dev).manual_seed(0)
        grid = self.dec.grid * 2
        self.noise = torch.randn(2, 4, grid, grid, device=dev, generator=g)  # same noise every frame -> less flicker

    @torch.no_grad()
    def encode(self, rgb):
        return norm_feats(self.enc(rgb[None]))[0]  # (N,E)

    @torch.no_grad()
    def decode(self, z):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lat = self.dec.sample(z, steps=self.steps, noise=self.noise[:z.shape[0]])
        return self.vae.decode(lat)

    @torch.no_grad()
    def imagine(self, z_ctx, a_ctx, a_future):
        """z_ctx (T,N,E), a_ctx (T-1,A), a_future (H,A) -> (H,N,E)."""
        a = torch.as_tensor(np.concatenate([a_ctx, a_future]), device=self.dev).float()[None]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.pred.rollout(z_ctx[None], a, max_ctx=self.T)[0].float()


class Keyboard:
    def __init__(self):
        self.steer = 0.0

    def action(self):
        k = pygame.key.get_pressed()
        throttle = 0.6 if (k[pygame.K_w] or k[pygame.K_UP]) else 0.0
        brake = 1.0 if (k[pygame.K_s] or k[pygame.K_DOWN]) else 0.0
        target = (-0.5 if (k[pygame.K_a] or k[pygame.K_LEFT]) else 0.0) + (0.5 if (k[pygame.K_d] or k[pygame.K_RIGHT]) else 0.0)
        self.steer += (target - self.steer) * 0.3
        return carla.VehicleControl(throttle=throttle, steer=float(self.steer), brake=brake)


def blit(screen, font, rgb, x, scale, label):
    surf = pygame.surfarray.make_surface(np.ascontiguousarray(rgb.swapaxes(0, 1)))
    if scale != 1:
        surf = pygame.transform.scale(surf, (rgb.shape[1] * scale, rgb.shape[0] * scale))
    screen.blit(surf, (x, 0))
    screen.blit(font.render(label, True, (255, 255, 0)), (x + 8, 6))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--predictor", default="runs/predictor/best.pt")
    ap.add_argument("--decoder", default=None, help="default: runs/decoder_ft/last.pt if it exists, else runs/decoder/last.pt")
    ap.add_argument("--town", default=None)
    ap.add_argument("--max-steps", type=int, default=0, help="quit after N steps (0 = run until ESC)")
    args = ap.parse_args()
    if args.decoder is None:
        args.decoder = "runs/decoder_ft/last.pt" if resolve("runs/decoder_ft/last.pt").exists() else "runs/decoder/last.pt"
        print(f"decoder: {args.decoder}")
    cfg = load_config(args.config)
    c, lc = cfg["carla"], cfg["live"]
    dev = device()
    brain = Brain(cfg, dev, resolve(args.predictor), resolve(args.decoder))
    T, s, H = brain.T, brain.stride, lc["dream_horizon"]
    dt = s / c["fps"]

    pygame.init()
    size, scale = c["image_size"], lc["window_scale"]
    W = size * scale
    screen = pygame.display.set_mode((3 * W, W + 28))
    pygame.display.set_caption("Reality View — CARLA world model")
    font = pygame.font.SysFont(None, 26)
    kb = Keyboard()

    client = carla.Client(c["host"], c["port"])
    client.set_timeout(c["timeout"])
    world = load_town(client, args.town or lc["town"])
    tm = client.get_trafficmanager(c["tm_port"])
    set_sync(world, c["fps"])
    tm.set_synchronous_mode(True)
    ego, cam, npc_ids = None, None, []
    try:
        ego = spawn_ego(world, c["ego_blueprint"])
        cam, q = attach_camera(world, ego, size, c["fov"], c["camera_pos"])
        npc_ids = spawn_npcs(client, world, lc["num_npc_vehicles"], c["tm_port"])
        autopilot = False
        dream_mode = False
        span = (T - 1) * s + 1
        hist_z, hist_a = deque(maxlen=span), deque(maxlen=span)
        dz, da = deque(maxlen=T), deque(maxlen=T - 1)
        real = np.zeros((size, size, 3), np.uint8)
        seen = dream = real
        clock = pygame.time.Clock()

        running, steps = True, 0
        while running:
            steps += 1
            if args.max_steps and steps > args.max_steps:
                break
            for e in pygame.event.get():
                if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                    running = False
                elif e.type == pygame.KEYDOWN and e.key == pygame.K_p and not dream_mode:
                    autopilot = not autopilot
                    ego.set_autopilot(autopilot, c["tm_port"])
                elif e.type == pygame.KEYDOWN and e.key == pygame.K_m and len(hist_z) == span:
                    dream_mode = not dream_mode
                    if dream_mode:  # seed the imagination with the real recent history
                        dz = deque(list(hist_z)[::s], maxlen=T)
                        da = deque(window_actions(np.stack(hist_a), 0, T - 1, s), maxlen=T - 1)

            user = kb.action()
            t0 = time.time()
            if not dream_mode:
                if not autopilot:
                    ego.apply_control(user)
                frame = world.tick()
                real = image_to_bgr(get_image(q, frame))[:, :, ::-1].copy()
                applied = ego.get_control() if autopilot else user
                hist_z.append(brain.encode(real))
                hist_a.append(ctrl_to_vec(applied))
                if len(hist_z) == span:
                    z_ctx = torch.stack(list(hist_z)[::s])
                    a_ctx = window_actions(np.stack(hist_a), 0, T - 1, s).reshape(-1, ACTION_DIM)
                    a_fut = np.repeat(ctrl_to_vec(applied)[None], H, axis=0)
                    future = brain.imagine(z_ctx, a_ctx, a_fut)
                    seen, dream = brain.decode(torch.stack([hist_z[-1], future[-1]]))
                labels = ["CARLA (real)", "Model sees", f"Model dreams +{H * dt:.1f}s"]
            else:
                a = ctrl_to_vec(user)
                nxt = brain.imagine(torch.stack(list(dz)), np.stack(list(da)).reshape(-1, ACTION_DIM), a[None])[0]
                dz.append(nxt)
                da.append(a)
                dream = brain.decode(nxt[None])[0]
                seen = dream
                labels = ["CARLA (frozen)", "DREAM: you are driving", "inside the world model"]
                clock.tick(1.0 / dt)

            blit(screen, font, real, 0, scale, labels[0])
            blit(screen, font, seen, W, scale, labels[1])
            blit(screen, font, dream, 2 * W, scale, labels[2])
            pygame.draw.rect(screen, (0, 0, 0), (0, W, 3 * W, 28))
            status = (f"{'AUTOPILOT' if autopilot else 'MANUAL'}  {'DREAM' if dream_mode else 'REAL'}   "
                      f"{1000 * (time.time() - t0):.0f} ms/step   WASD drive  P autopilot  M dream  ESC quit")
            screen.blit(font.render(status, True, (220, 220, 220)), (8, W + 5))
            pygame.display.flip()
    finally:
        if cam is not None:
            cam.stop()
            cam.destroy()
        destroy(client, npc_ids + ([ego.id] if ego is not None else []))
        tm.set_synchronous_mode(False)
        set_async(world)
        pygame.quit()


if __name__ == "__main__":
    main()
