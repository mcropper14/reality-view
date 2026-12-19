"""World-model predictor (latent dynamics) and diffusion decoder (latents -> pixels)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import ACTION_DIM, resolve

try:  # FlexAttention: ~2x faster than SDPA for the block-causal mask. Used for training (fixed shapes).
    from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention
    _flex = torch.compile(flex_attention, dynamic=False)
except Exception:  # pragma: no cover
    BlockMask, _flex = None, None


# --------------------------------------------------------------------------------------------------
# Predictor: block-causal transformer over frames, in the style of V-JEPA 2-AC.
# Each frame contributes [action token, 256 patch tokens]. Tokens of frame t attend to frames <= t.
# Output at frame t = predicted V-JEPA latents of frame t+1 (as a residual on frame t).
# --------------------------------------------------------------------------------------------------
class Block(nn.Module):
    def __init__(self, d, heads, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.heads = heads
        self.drop = nn.Dropout(dropout)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        h = int(d * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, d))

    def forward(self, x, mask):
        B, L, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, L, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        if BlockMask is not None and isinstance(mask, BlockMask):
            a = _flex(q, k, v, block_mask=mask)
        else:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, L, D)))
        return x + self.drop(self.mlp(self.n2(x)))


class WorldModel(nn.Module):
    def __init__(self, enc_dim=1024, n_tokens=256, action_dim=ACTION_DIM, dim=512, depth=12, heads=8, max_frames=16,
                 dropout=0.0):
        super().__init__()
        self.kwargs = dict(enc_dim=enc_dim, n_tokens=n_tokens, action_dim=action_dim, dim=dim, depth=depth,
                           heads=heads, max_frames=max_frames, dropout=dropout)
        self.inp = nn.Linear(enc_dim, dim)
        self.act = nn.Sequential(nn.Linear(action_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.pos = nn.Parameter(torch.randn(1, 1, n_tokens, dim) * 0.02)
        self.tpos = nn.Parameter(torch.randn(1, max_frames, 1, dim) * 0.02)
        self.blocks = nn.ModuleList(Block(dim, heads, dropout=dropout) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, enc_dim)
        nn.init.zeros_(self.out.weight)  # start as "next frame = this frame"
        nn.init.zeros_(self.out.bias)
        self._masks = {}

    def _mask(self, T, N, dev):
        # FlexAttention for training and inference on CUDA. It compiles once per sequence length; rollouts use a
        # sliding window of at most `context` frames, so only a handful of lengths ever occur.
        use_flex = _flex is not None and dev.type == "cuda"
        key = (T, N, dev, use_flex)
        if key not in self._masks:
            if use_flex:
                L, P = T * (N + 1), N + 1
                self._masks[key] = create_block_mask(lambda b, h, q, k: (q // P) >= (k // P), None, None, L, L,
                                                     device=dev)
            else:
                fid = torch.arange(T, device=dev).repeat_interleave(N + 1)
                self._masks[key] = fid[:, None] >= fid[None, :]
        return self._masks[key]

    def forward(self, z, a):
        """z: (B,T,N,E) normalised latents; a: (B,T,A) action taken after each frame -> (B,T,N,E) next latents."""
        B, T, N, _ = z.shape
        x = self.inp(z) + self.pos + self.tpos[:, :T]
        at = self.act(a).unsqueeze(2) + self.tpos[:, :T]
        x = torch.cat([at, x], dim=2).reshape(B, T * (N + 1), -1)
        mask = self._mask(T, N, z.device)
        for blk in self.blocks:
            x = blk(x, mask)
        x = self.norm(x).view(B, T, N + 1, -1)[:, :, 1:]
        return z + self.out(x)

    def rollout(self, z_ctx, actions, max_ctx):
        """Autoregressive imagination.
        z_ctx: (B,T0,N,E); actions: (B,T0+H-1,A), actions[:,t] follows frame t. Returns (B,H,N,E)."""
        T0 = z_ctx.shape[1]
        H = actions.shape[1] - T0 + 1
        zs, preds = z_ctx, []
        for _ in range(H):
            T = zs.shape[1]
            s = max(0, T - max_ctx)
            p = self(zs[:, s:], actions[:, s:T])[:, -1:]
            preds.append(p)
            zs = torch.cat([zs, p], dim=1)
        return torch.cat(preds, dim=1)


# --------------------------------------------------------------------------------------------------
# Decoder: latent diffusion. Generates a 4x32x32 SD-VAE latent conditioned on the 16x16 V-JEPA token
# grid (projected + upsampled and concatenated to the noisy input). v-prediction, zero-terminal-SNR.
# --------------------------------------------------------------------------------------------------
SCHED_KW = dict(num_train_timesteps=1000, beta_schedule="scaled_linear", beta_start=0.00085, beta_end=0.012,
                prediction_type="v_prediction", rescale_betas_zero_snr=True, clip_sample=False)


def train_scheduler():
    from diffusers import DDPMScheduler
    return DDPMScheduler(**SCHED_KW)


class LatentDecoder(nn.Module):
    def __init__(self, enc_dim=1024, grid=16, cond_channels=64, block_channels=(128, 256, 384, 512)):
        super().__init__()
        from diffusers import UNet2DModel

        self.kwargs = dict(enc_dim=enc_dim, grid=grid, cond_channels=cond_channels,
                           block_channels=list(block_channels))
        self.grid = grid
        self.cond = nn.Sequential(
            nn.Conv2d(enc_dim, 256, 1), nn.GroupNorm(32, 256), nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(256, cond_channels, 3, padding=1),
        )
        self.unet = UNet2DModel(
            sample_size=grid * 2, in_channels=4 + cond_channels, out_channels=4, layers_per_block=2,
            block_out_channels=tuple(block_channels),
            down_block_types=("DownBlock2D", "AttnDownBlock2D", "AttnDownBlock2D", "DownBlock2D"),
            up_block_types=("UpBlock2D", "AttnUpBlock2D", "AttnUpBlock2D", "UpBlock2D"),
            attention_head_dim=64,
        )

    def cond_map(self, z):
        """z: (B,N,E) normalised V-JEPA tokens -> (B,C,32,32)."""
        B, N, E = z.shape
        return self.cond(z.transpose(1, 2).reshape(B, E, self.grid, self.grid))

    def forward(self, x_t, t, z=None, cond=None):
        cond = self.cond_map(z) if cond is None else cond
        return self.unet(torch.cat([x_t, cond.to(x_t.dtype)], dim=1), t).sample

    @torch.no_grad()
    def sample(self, z, steps=20, generator=None, noise=None):
        """noise: optional fixed starting noise (B,4,32,32). Reusing the same noise for every frame of a video
        keeps the decoder's free choices (textures, colours) consistent, which reduces flicker."""
        from diffusers import DDIMScheduler

        sched = DDIMScheduler(**SCHED_KW, timestep_spacing="trailing")
        sched.set_timesteps(steps, device=z.device)
        cond = self.cond_map(z)
        if noise is None:
            noise = torch.randn(z.shape[0], 4, self.grid * 2, self.grid * 2, device=z.device, generator=generator)
        x = noise.to(z.device, torch.float32)
        for t in sched.timesteps:
            v = self(x, t.expand(x.shape[0]), cond=cond)
            x = sched.step(v.float(), t, x).prev_sample
        return x


def cosine_lr(step, warmup, total):
    if step < warmup:
        return step / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


# --------------------------------------------------------------------------------------------------
# Generative predictor: rectified flow in V-JEPA latent space. Instead of one averaged (blurry) guess of the
# next frame, it turns noise into a *plausible* next frame in a few Euler steps, conditioned on the context
# frames, the actions and (optionally) the deterministic predictor's mean guess, which it then only has to
# "add detail" to. DiT-style blocks with adaLN conditioning on the flow time.
# --------------------------------------------------------------------------------------------------
def timestep_embedding(t, dim=256):
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * 1000.0 * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class AdaBlock(nn.Module):
    def __init__(self, d, heads, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.heads = heads
        self.n1 = nn.LayerNorm(d, elementwise_affine=False)
        self.n2 = nn.LayerNorm(d, elementwise_affine=False)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        h = int(d * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, d))
        self.drop = nn.Dropout(dropout)
        self.ada = nn.Linear(d, 6 * d)
        nn.init.zeros_(self.ada.weight)  # every block starts as the identity
        nn.init.zeros_(self.ada.bias)

    def forward(self, x, c):
        B, L, D = x.shape
        s1, b1, g1, s2, b2, g2 = self.ada(F.silu(c))[:, None].chunk(6, dim=-1)
        q, k, v = self.qkv(self.n1(x) * (1 + s1) + b1).view(B, L, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v)  # full attention -> flash kernel
        x = x + g1 * self.drop(self.proj(a.transpose(1, 2).reshape(B, L, D)))
        return x + g2 * self.drop(self.mlp(self.n2(x) * (1 + s2) + b2))


class FlowWorldModel(nn.Module):
    def __init__(self, enc_dim=1024, n_tokens=256, action_dim=ACTION_DIM, dim=512, depth=12, heads=8, max_frames=16,
                 dropout=0.0, use_mean=True):
        super().__init__()
        self.kwargs = dict(enc_dim=enc_dim, n_tokens=n_tokens, action_dim=action_dim, dim=dim, depth=depth,
                           heads=heads, max_frames=max_frames, dropout=dropout, use_mean=use_mean)
        self.use_mean = use_mean
        self.inp = nn.Linear(enc_dim, dim)
        self.tgt = nn.Linear(enc_dim * (2 if use_mean else 1), dim)
        self.act = nn.Sequential(nn.Linear(action_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.temb = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.pos = nn.Parameter(torch.randn(1, 1, n_tokens, dim) * 0.02)
        self.tpos = nn.Parameter(torch.randn(1, max_frames, 1, dim) * 0.02)
        self.blocks = nn.ModuleList(AdaBlock(dim, heads, dropout=dropout) for _ in range(depth))
        self.norm_out = nn.LayerNorm(dim, elementwise_affine=False)
        self.ada_out = nn.Linear(dim, 2 * dim)
        self.out = nn.Linear(dim, enc_dim)
        for m in (self.ada_out, self.out):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x_t, t, z, a, mean=None):
        """x_t: (B,N,E) noisy target; t: (B,) in [0,1]; z: (B,T,N,E) context; a: (B,T,A) actions after each context
        frame (the last one leads to the target); mean: (B,N,E) deterministic guess. Returns velocity (B,N,E)."""
        B, T, N, _ = z.shape
        c = self.temb(timestep_embedding(t))
        ctx = self.inp(z) + self.pos + self.tpos[:, :T]
        at = self.act(a).unsqueeze(2) + self.tpos[:, :T]
        ctx = torch.cat([at, ctx], dim=2).reshape(B, T * (N + 1), -1)
        tg = self.tgt(x_t if mean is None else torch.cat([x_t, mean.to(x_t.dtype)], dim=-1))
        tg = tg + self.pos[:, 0] + self.tpos[:, T]
        x = torch.cat([ctx, tg], dim=1)
        for blk in self.blocks:
            x = blk(x, c)
        s, b = self.ada_out(F.silu(c))[:, None].chunk(2, dim=-1)
        return self.out(self.norm_out(x[:, -N:]) * (1 + s) + b)

    @torch.no_grad()
    def sample(self, z, a, mean=None, steps=10, noise=None, generator=None, temperature=1.0):
        """temperature < 1 starts from shrunken noise: fewer invented details, a bit less sharpness."""
        B, _, N, E = z.shape
        if noise is None:
            noise = torch.randn(B, N, E, device=z.device, generator=generator)
        x = noise.float() * temperature
        ts = torch.linspace(0, 1, steps + 1, device=z.device)
        for i in range(steps):
            x = x + (ts[i + 1] - ts[i]) * self(x, ts[i].expand(B), z, a, mean).float()
        return F.layer_norm(x, (E,))  # back onto the (layer-normalised) latent manifold


class GenerativePredictor(nn.Module):
    """Same `rollout` interface as WorldModel, so live_view / render_episode / finetune_decoder work unchanged.
    `seed` fixes the sampling noise per call, so consecutive video frames make consistent choices."""

    def __init__(self, flow, base, steps=10, seed=0, temperature=1.0):
        super().__init__()
        self.flow, self.base, self.steps, self.seed, self.temperature = flow, base, steps, seed, temperature

    @torch.no_grad()
    def rollout(self, z_ctx, actions, max_ctx):
        T0 = z_ctx.shape[1]
        H = actions.shape[1] - T0 + 1
        g = None if self.seed is None else torch.Generator(z_ctx.device).manual_seed(self.seed)
        zs, preds = z_ctx, []
        for _ in range(H):
            T = zs.shape[1]
            s = max(0, T - max_ctx)
            zw, aw = zs[:, s:], actions[:, s:T]
            mean = self.base(zw, aw)[:, -1] if (self.flow.use_mean and self.base is not None) else None
            p = self.flow.sample(zw, aw, mean, steps=self.steps, generator=g,
                                 temperature=self.temperature)[:, None].to(zs.dtype)
            preds.append(p)
            zs = torch.cat([zs, p], dim=1)
        return torch.cat(preds, dim=1)


def load_predictor(path, dev, sample_steps=None, temperature=1.0):
    """Loads a deterministic WorldModel or a GenerativePredictor (flow checkpoint); both expose `.rollout`."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("type") == "flow":
        base = None
        if ck["kwargs"].get("use_mean", False):
            base, _ = load_predictor(resolve(ck["base"]), dev)
        flow = FlowWorldModel(**ck["kwargs"])
        flow.load_state_dict(ck["ema"] if "ema" in ck else ck["model"])
        m = GenerativePredictor(flow, base, steps=sample_steps or ck.get("sample_steps", 10),
                                temperature=temperature)
        return m.to(dev).eval(), ck
    m = WorldModel(**ck["kwargs"])
    m.load_state_dict(ck["model"])
    return m.to(dev).eval(), ck


def load_decoder(path, dev, ema=True):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = LatentDecoder(**ck["kwargs"])
    m.load_state_dict(ck["ema" if ema and "ema" in ck else "model"])
    return m.to(dev).eval(), ck
