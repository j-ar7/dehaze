"""
Shared machinery for the diffusion dehazing methods (one file per method, all built on this).

Every method file (ddpm_vpred.py, ddpm_x0.py, ddpm_residual.py) only defines
what is specific to that method - the network, the noise schedule, what is diffused, what the network outputs
and the loss - as a `Method`, then calls `run(METHOD)`. Everything below is identical for all of them, so
differences in the results come from the method and nothing else:

  * data       RESIDE-6K at ORIGINAL resolution. Training: random native-pixel crops of the 400x400 training
               images (+ horizontal flip). Testing: the full-size original test images (620x460, 548x412, ...).
  * sampling   20-step DDIM; test images are dehazed tile by tile (overlapping tiles blended with a Hann window)
               because the networks are trained on crops.
  * training   same optimiser family, warm-up + cosine LR, EMA weights, gradient clipping, same checkpointing.
  * metrics    PSNR, SSIM, CIEDE2000, LPIPS on the full original-size image (same code as dcp.py).

Usage (per method file):
    python <method>.py train --epochs 12                 # trains; re-running the same command resumes it
    python <method>.py eval                              # full test set -> results_<method>/
    python <method>.py train --benchmark                 # 1-minute speed test + time estimates, then exits
"""
import argparse
import copy
import csv
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import peak_signal_noise_ratio as psnr_fn
from skimage.metrics import structural_similarity as ssim_fn
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset

IMG_EXT = (".png", ".jpg", ".jpeg")
RESIDUAL_SCALE = 0.5  # residual = (clear - hazy) * 0.5 lies in [-1, 1]; dehazed = hazy + 2 * residual


# ----------------------------------------------------------------------------
# What a method is
# ----------------------------------------------------------------------------
@dataclass
class Method:
    name: str                              # used for folder names: runs/<name>, results_<name>
    label: str                             # human-readable name for logs / tables
    build_model: Callable[[int], nn.Module]  # build_model(tile) -> network; forward(x_t, hazy, t)
    schedule: str                          # "cosine" | "linear"
    diffuse: str                           # "clear" (diffuse the clean image) | "residual" (diffuse (clear-hazy)/2)
    output: str                            # "v" (network predicts v) | "x0" (predicts the diffused quantity itself)
    loss: Callable                         # loss(args, out, x_start, x_t, noise, ab) -> scalar tensor
    lr: float
    weight_decay: float
    add_args: Optional[Callable] = None    # hook: add method-specific command-line options to the train parser


# ----------------------------------------------------------------------------
# Diffusion maths
# ----------------------------------------------------------------------------
def cosine_schedule(timesteps, s=0.008):
    x = torch.linspace(0, timesteps, timesteps + 1)
    ac = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    ac = ac / ac[0]
    betas = torch.clamp(1 - (ac[1:] / ac[:-1]), 0.0001, 0.9999)
    return torch.cumprod(1.0 - betas, dim=0)


def linear_schedule(timesteps, beta_start=1e-4, beta_end=0.02):
    betas = torch.linspace(beta_start, beta_end, timesteps)
    return torch.cumprod(1.0 - betas, dim=0)


def make_alphas_cumprod(m, timesteps):
    return (cosine_schedule if m.schedule == "cosine" else linear_schedule)(timesteps)


def q_sample(x_start, t, alphas_cumprod):
    """Forward process: noise x_start up to step t."""
    noise = torch.randn_like(x_start)
    ab = alphas_cumprod[t].view(-1, 1, 1, 1)
    return torch.sqrt(ab) * x_start + torch.sqrt(1.0 - ab) * noise, noise


def to_diffused(m, clear, hazy):
    return (clear - hazy) * RESIDUAL_SCALE if m.diffuse == "residual" else clear


def to_image(m, x, hazy):
    """The sampler's final diffused quantity -> dehazed image in [-1, 1]."""
    return (hazy + x / RESIDUAL_SCALE).clamp(-1, 1) if m.diffuse == "residual" else x


def vpred_loss(args, out, x_start, x_t, noise, ab):
    """v-prediction MSE + l1_weight * L1 on the implied clean estimate (needs args.l1_weight)."""
    sqrt_ab, sqrt_1m = torch.sqrt(ab), torch.sqrt(1.0 - ab)
    v_target = sqrt_ab * noise - sqrt_1m * x_start
    pred_x0 = (sqrt_ab * x_t - sqrt_1m * out).clamp(-1, 1)
    return F.mse_loss(out, v_target) + args.l1_weight * F.l1_loss(pred_x0, x_start)


def l1_loss(args, out, x_start, x_t, noise, ab):
    return F.l1_loss(out, x_start)


@torch.no_grad()
def ddim_sample(model, m, hazy, alphas_cumprod, noise, ddim_steps=20, total_timesteps=1000):
    """Deterministic DDIM (eta = 0) starting from `noise`. hazy/noise: (B,3,H,W) in [-1,1]. Returns dehazed (B,3,H,W)."""
    model.eval()
    device, b = hazy.device, hazy.shape[0]
    ratio = total_timesteps // ddim_steps
    steps = torch.arange(total_timesteps - 1, -1, -ratio, device=device).long()
    steps_prev = torch.cat([steps[1:], torch.tensor([-1], device=device)])
    x = noise.clone()
    for t, t_prev in zip(steps, steps_prev):
        t_batch = torch.full((b,), int(t), device=device, dtype=torch.long)
        ab_t = alphas_cumprod[t].view(1, 1, 1, 1)
        ab_prev = alphas_cumprod[t_prev].view(1, 1, 1, 1) if t_prev >= 0 else torch.ones(1, 1, 1, 1, device=device)
        out = model(x, hazy, t_batch)
        if m.output == "v":
            pred_x0 = (torch.sqrt(ab_t) * x - torch.sqrt(1.0 - ab_t) * out).clamp(-1.0, 1.0)
        else:
            pred_x0 = out.clamp(-1.0, 1.0)
        pred_eps = (x - torch.sqrt(ab_t) * pred_x0) / torch.sqrt(1.0 - ab_t)
        x = torch.sqrt(ab_prev) * pred_x0 + torch.sqrt(1.0 - ab_prev) * pred_eps
    return to_image(m, x, hazy)


def seeded_noise(shape, seed):
    return torch.randn(shape, generator=torch.Generator().manual_seed(int(seed)))


def update_ema(ema_model, model, decay):
    with torch.no_grad():
        e, p = list(ema_model.parameters()), list(model.parameters())
        torch._foreach_mul_(e, decay)
        torch._foreach_add_(e, p, alpha=1 - decay)


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def list_pairs(root, split):
    hazy_dir, gt_dir = Path(root) / split / "hazy", Path(root) / split / "GT"
    hazy = sorted(p.name for p in hazy_dir.iterdir() if p.suffix.lower() in IMG_EXT)
    gt = sorted(p.name for p in gt_dir.iterdir() if p.suffix.lower() in IMG_EXT)
    assert hazy == gt, f"{split}: hazy and GT folders must contain identical filenames"
    return hazy_dir, gt_dir, hazy


def pil_to_tensor(img):
    """PIL RGB -> float tensor (3,H,W) in [-1, 1]."""
    return torch.from_numpy(np.asarray(img, dtype=np.float32).copy() / 127.5 - 1.0).permute(2, 0, 1)


def load_pair(hazy_dir, gt_dir, name):
    hazy = Image.open(Path(hazy_dir) / name).convert("RGB")
    gt = Image.open(Path(gt_dir) / name).convert("RGB")
    if gt.size != hazy.size:  # never happens in RESIDE-6K, but keeps a custom dataset from crashing
        gt = gt.resize(hazy.size, Image.BICUBIC)
    return hazy, gt


class CropDataset(Dataset):
    """Training data: a random native-resolution `crop` x `crop` window (same window for hazy and clear) + flip.
    Returns (clear, hazy). `per_image` > 1 draws several crops per image per epoch."""

    def __init__(self, hazy_dir, gt_dir, names, crop, per_image=1):
        self.hazy_dir, self.gt_dir, self.names, self.crop, self.per_image = hazy_dir, gt_dir, names, crop, per_image

    def __len__(self):
        return len(self.names) * self.per_image

    def __getitem__(self, i):
        hazy, gt = load_pair(self.hazy_dir, self.gt_dir, self.names[i % len(self.names)])
        w, h = hazy.size
        c = self.crop
        if w < c or h < c:
            raise ValueError(f"{self.names[i % len(self.names)]} is {w}x{h}, smaller than the {c}px crop")
        x0 = int(torch.randint(0, w - c + 1, (1,)).item())
        y0 = int(torch.randint(0, h - c + 1, (1,)).item())
        box = (x0, y0, x0 + c, y0 + c)
        hazy, gt = hazy.crop(box), gt.crop(box)
        if torch.rand(1).item() < 0.5:
            hazy, gt = hazy.transpose(Image.FLIP_LEFT_RIGHT), gt.transpose(Image.FLIP_LEFT_RIGHT)
        return pil_to_tensor(gt), pil_to_tensor(hazy)


def pad_to(x, size):
    """Replicate-pad a (B,C,H,W) tensor on the bottom/right so both sides are at least `size`."""
    h, w = x.shape[-2:]
    ph, pw = max(0, size - h), max(0, size - w)
    return F.pad(x, (0, pw, 0, ph), mode="replicate") if (ph or pw) else x


def make_val_crops(root, tile, n):
    """n evenly spread test images -> their centre tile x tile crops, kept in memory for the per-epoch check."""
    hazy_dir, gt_dir, names = list_pairs(root, "test")
    idx = np.linspace(0, len(names) - 1, min(n, len(names))).round().astype(int)
    hz, gt = [], []
    for i in idx:
        h_img, g_img = load_pair(hazy_dir, gt_dir, names[i])
        h_t, g_t = pad_to(pil_to_tensor(h_img)[None], tile), pad_to(pil_to_tensor(g_img)[None], tile)
        H, W = h_t.shape[-2:]
        top, left = (H - tile) // 2, (W - tile) // 2
        hz.append(h_t[..., top:top + tile, left:left + tile])
        gt.append(g_t[..., top:top + tile, left:left + tile])
    return torch.cat(gt), torch.cat(hz)


# ----------------------------------------------------------------------------
# Tiled full-resolution sampling
# ----------------------------------------------------------------------------
def tile_starts(length, tile, stride):
    if length <= tile:
        return [0]
    pos = list(range(0, length - tile + 1, stride))
    if pos[-1] != length - tile:
        pos.append(length - tile)
    return pos


def tile_grid(h, w, tile, overlap):
    stride = tile - overlap
    return [(y, x) for y in tile_starts(max(h, tile), tile, stride) for x in tile_starts(max(w, tile), tile, stride)]


@torch.no_grad()
def dehaze_tiled(model, m, hazy, alphas_cumprod, args, tile, overlap, seed):
    """hazy: (1,3,H,W) in [-1,1] on the model's device, any size. Returns the dehazed image, same shape.
    Overlapping tiles are blended with a Hann window; every tile gets its own reproducible noise."""
    device = hazy.device
    H, W = hazy.shape[-2:]
    padded = pad_to(hazy, tile)
    coords = tile_grid(H, W, tile, overlap)
    win1d = torch.hann_window(tile, periodic=False).clamp_min(0.05)
    weight = (win1d[:, None] * win1d[None, :])[None, None].to(device)
    accum = torch.zeros_like(padded)
    wsum = torch.zeros(1, 1, *padded.shape[-2:], device=device)
    for start in range(0, len(coords), args.tile_batch):
        chunk = coords[start:start + args.tile_batch]
        batch = torch.cat([padded[..., y:y + tile, x:x + tile] for y, x in chunk])
        noise = torch.stack([seeded_noise((3, tile, tile), seed + start + k) for k in range(len(chunk))]).to(device)
        out = ddim_sample(model, m, batch, alphas_cumprod, noise, args.ddim_steps, args.timesteps)
        for k, (y, x) in enumerate(chunk):
            accum[..., y:y + tile, x:x + tile] += out[k:k + 1] * weight
            wsum[..., y:y + tile, x:x + tile] += weight
    return (accum / wsum.clamp_min(1e-6))[..., :H, :W]


# ----------------------------------------------------------------------------
# Helpers: device, images, metrics
# ----------------------------------------------------------------------------
def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def to_uint8(x):
    """(3,H,W) in [-1,1] -> (H,W,3) uint8."""
    return ((x.detach().cpu().clamp(-1, 1) + 1) / 2 * 255).round().byte().permute(1, 2, 0).numpy()


def count_params(model):
    return sum(p.numel() for p in model.parameters()) / 1e6


def load_lpips():
    try:
        import lpips
    except ImportError:
        print("[warn] lpips not installed -> skipping LPIPS (pip install lpips)")
        return None
    return lpips.LPIPS(net="alex", verbose=False).eval()


def compute_metrics(pred, gt, lpips_net=None):
    """pred, gt: uint8 (H,W,3). Identical to dcp.py, so numbers are comparable across methods."""
    out = {
        "psnr": psnr_fn(gt, pred, data_range=255),
        "ssim": ssim_fn(gt, pred, channel_axis=2, data_range=255),
        "ciede2000": float(deltaE_ciede2000(rgb2lab(gt), rgb2lab(pred)).mean()),
    }
    if lpips_net is not None:
        to_t = lambda x: torch.from_numpy(x).permute(2, 0, 1)[None].float() / 127.5 - 1.0
        with torch.no_grad():
            out["lpips"] = float(lpips_net(to_t(pred), to_t(gt)).item())
    return out


def avg_tiles_per_test_image(root, tile, overlap, names=None):
    hazy_dir, _, all_names = list_pairs(root, "test")
    counts = []
    for n in (names or all_names):
        w, h = Image.open(hazy_dir / n).size  # header only, no decoding
        counts.append(len(tile_grid(h, w, tile, overlap)))
    return float(np.mean(counts))


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
@torch.no_grad()
def quick_validate(ema_model, m, val_clear, val_hazy, alphas_cumprod, device, args):
    """Per-epoch sanity check: dehaze a few fixed test crops and score them (cheap, not the final result)."""
    hazy = val_hazy.to(device)
    noise = torch.stack([seeded_noise(val_hazy.shape[1:], args.seed + i) for i in range(len(val_hazy))]).to(device)
    out = ddim_sample(ema_model, m, hazy, alphas_cumprod, noise, args.ddim_steps, args.timesteps)
    ps, ss = [], []
    for i in range(len(out)):
        pred, gt = to_uint8(out[i]), to_uint8(val_clear[i])
        ps.append(psnr_fn(gt, pred, data_range=255))
        ss.append(ssim_fn(gt, pred, channel_axis=2, data_range=255))
    return float(np.mean(ps)), float(np.mean(ss))


def save_atomic(obj, path):
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def benchmark(m, args, device, model, loader, optimizer, alphas_cumprod, tile):
    """Time a few real training steps and one batch of tiles, then print how long a run / the full test will take."""
    model.train()
    it = iter(loader)
    times = []
    for step in range(13):
        try:
            clear, hazy = next(it)
        except StopIteration:  # fewer batches than benchmark steps (tiny --train_limit): start over
            it = iter(loader)
            clear, hazy = next(it)
        clear, hazy = clear.to(device), hazy.to(device)
        t = torch.randint(0, args.timesteps, (clear.shape[0],), device=device).long()
        sync(device)
        t0 = time.perf_counter()
        x_start = to_diffused(m, clear, hazy)
        x_t, noise = q_sample(x_start, t, alphas_cumprod)
        ab = alphas_cumprod[t].view(-1, 1, 1, 1)
        optimizer.zero_grad()
        loss = m.loss(args, model(x_t, hazy, t), x_start, x_t, noise, ab)
        loss.backward()
        optimizer.step()
        sync(device)
        if step >= 3:  # first steps include one-off compilation / allocation
            times.append(time.perf_counter() - t0)
    s_step = float(np.mean(times))
    steps_per_epoch = len(loader)

    overlap = args.overlap if args.overlap is not None else tile // 4
    nb = args.tile_batch
    hz = torch.randn(nb, 3, tile, tile, device=device)
    ema = copy.deepcopy(model)
    ddim_sample(ema, m, hz, alphas_cumprod, hz, args.ddim_steps, args.timesteps)  # warm-up
    sync(device)
    t0 = time.perf_counter()
    ddim_sample(ema, m, hz, alphas_cumprod, hz, args.ddim_steps, args.timesteps)
    sync(device)
    s_tile = (time.perf_counter() - t0) / nb
    tiles = avg_tiles_per_test_image(args.data_root, tile, overlap)
    n_test = len(list_pairs(args.data_root, "test")[2])

    print(f"\n=== benchmark: {m.label} on {device} (tile/crop {tile}px, batch {args.batch_size}) ===")
    print(f"training : {s_step:.2f} s/step, {steps_per_epoch} steps/epoch -> {s_step * steps_per_epoch / 60:.1f} min/epoch")
    for e in (5, 10, 20, 30):
        print(f"           {e:>2} epochs = {e * s_step * steps_per_epoch / 3600:.1f} h")
    print(f"test set : {s_tile:.2f} s/tile ({args.ddim_steps} DDIM steps), {tiles:.1f} tiles/image on average")
    print(f"           {n_test} images x 1 sample = {n_test * tiles * s_tile / 3600:.1f} h  "
          f"(x{4} samples = {4 * n_test * tiles * s_tile / 3600:.1f} h; metrics add a few minutes)")


def train(m, args):
    device = pick_device()
    torch.manual_seed(args.seed)
    tile = args.crop
    if tile % 8:
        raise SystemExit("--crop must be divisible by 8")
    out = Path(args.out_dir or f"runs/{m.name}")
    ckdir = out / "ckpts"
    ckdir.mkdir(parents=True, exist_ok=True)
    lr = args.lr if args.lr is not None else m.lr
    wd = args.weight_decay if args.weight_decay is not None else m.weight_decay

    alphas_cumprod = make_alphas_cumprod(m, args.timesteps).to(device)
    hazy_dir, gt_dir, names = list_pairs(args.data_root, "train")
    if args.train_limit > 0:
        names = names[:args.train_limit]
    ds = CropDataset(hazy_dir, gt_dir, names, tile, args.crops_per_image)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                        drop_last=True, persistent_workers=args.num_workers > 0)
    val_clear, val_hazy = make_val_crops(args.data_root, tile, args.val_n)

    model = m.build_model(tile).to(device)
    # Adam without weight decay (the original v-pred recipe), AdamW otherwise (Parth's recipe)
    optimizer = Adam(model.parameters(), lr=lr) if wd == 0 else AdamW(model.parameters(), lr=lr, weight_decay=wd)

    if args.benchmark:
        benchmark(m, args, device, model, loader, optimizer, alphas_cumprod, tile)
        return

    ema_model = copy.deepcopy(model).to(device)
    for p in ema_model.parameters():
        p.requires_grad_(False)
    total_steps = args.epochs * len(loader)
    warmup = max(1, min(args.warmup_steps, total_steps // 20))

    def lr_scale(step):  # linear warm-up, then cosine decay to zero
        warm = min(1.0, (step + 1) / warmup)
        if args.lr_schedule == "constant":
            return warm
        return warm * 0.5 * (1 + math.cos(math.pi * min(1.0, step / max(1, total_steps))))

    scheduler = LambdaLR(optimizer, lr_scale)
    print(f"{m.label} | device={device} | params={count_params(model):.2f}M | lr={lr:g} wd={wd:g} | "
          f"{len(ds)} crops of {tile}px per epoch, batch {args.batch_size} = {len(loader)} steps/epoch, "
          f"{args.epochs} epochs = {total_steps} steps")

    start_epoch, global_step = 0, 0
    resume = args.resume
    if resume == "auto":
        resume = str(ckdir / "last.pth") if (ckdir / "last.pth").exists() else None
    if resume:
        ckpt = torch.load(resume, map_location=device)
        if ckpt["method"] != m.name:
            raise SystemExit(f"checkpoint is from method '{ckpt['method']}', this file trains '{m.name}'")
        if ckpt["epochs"] != args.epochs or ckpt["crop"] != tile:
            raise SystemExit(f"checkpoint was trained with --epochs {ckpt['epochs']} --crop {ckpt['crop']}; "
                             f"resume with the same values (the learning-rate schedule depends on them)")
        model.load_state_dict(ckpt["model"])
        ema_model.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch, global_step = ckpt["epoch"] + 1, ckpt["global_step"]
        print(f"Resumed from {resume}: starting epoch {start_epoch + 1}, step {global_step}")
        if start_epoch >= args.epochs:
            print("Training already finished.")
            return

    log_path = out / "train_log.csv"
    if not (resume and log_path.exists()):
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "avg_loss", "val_psnr", "val_ssim", "epoch_seconds"])

    skipped = 0
    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0, epoch_loss, counted = time.time(), 0.0, 0
        for batch_idx, (clear, hazy) in enumerate(loader):
            clear, hazy = clear.to(device), hazy.to(device)
            t = torch.randint(0, args.timesteps, (clear.shape[0],), device=device).long()
            x_start = to_diffused(m, clear, hazy)
            x_t, noise = q_sample(x_start, t, alphas_cumprod)
            ab = alphas_cumprod[t].view(-1, 1, 1, 1)

            optimizer.zero_grad()
            loss = m.loss(args, model(x_t, hazy, t), x_start, x_t, noise, ab)
            if not torch.isfinite(loss):  # a rare bad batch must not kill an overnight run
                skipped += 1
                print(f"[warn] non-finite loss at epoch {epoch + 1} batch {batch_idx}; skipped ({skipped} so far)")
                if skipped > 20:
                    raise SystemExit("too many non-finite losses - training has diverged")
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            update_ema(ema_model, model, min(args.ema_decay, (global_step + 1) / (global_step + 10)))
            global_step += 1
            epoch_loss += loss.item()
            counted += 1
            if batch_idx % 50 == 0:
                done = batch_idx + 1
                eta = (time.time() - t0) / done * (len(loader) - done) / 60
                print(f"Epoch {epoch + 1}/{args.epochs} | batch {batch_idx}/{len(loader)} | loss {loss.item():.4f} "
                      f"| epoch ETA {eta:.1f} min", flush=True)

        avg_loss = epoch_loss / max(1, counted)
        p, s = quick_validate(ema_model, m, val_clear, val_hazy, alphas_cumprod, device, args)
        secs = time.time() - t0
        print(f"--- Epoch {epoch + 1}/{args.epochs}: loss {avg_loss:.4f} | val PSNR {p:.2f} dB SSIM {s:.4f} "
              f"| {secs / 60:.1f} min ---", flush=True)
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch + 1, f"{avg_loss:.6f}", f"{p:.4f}", f"{s:.5f}", f"{secs:.1f}"])

        state = {"method": m.name, "crop": tile, "epochs": args.epochs, "epoch": epoch, "global_step": global_step,
                 "model": model.state_dict(), "ema": ema_model.state_dict(),
                 "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()}
        save_atomic(state, ckdir / "last.pth")  # overwritten every epoch: crash-safe resume point
        if (epoch + 1) % args.save_every == 0 or (epoch + 1) == args.epochs:
            save_atomic(state, ckdir / f"epoch_{epoch + 1}.pth")

    print(f"Done. Final weights: {ckdir / 'last.pth'}")


# ----------------------------------------------------------------------------
# Evaluation on the full-size test images
# ----------------------------------------------------------------------------
def evaluate(m, args):
    device = pick_device()
    out = Path(args.out_dir or f"results_{m.name}")
    (out / "dehazed").mkdir(parents=True, exist_ok=True)
    ckpt_path = args.ckpt or f"runs/{m.name}/ckpts/last.pth"
    ckpt = torch.load(ckpt_path, map_location=device)
    if ckpt["method"] != m.name:
        raise SystemExit(f"checkpoint is from method '{ckpt['method']}', this file evaluates '{m.name}'")
    tile = args.tile or ckpt["crop"]
    overlap = args.overlap if args.overlap is not None else tile // 4
    alphas_cumprod = make_alphas_cumprod(m, args.timesteps).to(device)

    model = m.build_model(tile).to(device)
    model.load_state_dict(ckpt["ema" if args.weights == "ema" else "model"])
    model.eval()

    hazy_dir, gt_dir, names = list_pairs(args.data_root, "test")
    if args.limit > 0:
        n = min(args.limit, len(names))
        idx = np.linspace(0, len(names) - 1, n).round().astype(int).tolist() if args.spread else list(range(n))
        names = [names[i] for i in idx]
    lp = None if args.no_lpips else load_lpips()
    print(f"{m.label} | device={device} | weights={args.weights} (epoch {ckpt['epoch'] + 1}) | {len(names)} test images "
          f"at original size | tile {tile}px overlap {overlap}px | DDIM {args.ddim_steps} steps x {args.n_samples} sample(s)")

    # Resume support: per_image.csv is written row by row, so a crashed / interrupted evaluation continues where it stopped.
    keys = ["name", "psnr", "ssim", "ciede2000"] + ([] if lp is None else ["lpips"]) + ["time_s"]
    csv_path = out / "per_image.csv"
    rows = []
    if csv_path.exists() and not args.restart:
        with open(csv_path) as f:
            reader = csv.DictReader(f)
            if reader.fieldnames == keys:
                rows = [{k: (v if k == "name" else float(v)) for k, v in r.items()} for r in reader
                        if (out / "dehazed" / f"{Path(r['name']).stem}.png").exists()]
        if rows:
            print(f"Resuming evaluation: {len(rows)} of {len(names)} images already done (use --restart to redo them)")
    done = {r["name"] for r in rows}
    f_csv = open(csv_path, "w", newline="")
    writer = csv.DictWriter(f_csv, fieldnames=keys)
    writer.writeheader()
    writer.writerows(rows)
    f_csv.flush()

    for i, name in enumerate(names):
        if name in done:
            continue
        hazy_pil, gt_pil = load_pair(hazy_dir, gt_dir, name)
        hazy = pil_to_tensor(hazy_pil)[None].to(device)
        sync(device)
        t0 = time.perf_counter()
        preds = [dehaze_tiled(model, m, hazy, alphas_cumprod, args, tile, overlap,
                              seed=args.seed + 1_000_003 * i + 100_003 * k) for k in range(args.n_samples)]
        pred = torch.stack(preds).mean(0)[0] if len(preds) > 1 else preds[0][0]
        sync(device)
        elapsed = time.perf_counter() - t0

        pred_u8, gt_u8 = to_uint8(pred), np.asarray(gt_pil)
        r = compute_metrics(pred_u8, gt_u8, lp)
        r["time_s"], r["name"] = elapsed, name
        rows.append(r)
        Image.fromarray(pred_u8).save(out / "dehazed" / f"{Path(name).stem}.png")
        writer.writerow(r)
        f_csv.flush()
        if len(rows) % 10 == 0 or len(rows) == 1 or i + 1 == len(names):
            recent = np.mean([x["time_s"] for x in rows[-20:]])
            left = recent * (len(names) - len(rows)) / 60
            print(f"  {len(rows)}/{len(names)} | running PSNR {np.mean([x['psnr'] for x in rows]):.2f} "
                  f"SSIM {np.mean([x['ssim'] for x in rows]):.4f} | ~{left:.0f} min left", flush=True)
    f_csv.close()

    keys = [k for k in keys if k != "name"]
    print(f"\n{m.label}: results on {len(rows)} full-size images")
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "mean", "std"])
        for k in keys:
            vals = np.array([r[k] for r in rows])
            arrow = "higher=better" if k in ("psnr", "ssim") else "lower=better"
            print(f"  {k:10s} {vals.mean():9.4f}  (std {vals.std():.4f})  [{arrow}]")
            w.writerow([k, f"{vals.mean():.6f}", f"{vals.std():.6f}"])
    print(f"\nSaved to {out.resolve()}")


# ----------------------------------------------------------------------------
# Command line (shared by every method file)
# ----------------------------------------------------------------------------
def build_parser(m):
    ap = argparse.ArgumentParser(description=f"{m.label}: train / eval on RESIDE-6K at original resolution")
    sub = ap.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data_root", default="RESIDE-6K")
    common.add_argument("--out_dir", default=None, help=f"default: runs/{m.name} (train), results_{m.name} (eval)")
    common.add_argument("--timesteps", type=int, default=1000)
    common.add_argument("--ddim_steps", type=int, default=20)
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--tile_batch", type=int, default=6, help="tiles denoised together (lower it if memory runs out)")
    common.add_argument("--overlap", type=int, default=None, help="tile overlap in pixels (default: tile/4)")

    tr = sub.add_parser("train", parents=[common], help="train the model")
    tr.add_argument("--epochs", type=int, default=12)
    tr.add_argument("--crop", type=int, default=192, help="training crop = test tile size, in original pixels")
    tr.add_argument("--batch_size", type=int, default=8)
    tr.add_argument("--crops_per_image", type=int, default=1, help="random crops drawn per training image per epoch")
    tr.add_argument("--lr", type=float, default=None, help=f"default {m.lr:g}")
    tr.add_argument("--weight_decay", type=float, default=None, help=f"default {m.weight_decay:g}")
    tr.add_argument("--lr_schedule", choices=["cosine", "constant"], default="cosine")
    tr.add_argument("--warmup_steps", type=int, default=500)
    tr.add_argument("--ema_decay", type=float, default=0.999)
    tr.add_argument("--save_every", type=int, default=2, help="also keep a numbered checkpoint every N epochs")
    tr.add_argument("--val_n", type=int, default=8, help="test crops used for the per-epoch check")
    tr.add_argument("--num_workers", type=int, default=0)
    tr.add_argument("--resume", default="auto", help="'auto' (default: continue from runs/<name>/ckpts/last.pth if it "
                                                     "exists), a checkpoint path, or '' to start fresh")
    tr.add_argument("--train_limit", type=int, default=0, help="only the first N training images (quick checks)")
    tr.add_argument("--benchmark", action="store_true", help="measure speed, print time estimates, exit")
    if m.add_args:
        m.add_args(tr)

    ev = sub.add_parser("eval", parents=[common], help="evaluate on the full-size test images")
    ev.add_argument("--ckpt", default=None, help="default: runs/<name>/ckpts/last.pth")
    ev.add_argument("--weights", choices=["ema", "model"], default="ema")
    ev.add_argument("--tile", type=int, default=None, help="default: the crop size the model was trained with")
    ev.add_argument("--n_samples", type=int, default=1, help="average K samples per image (K times slower)")
    ev.add_argument("--limit", type=int, default=0, help="only N test images (0 = all 1000)")
    ev.add_argument("--spread", action="store_true", help="with --limit: evenly spaced images instead of the first N")
    ev.add_argument("--no_lpips", action="store_true", help="skip LPIPS")
    ev.add_argument("--restart", action="store_true", help="ignore an existing per_image.csv and evaluate everything again")
    return ap


def run(m):
    args = build_parser(m).parse_args()
    if args.cmd == "train":
        train(m, args)
    else:
        evaluate(m, args)
