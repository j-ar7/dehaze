#!/usr/bin/env python3
"""
Dark Channel Prior (DCP) dehazing baseline  (He, Sun, Tang - CVPR 2009 / TPAMI 2011)

No training. Runs on a folder of hazy images, compares with ground truth, and
saves: dehazed images, side-by-side comparisons, per-image CSV, and a summary.

Example (full-size images, window size chosen on training pairs; this is what the diffusion methods are compared to):
    python dcp.py --hazy_dir RESIDE-6K/test/hazy --gt_dir RESIDE-6K/test/GT --out_dir results_dcp \
        --tune_patches 7 15 25 35 --lpips

Fairness tips:
  * Every method is scored on the same full-size test images (--size 0, the default).
  * --tune_patches picks the window on TRAIN images, never on the test set.
  * Writes summary_input.csv too: the score of the raw hazy image vs ground truth (the "do nothing" row of the table).
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import peak_signal_noise_ratio as psnr_fn
from skimage.metrics import structural_similarity as ssim_fn

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}


# ----------------------------------------------------------------------------
# DCP core
# ----------------------------------------------------------------------------
def dark_channel(img, patch):
    """Per-pixel min over RGB, then min over a patch x patch window."""
    min_rgb = img.min(axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch))
    return cv2.erode(min_rgb, kernel)


def estimate_atmosphere(img, dark, top=0.001):
    """Haze colour A: among the haziest 0.1% pixels (brightest dark channel),
    take the one that is brightest in the input image."""
    h, w = dark.shape
    n = max(int(h * w * top), 1)
    idx = np.argpartition(dark.ravel(), -n)[-n:]
    cand = img.reshape(-1, 3)[idx]
    A = cand[cand.sum(axis=1).argmax()]
    return np.maximum(A, 1e-3)


def estimate_transmission(img, A, patch, omega=0.95):
    """t = 1 - omega * dark_channel(I / A). omega<1 keeps a trace of haze (looks natural)."""
    return 1.0 - omega * dark_channel(img / A.reshape(1, 1, 3), patch)


def guided_filter(guide, src, r, eps):
    """Edge-preserving smoothing of the transmission map (He et al., guided filter)."""
    k = (2 * r + 1, 2 * r + 1)
    mean = lambda x: cv2.boxFilter(x, -1, k)
    mean_i, mean_p = mean(guide), mean(src)
    cov_ip = mean(guide * src) - mean_i * mean_p
    var_i = mean(guide * guide) - mean_i * mean_i
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    return mean(a) * guide + mean(b)


def dcp_dehaze(img_rgb_u8, patch=7, omega=0.95, t0=0.1, top=0.001, gf_eps=1e-3):
    img = img_rgb_u8.astype(np.float32) / 255.0
    dark = dark_channel(img, patch)
    A = estimate_atmosphere(img, dark, top)
    t = estimate_transmission(img, A, patch, omega)

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    r = max(1, min(4 * patch, (min(img.shape[:2]) - 1) // 2))
    t = guided_filter(gray, t.astype(np.float32), r, gf_eps)
    t = np.clip(t, t0, 1.0)  # t0 stops division blow-up in very hazy regions

    J = (img - A) / t[..., None] + A  # invert  I = J*t + A*(1-t)
    return (np.clip(J, 0, 1) * 255 + 0.5).astype(np.uint8)


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def load_lpips():
    try:
        import lpips
        import torch
    except ImportError:
        print("[warn] torch/lpips not installed -> skipping LPIPS")
        return None
    net = lpips.LPIPS(net="alex", verbose=False).eval()
    return net, torch


def lpips_dist(handle, pred, gt):
    net, torch = handle
    to_t = lambda x: torch.from_numpy(x).permute(2, 0, 1)[None].float() / 127.5 - 1.0
    with torch.no_grad():
        return float(net(to_t(pred), to_t(gt)).item())


def compute_metrics(pred, gt, lpips_handle=None):
    out = {
        "psnr": psnr_fn(gt, pred, data_range=255),
        "ssim": ssim_fn(gt, pred, channel_axis=2, data_range=255),
        "ciede2000": float(deltaE_ciede2000(rgb2lab(gt), rgb2lab(pred)).mean()),
    }
    if lpips_handle is not None:
        out["lpips"] = lpips_dist(lpips_handle, pred, gt)
    return out


# ----------------------------------------------------------------------------
# I/O helpers
# ----------------------------------------------------------------------------
def read_rgb(path, size):
    """Loads + resizes exactly like the DDPM script (PIL bilinear, same as
    torchvision Resize), so every method is scored on identical pixels."""
    img = Image.open(path).convert("RGB")
    if size > 0:
        img = img.resize((size, size), Image.BILINEAR)
    return np.array(img)


def list_images(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXT)


def match_gt(hazy_path, gt_index):
    """Match by identical filename stem; fall back to text before first '_'
    (RESIDE hazy names look like 1400_3.png / 0001_0.8_0.2.jpg, GT like 1400.png)."""
    stem = hazy_path.stem
    return gt_index.get(stem) or gt_index.get(stem.split("_")[0])


def labelled_strip(images, labels):
    h, w = images[0].shape[:2]
    banner_h = 18
    cols = []
    for im, lab in zip(images, labels):
        banner = np.full((banner_h, w, 3), 255, np.uint8)
        cv2.putText(banner, lab, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
        cols.append(np.vstack([banner, im]))
    return np.hstack(cols)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Dark Channel Prior dehazing baseline + evaluation")
    ap.add_argument("--hazy_dir", required=True)
    ap.add_argument("--gt_dir", required=True)
    ap.add_argument("--out_dir", default="results_dcp")
    ap.add_argument("--size", type=int, default=0, help="resize to SxS (0 = keep original size, the default)")
    ap.add_argument("--patch", type=int, default=15, help="dark-channel window (15 is the paper default for ~600x400 images)")
    ap.add_argument("--tune_patches", type=int, nargs="+", default=None, metavar="P",
                    help="pick --patch automatically: try these window sizes on random TRAIN pairs (never the test set) "
                         "and keep the one with the best mean PSNR, e.g. --tune_patches 7 15 25 35")
    ap.add_argument("--tune_hazy_dir", default="RESIDE-6K/train/hazy")
    ap.add_argument("--tune_gt_dir", default="RESIDE-6K/train/GT")
    ap.add_argument("--tune_n", type=int, default=300, help="number of train pairs used for tuning")
    ap.add_argument("--omega", type=float, default=0.95)
    ap.add_argument("--t0", type=float, default=0.1)
    ap.add_argument("--limit", type=int, default=0, help="only process N images (0 = all)")
    ap.add_argument("--random_subset", action="store_true",
                    help="with --limit, pick N images at random (fixed seed) instead of the first N by filename")
    ap.add_argument("--n_vis", type=int, default=0, help="how many side-by-side comparisons to save (make_strips.py builds the nicer ones)")
    ap.add_argument("--lpips", action="store_true", help="also compute LPIPS (needs torch + lpips)")
    args = ap.parse_args()

    out = Path(args.out_dir)
    (out / "dehazed").mkdir(parents=True, exist_ok=True)
    (out / "comparisons").mkdir(parents=True, exist_ok=True)

    if args.tune_patches:  # choose the window size on training images only, so the test set stays untouched
        tune_gt = {p.stem: p for p in list_images(args.tune_gt_dir)}
        tune_hazy = list_images(args.tune_hazy_dir)
        pick = np.sort(np.random.default_rng(0).choice(len(tune_hazy), size=min(args.tune_n, len(tune_hazy)), replace=False))
        pairs = [(tune_hazy[i], match_gt(tune_hazy[i], tune_gt)) for i in pick]
        pairs = [(h, g) for h, g in pairs if g is not None]
        best_patch, best_psnr = None, -1.0
        print(f"Tuning the dark-channel window on {len(pairs)} random training pairs (size={args.size or 'original'}):")
        for patch in args.tune_patches:
            scores = []
            for hp, gp in pairs:
                hazy, gt = read_rgb(hp, args.size), read_rgb(gp, args.size)
                scores.append(psnr_fn(gt, dcp_dehaze(hazy, patch=patch, omega=args.omega, t0=args.t0), data_range=255))
            print(f"  patch {patch:>3}: mean PSNR {np.mean(scores):.3f} dB")
            if np.mean(scores) > best_psnr:
                best_patch, best_psnr = patch, float(np.mean(scores))
        args.patch = best_patch
        print(f"-> using patch {args.patch}\n")

    gt_index = {p.stem: p for p in list_images(args.gt_dir)}
    hazy_list = list_images(args.hazy_dir)
    if args.limit > 0:
        if args.random_subset:
            rng = np.random.default_rng(0)
            pick = np.sort(rng.choice(len(hazy_list), size=min(args.limit, len(hazy_list)), replace=False))
            hazy_list = [hazy_list[i] for i in pick]
        else:
            hazy_list = hazy_list[: args.limit]
    lp = load_lpips() if args.lpips else None

    rows, ref_rows, skipped = [], [], 0
    for i, hp in enumerate(hazy_list):
        gp = match_gt(hp, gt_index)
        if gp is None:
            skipped += 1
            continue
        hazy = read_rgb(hp, args.size)
        gt = read_rgb(gp, args.size)
        if gt.shape != hazy.shape:
            gt = cv2.resize(gt, (hazy.shape[1], hazy.shape[0]), interpolation=cv2.INTER_AREA)

        t_start = time.perf_counter()
        pred = dcp_dehaze(hazy, patch=args.patch, omega=args.omega, t0=args.t0)
        elapsed = time.perf_counter() - t_start

        m = compute_metrics(pred, gt, lp)
        ref_rows.append(compute_metrics(hazy, gt, lp))  # "do nothing" reference: raw hazy input vs GT
        m["time_s"] = elapsed
        m["name"] = hp.name
        rows.append(m)

        cv2.imwrite(str(out / "dehazed" / f"{hp.stem}.png"), cv2.cvtColor(pred, cv2.COLOR_RGB2BGR))
        if i < args.n_vis:
            strip = labelled_strip([hazy, pred, gt], ["hazy", f"DCP {m['psnr']:.1f}dB", "ground truth"])
            cv2.imwrite(str(out / "comparisons" / f"{hp.stem}.png"), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))

        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(hazy_list)} done")

    if not rows:
        raise SystemExit("No hazy/GT pairs matched. Check --hazy_dir / --gt_dir and filenames.")

    keys = [k for k in ("psnr", "ssim", "ciede2000", "lpips", "time_s") if k in rows[0]]
    with open(out / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["name"] + keys)
        w.writeheader()
        w.writerows(rows)

    print(f"\nDCP results on {len(rows)} images (skipped {skipped} with no GT match)")
    print(f"settings: size={args.size} patch={args.patch} omega={args.omega} t0={args.t0}")
    summary = {}
    for k in keys:
        vals = np.array([r[k] for r in rows])
        summary[k] = (vals.mean(), vals.std())
        arrow = "higher=better" if k in ("psnr", "ssim") else "lower=better"
        print(f"  {k:10s} {vals.mean():9.4f}  (std {vals.std():.4f})  [{arrow}]")

    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "mean", "std"])
        for k, (m, s) in summary.items():
            w.writerow([k, f"{m:.6f}", f"{s:.6f}"])

    # Reference: what the raw hazy image scores with no dehazing at all.
    # If a method barely beats this, it is not really removing haze.
    print("\nReference - raw hazy input vs ground truth (no dehazing):")
    with open(out / "summary_input.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "mean", "std"])
        for k in keys:
            if k == "time_s":
                continue
            vals = np.array([r[k] for r in ref_rows])
            print(f"  {k:10s} {vals.mean():9.4f}  (std {vals.std():.4f})")
            w.writerow([k, f"{vals.mean():.6f}", f"{vals.std():.6f}"])
    print(f"\nSaved to {out.resolve()}")


if __name__ == "__main__":
    main()