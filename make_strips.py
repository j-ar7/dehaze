#!/usr/bin/env python3
"""
Build comparison pictures for the blog:  hazy | method A | method B | ... | ground truth (original aspect ratio).

It reads per_image.csv from two results folders, then picks the images worth showing:
  b_wins        - where method B beats method A the most
  a_wins        - where method A beats method B the most
  both_struggle - where both methods score worst
and saves one labelled strip per image plus one tall overview.png you can drop into the post.

Needs only numpy + pillow.

Example:
    python make_strips.py --hazy_dir RESIDE-6K/test/hazy --gt_dir RESIDE-6K/test/GT \
        --a results_dcp --b results_vpred --label_a DCP --label_b "DDPM v-pred" --out showcase

More methods: images are still chosen by comparing A and B, but any number of other methods can be shown in
the same strip with --extra (repeatable), e.g.
        --extra "x0=results_x0" --extra "Residual=results_residual"
Extra methods need only a dehazed/ folder; their score is printed in the label if they also have a per_image.csv.
"""
import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw

HIGHER_BETTER = {"psnr", "ssim"}


def load_scores(folder, metric):
    with open(Path(folder) / "per_image.csv") as f:
        return {r["name"]: float(r[metric]) for r in csv.DictReader(f)}


def open_rgb(path, max_side, base_size=None):
    """Open an image at its original aspect ratio, downscaled so its longer side is max_side (0 = keep original).
    base_size forces the same (w, h) for every panel of a strip."""
    img = Image.open(path).convert("RGB")
    if base_size is None:
        w, h = img.size
        if max_side > 0 and max(w, h) > max_side:
            k = max_side / max(w, h)
            base_size = (round(w * k), round(h * k))
        else:
            base_size = (w, h)
    return img.resize(base_size, Image.LANCZOS) if img.size != base_size else img


def strip(panels, labels):
    w, h = panels[0].size
    banner = 22
    canvas = Image.new("RGB", (w * len(panels), h + banner), "white")
    draw = ImageDraw.Draw(canvas)
    for k, (im, lab) in enumerate(zip(panels, labels)):
        canvas.paste(im, (k * w, banner))
        draw.text((k * w + 4, 5), lab, fill=(0, 0, 0))
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hazy_dir", required=True)
    ap.add_argument("--gt_dir", required=True)
    ap.add_argument("--a", required=True, help="results folder of method A (has per_image.csv and dehazed/)")
    ap.add_argument("--b", required=True, help="results folder of method B")
    ap.add_argument("--label_a", default="DCP")
    ap.add_argument("--label_b", default="DDPM")
    ap.add_argument("--extra", action="append", metavar="LABEL=FOLDER", default=[],
                    help="additional method shown in every strip (results folder with dehazed/); repeatable")
    ap.add_argument("--metric", default="psnr", choices=["psnr", "ssim", "ciede2000", "lpips"])
    ap.add_argument("--n", type=int, default=3, help="images per group")
    ap.add_argument("--max_side", type=int, default=320, help="panel size: longer image side in pixels (0 = original size)")
    ap.add_argument("--out", default="showcase")
    args = ap.parse_args()

    sa, sb = load_scores(args.a, args.metric), load_scores(args.b, args.metric)
    names = sorted(set(sa) & set(sb))
    if not names:
        raise SystemExit("No images in common between the two results folders.")
    sign = 1.0 if args.metric in HIGHER_BETTER else -1.0  # +ve = better quality
    b_minus_a = {n: sign * (sb[n] - sa[n]) for n in names}
    quality = {n: sign * (sa[n] + sb[n]) / 2 for n in names}

    ranked = {
        "b_wins": sorted(names, key=lambda n: -b_minus_a[n]),
        "a_wins": sorted(names, key=lambda n: b_minus_a[n]),
        "both_struggle": sorted(names, key=lambda n: quality[n]),
    }
    groups, taken = {}, set()
    for group, order in ranked.items():  # each image is used at most once, so groups never repeat a picture
        groups[group] = [n for n in order if n not in taken][: args.n]
        taken.update(groups[group])

    extras = []
    for item in args.extra:
        lab, _, folder = item.partition("=")
        try:
            scores = load_scores(folder, args.metric)
        except FileNotFoundError:
            scores = {}
        extras.append((lab, folder, scores))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    strips = []
    for group, items in groups.items():
        for k, name in enumerate(items, 1):
            stem = Path(name).stem
            hazy_panel = open_rgb(Path(args.hazy_dir) / name, args.max_side)
            size = hazy_panel.size  # every panel of this strip gets exactly this size
            panels = [
                hazy_panel,
                open_rgb(Path(args.a) / "dehazed" / f"{stem}.png", args.max_side, size),
                open_rgb(Path(args.b) / "dehazed" / f"{stem}.png", args.max_side, size),
            ]
            labels = ["hazy", f"{args.label_a} {args.metric} {sa[name]:.2f}",
                      f"{args.label_b} {args.metric} {sb[name]:.2f}"]
            for lab, folder, scores in extras:
                panels.append(open_rgb(Path(folder) / "dehazed" / f"{stem}.png", args.max_side, size))
                labels.append(f"{lab} {scores[name]:.2f}" if name in scores else lab)
            panels.append(open_rgb(Path(args.gt_dir) / name, args.max_side, size))
            labels.append("ground truth")
            s = strip(panels, labels)
            s.save(out / f"{group}_{k}_{stem}.png")
            strips.append((group, s))
            print(f"{group:14s} {name:30s} {args.label_a}={sa[name]:.3f}  {args.label_b}={sb[name]:.3f}")

    # one tall overview image
    w = max(s.size[0] for _, s in strips)
    gap = 6
    overview = Image.new("RGB", (w, sum(s.size[1] + gap for _, s in strips)), "white")
    y = 0
    for _, s in strips:
        overview.paste(s, (0, y))
        y += s.size[1] + gap
    overview.save(out / "overview.png")
    print(f"\nSaved {len(strips)} strips and overview.png to {out.resolve()}")


if __name__ == "__main__":
    main()