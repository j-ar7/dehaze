#!/usr/bin/env python3
"""
Compare dehazing methods on the images they ALL have results for.

Reads the per_image.csv written by dcp_baseline.py and ddpm_dehaze.py eval, keeps only the
images present in every run (so a 200-image DDPM run is compared against the same 200 DCP
images), and prints + saves a table. Also shows how often each method wins per image.

Usage:
    python compare_results.py --runs DCP=results_dcp DDPM=results_ddpm
    python compare_results.py --runs DCP=results_dcp DDPM-1ep=results_smoke DDPM-8ep=results_ddpm8 --out comparison.csv
"""
import argparse
import csv
import itertools

import numpy as np

HIGHER_BETTER = {"psnr", "ssim"}
ORDER = ["psnr", "ssim", "ciede2000", "lpips", "time_s"]


def load(folder):
    with open(f"{folder.rstrip('/')}/per_image.csv") as f:
        return {r["name"]: {k: float(v) for k, v in r.items() if k != "name"} for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="LABEL=folder pairs, e.g. DCP=results_dcp")
    ap.add_argument("--out", default="comparison.csv")
    args = ap.parse_args()

    runs = {}
    for item in args.runs:
        label, folder = item.split("=", 1)
        runs[label] = load(folder)

    common = sorted(set.intersection(*(set(r) for r in runs.values())))
    if not common:
        raise SystemExit("No images in common between the runs (filenames must match).")
    metrics = [m for m in ORDER if all(m in next(iter(r.values())) for r in runs.values())]
    print(f"Comparing on {len(common)} images present in every run\n")

    header = ["method"] + metrics
    rows = []
    for label, r in runs.items():
        row = [label]
        for m in metrics:
            v = np.array([r[n][m] for n in common])
            row.append(f"{v.mean():.4f} +/- {v.std():.4f}" if m != "time_s" else f"{v.mean() * 1000:.1f} ms")
        rows.append(row)
    widths = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    fmt = lambda row: "  ".join(str(x).ljust(w) for x, w in zip(row, widths))
    print(fmt(header)); print(fmt(["-" * w for w in widths]))
    for row in rows:
        print(fmt(row))
    print("\n(psnr, ssim: higher is better.  ciede2000, lpips: lower is better.)")

    if len(runs) >= 2:
        print("\nPer-image wins (how often the first method beats the second):")
        for (la, ra), (lb, rb) in itertools.combinations(runs.items(), 2):
            for m in [m for m in metrics if m != "time_s"]:
                a = np.array([ra[n][m] for n in common]); b = np.array([rb[n][m] for n in common])
                wins = (a > b).mean() if m in HIGHER_BETTER else (a < b).mean()
                print(f"  {m:10s} {la} beats {lb} on {wins * 100:5.1f}% of images")

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()