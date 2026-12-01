# Clearing the Fog: Image Dehazing with Diffusion Models

Fog, smoke and smog make photos washed out, and they quietly break anything that depends on seeing clearly, such as cameras on cars and drones. We tested whether **diffusion models**, the idea behind modern AI image generators, can remove haze from a single photo better than a classic hand-made rule from 2009 (the Dark Channel Prior).

Everything here runs at **full original image size** on the [RESIDE-6K](https://sites.google.com/view/reside-dehaze-datasets) dataset (6,000 training pairs, 1,000 test pairs), using a single Apple-silicon Mac.

<!-- TODO: add assets/overview.png (the overview.png that make_strips.py writes into showcase_full/) -->
![Hazy input, dehazed results and ground truth](assets/overview.png)

## Results

Scores on all 1,000 test images, each dehazed at its own original size (about 550×410 up to about 970 px on the long side):

| Method | PSNR ↑ | SSIM ↑ | CIEDE2000 ↓ | LPIPS ↓ | Time per image |
|---|---|---|---|---|---|
| Hazy input (do nothing) | 13.96 | 0.749 | 16.66 | 0.156 | – |
| Dark Channel Prior (classic, no learning) | 20.55 | 0.870 | 7.38 | 0.102 | 13 ms |
| Diffusion, **residual** target | 20.72 | 0.876 | 6.81 | 0.076 | 16 s |
| Diffusion, **x0** target | **21.75** | **0.889** | **6.04** | **0.068** | 16 s |

PSNR and SSIM: higher is better. CIEDE2000 (colour error) and LPIPS (how different two images look to a network trained on human judgements): lower is better. Times are on an Apple-silicon Mac, with 20 sampling steps.

**What we take from this**

- Predicting the **clean image directly (x0)** was the best method on every metric. It beats the classic method by about 1.2 dB PSNR and cuts the colour error from 7.4 to 6.0.
- The **residual** method (predict only what the haze added) was only slightly ahead of the classic method on average: about +0.2 dB PSNR, and it does better on colour error and LPIPS. We have not tested why it trails x0 here.
- The gaps are modest. Per image, the classic method still beats x0 on PSNR for 45% of images, and it beats residual for 53%.
- The overall average hides a split between scene types (table below). On the 500 **outdoor** test images both diffusion models are far ahead of the classic method (x0 gains 3.7 dB PSNR and wins on 82% of images). On the 500 **indoor** images the classic method is ahead of both. We have not tested why.
- The classic method is more than **1,000 times faster**. Quality costs time.

| Subset | Method | PSNR ↑ | SSIM ↑ | CIEDE2000 ↓ | LPIPS ↓ |
|---|---|---|---|---|---|
| Outdoor (500) | Dark Channel Prior | 19.64 | 0.873 | 8.55 | 0.121 |
| Outdoor (500) | Diffusion, residual | 22.86 | 0.912 | 5.29 | 0.059 |
| Outdoor (500) | Diffusion, x0 | **23.34** | **0.919** | **5.10** | **0.050** |
| Indoor (500) | Dark Channel Prior | **21.46** | **0.867** | **6.21** | **0.082** |
| Indoor (500) | Diffusion, residual | 18.57 | 0.841 | 8.32 | 0.093 |
| Indoor (500) | Diffusion, x0 | 20.16 | 0.860 | 6.98 | 0.087 |

## The three methods used

**Dark Channel Prior (DCP)**, `dcp.py`. In clear outdoor photos almost every small patch has at least one very dark pixel. Haze lifts those pixels, so the brightness of the darkest pixel in a patch estimates how much haze is there. No training is needed. It struggles with large bright areas such as sky or white walls. We choose its patch size (35) by trying 7, 15, 25 and 35 on 300 random *training* pairs, so the test set never influences it. The best value was the largest we tried, so a larger window might do slightly better still.

**Conditional diffusion.** We bury clean images in noise by varying amounts and train a network to undo the damage. To dehaze, we start from random noise and let the network clean it up in 20 steps, showing it the hazy photo as a guide every time. The two diffusion methods below differ **only** in what the network is asked to produce; everything else (network, noise schedule, optimiser, training length, data) is identical, so the comparison isolates that one choice.

| Method | File | What the network predicts |
|---|---|---|
| x0 | `ddpm_x0.py` | The clean image directly |
| Residual | `ddpm_residual.py` | Only the correction that turns the hazy image into the clean one, `(clear − hazy) / 2`. The result is `hazy + 2 × residual` |

The idea of the x0 and residual variants comes from Parth Chaturvedi's implementation (see Credits). Here they are retrained on the same network as the rest so that they can be compared fairly.

**Shared network and recipe** (training code in `common.py`, network in `ddpm_vpred.py`): a 15.6M-parameter U-Net with self-attention. The hazy photo is stacked onto the noisy image as input, and the noise level is fed in through FiLM layers. Cosine noise schedule, Adam at learning rate 1e-4 with warm-up and cosine decay, EMA weights, L1 loss, batch size 8, 15 epochs (11,250 steps), 20-step DDIM sampling.

**Training and testing at original size.** The 6,000 training pairs are 400×400. We train on random 192×192 crops (with flips) and then dehaze each test image at its own size by cutting it into overlapping 192×192 tiles and blending them back together with smooth weights. Nothing is resized. We checked that the tiling itself changes the image by less than 3e-7.

## How to run this

```bash
pip install torch torchvision scikit-image opencv-python lpips pillow numpy
```

Put RESIDE-6K at `RESIDE-6K/{train,test}/{hazy,GT}/` (same file names in `hazy` and `GT`). Then, to run everything in order:

```bash
caffeinate -i ./overnight.sh 2>&1 | tee overnight.log    # drop 'caffeinate -i' if you're not on a Mac
```

Or one method at a time:

```bash
python dcp.py --hazy_dir RESIDE-6K/test/hazy --gt_dir RESIDE-6K/test/GT --out_dir results_dcp_full \
              --tune_patches 7 15 25 35 --lpips
python ddpm_x0.py train --epochs 15       # stop and run the same command again to resume
python ddpm_x0.py eval                    # -> results_x0/
python ddpm_residual.py train --epochs 15
python ddpm_residual.py eval              # -> results_residual/
python compare_results.py --runs DCP=results_dcp_full DDPM-residual=results_residual DDPM-x0=results_x0
python ddpm_x0.py train --benchmark       # time estimate for your machine
```

Training takes about 18 minutes per epoch and the full 1,000-image test takes about 4.5 hours per method on our Mac. Training and testing both continue where they left off if interrupted.

## Contents

| File | What it does |
|---|---|
| `common.py` | Everything shared: data loading, crops, noise schedules, training loop, checkpoints and resuming, tiled full-size testing, metrics |
| `ddpm_x0.py`, `ddpm_residual.py` | One file per diffusion method |
| `ddpm_vpred.py` | The shared network that both diffusion methods use |
| `dcp.py` | Dark Channel Prior baseline, with window-size tuning on training images |
| `compare_results.py` | Combines results folders into one table and counts per-image wins |
| `make_strips.py` | Builds hazy / method / ground-truth image rows for side-by-side comparison |
| `overnight.sh` | Runs the whole experiment |
| `results_*/` | Per-image scores (`per_image.csv`) and averages (`summary.csv`) for each method. The dehazed images themselves (about 350 MB per method) are not stored in the repo |
| `showcase_full/`, `assets/` | Example comparison images |

Trained checkpoints are about 2 GB each (they include optimiser state), so they are not stored in the repo.

## Limitations

- **Short training.** Each model saw about 11,000 steps, and a single run per method, so we have no estimate of run-to-run variation. The check scores rose until about epoch 11 and then levelled off as the learning rate decayed, with noise between epochs (for example the residual model's check score went 21.0 → 20.6 → 20.8 over its last epochs), so small differences should not be over-read. We do not know how much a longer schedule would add. The x0 vs. DCP gap is clearer than the residual vs. DCP gap.
- **Test set is not very varied.** RESIDE test scenes are repeated at several haze levels, so 1,000 images cover far fewer distinct scenes.
- **One classical baseline and no other trained dehazing networks.** We did not compare against published learned dehazers, and our numbers are for our own setup, so they are not directly comparable to published results.
- **Sampling is slow** (16 s per image vs. 13 ms).

## Credits

- Project by **Armaan Jain** and **Parth Chaturvedi**.
- The x0 and residual diffusion ideas and the original small-network implementations are by **Parth Chaturvedi**. The Dark Channel Prior baseline and the shared network are by **Armaan Jain**. The unified version here retrains everything on one shared network.
- Dataset: RESIDE (Li et al., 2019).

## References

- He, Sun, Tang. *Single Image Haze Removal Using Dark Channel Prior.* CVPR 2009.
- Ho, Jain, Abbeel. *Denoising Diffusion Probabilistic Models.* NeurIPS 2020.
- Song, Meng, Ermon. *Denoising Diffusion Implicit Models.* ICLR 2021.
- Nichol, Dhariwal. *Improved Denoising Diffusion Probabilistic Models.* ICML 2021.
- Perez et al. *FiLM: Visual Reasoning with a General Conditioning Layer.* AAAI 2018.
- Li et al. *Benchmarking Single-Image Dehazing and Beyond (RESIDE).* IEEE TIP 2019.
- Zhang et al. *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric (LPIPS).* CVPR 2018.
- Sharma, Wu, Dalal. *The CIEDE2000 Color-Difference Formula.* Color Research & Application, 2005.
