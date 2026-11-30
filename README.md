# Image Dehazing with a Diffusion Model

*Armaan & Parth*

<!-- TODO: add assets/before_after.png (one striking hazy -> dehazed example) -->
![A hazy photo and our dehazed result](assets/before_after.png)

## Why dehazing?

Fog, smoke and smog quietly break a lot of things. A self-driving car or a drone sees less, a security camera loses detail, and a holiday photo ends up looking washed out. Most vision systems are trained on clear images, so they get worse exactly when conditions get hard.

We wanted to find out how a modern generative model, the same family of ideas behind AI image generators, compares with a clever hand-made rule from 2009. Does the fancy new approach actually win?

## Problem

A hazy photo is a mix of two things: light from the real scene that survived the trip through the haze, plus a wash of grey-white light that the haze itself added. In a formula:

$I = J \cdot t + A \cdot (1 - t)$

Here $I$ is the hazy photo we have, $J$ is the clear scene we want, $t$ says how much scene light got through at each pixel (distant things get less), and $A$ is the colour of the haze.

The catch: we only know $I$. Many different clear scenes could produce the same hazy photo, so every method has to make an educated guess about what a clean image should look like.

## Two ways to make that guess

**Dark channel prior (the classic).** In clear outdoor photos, almost every small patch contains at least one very dark pixel, from shadows, dark objects or saturated colours. Haze lifts those dark pixels, so how bright the darkest pixel in a patch is tells you how much haze is there. It needs no training and takes about a millisecond per image. It struggles with large bright areas such as sky or white walls, which look like haze to it.

**Diffusion (the learned approach).** We take clean images, bury them in random noise by varying amounts, and train a neural network to undo the damage. To dehaze, we start from pure random noise and let the network clean it up step by step, showing it the hazy photo as a guide every time. The network has seen many clean images, so it knows what a plausible clear scene looks like.

```mermaid
flowchart LR
    A[Pure noise] --> B[U-Net looks at the noisy image and the hazy photo]
    B --> C[Predict a slightly cleaner image]
    C -->|repeat 20 times| B
    C --> D[Dehazed result]
```

## What we built

Our model is a conditional diffusion model written in PyTorch with about 15.6 million parameters. Each design choice has a reason:

| Choice | Why |
|---|---|
| Hazy photo stacked onto the noisy image as network input | The hazy and clear photos line up pixel for pixel, so the network can compare them directly |
| U-Net with attention layers | The U-Net handles local detail, and attention lets every part of the image look at the rest. That helps because how hazy a region is depends on the whole scene |
| Noise level fed in through FiLM layers | The network behaves differently when the image is mostly noise than when it is nearly clean, and this tells it which case it is in |
| Cosine noise schedule | Adds noise more gently at the start and end, which works better when we later skip steps |
| v-prediction | Instead of predicting only the noise, the network predicts a mix of noise and clean image. This keeps the learning target meaningful even when the image is almost buried in noise |
| Extra L1 loss on the predicted clean image | A direct penalty on the difference from the real clear image, which pushes towards accurate colours and structure |
| EMA weights | We keep a slowly moving average of the network's weights. The average gives steadier results than the weights at any single moment |
| DDIM sampling with 20 steps | 50 times fewer network passes than the 1,000 steps used in training |

## Setup

- **Data:** RESIDE-6K, with 6,000 training pairs of hazy and clear photos, all resized to 128×128.
- **Hardware:** an Apple-silicon Mac (MPS). Training took roughly 7–8 minutes per epoch, and we trained for 8 epochs.
- **Baseline:** dark channel prior with a patch size of 25. We chose the patch size by tuning on 400 random *training* images, so the test images never influenced it.
- **Evaluation:** 200 evenly spread test images, with 20 sampling steps for the diffusion model.

We report four metrics:

- **PSNR** (higher is better): how close the pixel values are to the real clear image.
- **SSIM** (higher is better): whether structure such as edges and textures matches.
- **CIEDE2000** (lower is better): colour error as people perceive it.
- **LPIPS** (lower is better): how different two images look according to a network trained on human similarity judgements.

## Results

<!-- TODO: update these numbers if the final model changes -->

| Method | PSNR ↑ | SSIM ↑ | CIEDE2000 ↓ | LPIPS ↓ | Time per image |
|---|---|---|---|---|---|
| Dark channel prior | 20.36 | **0.870** | 7.73 | 0.0773 | **1 ms** |
| Diffusion, 1 sample | 19.93 | 0.826 | 8.41 | 0.0885 | 425 ms |
| Diffusion, average of 4 samples | **21.38** | 0.868 | **7.09** | **0.0616** | 1,777 ms |

For reference, the raw hazy input scores a PSNR of 14.03 on the full test set. On that same full set the dark channel prior scores 20.63 PSNR and 0.876 SSIM, close to its numbers on our 200-image subset, so the subset looks representative.

<!-- TODO: add assets/comparison_grid.png (columns: hazy | dark channel prior | diffusion | ground truth) -->
![Side-by-side comparison on test images](assets/comparison_grid.png)

<!-- TODO: add assets/failure_cases.png (2-3 images where a method clearly fails) -->
![Cases where the methods struggle](assets/failure_cases.png)

**What the numbers say:**

1. **After only 8 epochs the diffusion model is already competitive.** A single sample sits a little behind the classic method (PSNR 19.93 vs 20.36, SSIM 0.826 vs 0.870).
2. **Diffusion is random, and averaging helps.** Each run starts from different noise and gives a slightly different answer. Averaging 4 of them cancels out much of the random error. The averaged result beats the classic method on PSNR, colour error and LPIPS, and roughly ties on SSIM (0.868 vs 0.870).
3. **That quality costs time.** The classic method takes about a millisecond, and the 4-sample average takes more than a thousand times longer.
4. **More training should help.** After one epoch our SSIM was about 0.61 (on 20 test images), and after 8 epochs it was about 0.83 (on 200). These are different subsets, so treat the comparison as a rough indication, but the model was clearly still improving.

## What went wrong (and what we learned)

- **A seed that broke training.** To compare epochs fairly we fixed a random seed inside the evaluation function. That also reset the global random generator, which controls the data shuffle, the noise levels and the dropout during training. After every evaluation, training would have replayed the same random sequence. We caught this in a code review before the main training run. The fix was a separate random generator used only for evaluation. The lesson is that making evaluation repeatable must never touch training randomness.
- **A leftover forward pass.** When we switched the training target from noise to v-prediction, the old code was still running the network a second time on every step. That made training slower and used more memory for nothing. After changing a loss, search for leftovers of the old version.
- **Tune on training data, not test data.** Choosing the classic method's patch size on training images kept the comparison fair.

## Limitations

- Everything is at 128×128, so our numbers are **not comparable** with published results at full resolution.
- We trained for only 8 epochs, on one run, so we have no measure of run-to-run variation.
- We evaluated on 200 images. The test split also appears to contain many repeated scenes (in our count, about 49 images each appearing 10 times), so it is less varied than its size suggests.
- We compared against one classical method and did not compare against other trained dehazing networks.
- Sampling is far slower than the classical method.

## What's next

- **Bridge or residual diffusion** (for example ResShift): start from the hazy image instead of pure noise, so far fewer steps are needed.
- Longer training, higher resolution and more data (more of the RESIDE dataset).
- A comparison with a trained dehazing network.
- Faster sampling.

<!-- TODO: if you finish the architecture experiments, add an "Experiments" section with a small table of what each change did -->

## Reproduce it

Code and results: [GitHub repo link]

```bash
pip install -r requirements.txt
python ddpm_dehaze.py --help    # lists the training and evaluation options
```

<!-- TODO: replace with the exact commands for training, evaluation and the DCP baseline -->

Training outputs for the 8-epoch run are in `runs/ddpm8/`, and the 4-sample evaluation is in `results_ddpm8_x4/`. Model checkpoints are large, so we attach them to a GitHub Release instead of committing them.

## References

- Ho, Jain, Abbeel. *Denoising Diffusion Probabilistic Models.* NeurIPS 2020.
- Song, Meng, Ermon. *Denoising Diffusion Implicit Models.* ICLR 2021.
- Nichol, Dhariwal. *Improved Denoising Diffusion Probabilistic Models.* ICML 2021.
- Salimans, Ho. *Progressive Distillation for Fast Sampling of Diffusion Models.* ICLR 2022 (v-prediction).
- Perez et al. *FiLM: Visual Reasoning with a General Conditioning Layer.* AAAI 2018.
- He, Sun, Tang. *Single Image Haze Removal Using Dark Channel Prior.* CVPR 2009.
- Li et al. *Benchmarking Single-Image Dehazing and Beyond (RESIDE).* IEEE TIP 2019.
- Zhang et al. *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric (LPIPS).* CVPR 2018.
- Sharma, Wu, Dalal. *The CIEDE2000 Color-Difference Formula.* Color Research & Application, 2005.
- Yue et al. *ResShift: Efficient Diffusion Model for Image Super-resolution by Residual Shifting.* NeurIPS 2023.

## Acknowledgements

[Professor and course, team members, dataset authors]
