#!/usr/bin/env python3
"""
Method 3 - Conditional residual DDPM

Same network, noise schedule, optimiser and training budget as ddpm_vpred.py. The ONLY difference is
what is diffused: instead of generating the clean image from noise, the model generates the CORRECTION that
turns the hazy image into the clean one:  residual = (clear - hazy) / 2  (scaled into [-1, 1]), and
dehazed image = hazy + 2 * residual. The network only has to learn what haze adds, not whole scenes.

Network     FiLM U-Net with self-attention (15.6M parameters), shared with ddpm_vpred.py
Noise       cosine schedule
Diffuses    the scaled residual
Output      the residual directly (x0-prediction)
Loss        L1
Optimiser   Adam, lr 1e-4

    python ddpm_residual.py train --epochs 12       # re-run the same command to resume after an interruption
    python ddpm_residual.py eval                    # -> results_residual/
    python ddpm_residual.py train --benchmark       # speed test + time estimates
See common.py for everything that is shared between methods.
"""
from common import Method, l1_loss, run
from ddpm_vpred import ConditionalDehazeUNet

METHOD = Method(
    name="residual", label="DDPM residual",
    build_model=lambda tile: ConditionalDehazeUNet(),
    schedule="cosine", diffuse="residual", output="x0",
    loss=l1_loss, lr=1e-4, weight_decay=0.0,
)

if __name__ == "__main__":
    run(METHOD)
