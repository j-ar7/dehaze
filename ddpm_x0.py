#!/usr/bin/env python3
"""
Method 2 - Conditional DDPM, x0-prediction

Same network, noise schedule, optimiser and training budget as ddpm_vpred.py. The ONLY difference is
what the network is asked to output: the clean image itself instead of the "v" mix of noise and image.

Network     FiLM U-Net with self-attention (15.6M parameters), shared with ddpm_vpred.py
Noise       cosine schedule
Diffuses    the clean image
Output      the clean image directly (x0-prediction)
Loss        L1
Optimiser   Adam, lr 1e-4

    python ddpm_x0.py train --epochs 12             # re-run the same command to resume after an interruption
    python ddpm_x0.py eval                          # -> results_x0/
    python ddpm_x0.py train --benchmark             # speed test + time estimates
See common.py for everything that is shared between methods.
"""
from common import Method, l1_loss, run
from ddpm_vpred import ConditionalDehazeUNet

METHOD = Method(
    name="x0", label="DDPM x0",
    build_model=lambda tile: ConditionalDehazeUNet(),
    schedule="cosine", diffuse="clear", output="x0",
    loss=l1_loss, lr=1e-4, weight_decay=0.0,
)

if __name__ == "__main__":
    run(METHOD)
