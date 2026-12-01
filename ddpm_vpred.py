#!/usr/bin/env python3
"""
Method 1 - Conditional DDPM, v-prediction  (the original model of this project)

Network     FiLM U-Net with self-attention (15.6M parameters)
Noise       cosine schedule
Diffuses    the clean image
Output      v = sqrt(ab) * noise - sqrt(1 - ab) * x0   (v-prediction)
Loss        MSE on v  +  0.1 * L1 on the implied clean image
Optimiser   Adam, lr 1e-4

    python ddpm_vpred.py train --epochs 12          # re-run the same command to resume after an interruption
    python ddpm_vpred.py eval                       # -> results_vpred/
    python ddpm_vpred.py train --benchmark          # speed test + time estimates
See common.py for everything that is shared between methods.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import Method, run, vpred_loss


class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=time.device) * -emb)
        emb = time[:, None] * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_emb_dim):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.GroupNorm(8, in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        )
        self.time_mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_emb_dim, out_channels * 2))  # scale + shift (FiLM)
        self.conv2 = nn.Sequential(
            nn.GroupNorm(8, out_channels),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        )
        self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv1(x)
        scale, shift = self.time_mlp(t_emb).view(x.shape[0], -1, 1, 1).chunk(2, dim=1)
        h = h * (1 + scale) + shift
        h = self.conv2(h)
        return h + self.shortcut(x)


class AttentionBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.group_norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj_out = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.group_norm(x)).chunk(3, dim=1)
        q, k, v = [t.reshape(b, 1, c, h * w).transpose(2, 3) for t in (q, k, v)]  # (B, 1, N, C)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(2, 3).reshape(b, c, h, w)
        return self.proj_out(out) + x


class ConditionalDehazeUNet(nn.Module):
    def __init__(self, time_emb_dim=256, base_ch=64):
        super().__init__()
        self.time_embed = nn.Sequential(
            SinusoidalPositionEmbeddings(dim=time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.SiLU(),
        )
        self.gateway = nn.Conv2d(6, base_ch, kernel_size=3, padding=1)  # noisy image + hazy image
        self.down1 = ResBlock(base_ch, base_ch, time_emb_dim)
        self.pool1 = nn.MaxPool2d(2)
        self.down2 = ResBlock(base_ch, base_ch * 2, time_emb_dim)
        self.pool2 = nn.MaxPool2d(2)
        self.down3 = ResBlock(base_ch * 2, base_ch * 4, time_emb_dim)
        self.attn3 = AttentionBlock(base_ch * 4)
        self.pool3 = nn.MaxPool2d(2)
        self.mid_res1 = ResBlock(base_ch * 4, base_ch * 8, time_emb_dim)
        self.mid_attn = AttentionBlock(base_ch * 8)
        self.mid_res2 = ResBlock(base_ch * 8, base_ch * 8, time_emb_dim)
        self.up1 = nn.Upsample(scale_factor=2, mode="nearest")
        self.up_res1 = ResBlock(base_ch * 8 + base_ch * 4, base_ch * 4, time_emb_dim)
        self.up_attn1 = AttentionBlock(base_ch * 4)
        self.up2 = nn.Upsample(scale_factor=2, mode="nearest")
        self.up_res2 = ResBlock(base_ch * 4 + base_ch * 2, base_ch * 2, time_emb_dim)
        self.up3 = nn.Upsample(scale_factor=2, mode="nearest")
        self.up_res3 = ResBlock(base_ch * 2 + base_ch, base_ch, time_emb_dim)
        self.final_conv = nn.Conv2d(base_ch, 3, kernel_size=3, padding=1)

    def forward(self, x_t, hazy_img, t):
        t_emb = self.time_embed(t)
        x = self.gateway(torch.cat([x_t, hazy_img], dim=1))
        d1 = self.down1(x, t_emb)
        d2 = self.down2(self.pool1(d1), t_emb)
        d3 = self.attn3(self.down3(self.pool2(d2), t_emb))
        m = self.mid_res1(self.pool3(d3), t_emb)
        m = self.mid_attn(m)
        m = self.mid_res2(m, t_emb)
        u1 = self.up_attn1(self.up_res1(torch.cat([self.up1(m), d3], dim=1), t_emb))
        u2 = self.up_res2(torch.cat([self.up2(u1), d2], dim=1), t_emb)
        u3 = self.up_res3(torch.cat([self.up3(u2), d1], dim=1), t_emb)
        return self.final_conv(u3)


def add_args(parser):
    parser.add_argument("--l1_weight", type=float, default=0.1, help="weight of the L1 term on the implied clean image")


METHOD = Method(
    name="vpred", label="DDPM v-pred",
    build_model=lambda tile: ConditionalDehazeUNet(),
    schedule="cosine", diffuse="clear", output="v",
    loss=vpred_loss, lr=1e-4, weight_decay=0.0, add_args=add_args,
)

if __name__ == "__main__":
    run(METHOD)
