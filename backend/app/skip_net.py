"""Encoder-decoder with narrow skip connections, after Ulyanov et al., "Deep Image Prior".

Re-implemented from the reference `models/skip.py` of
https://github.com/DmitryUlyanov/deep-image-prior (Apache License 2.0), keeping the same
structure: per scale a stride-2 conv, a conv, the deeper scale, an upsample, then BN on the
concatenation, a 3x3 conv and a 1x1 conv. Skip connections are only a few channels wide
(1x1 convs), which stops the network from copying the noisy input to the output.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


def _conv(in_c: int, out_c: int, k: int, stride: int = 1) -> nn.Sequential:
    layers: list[nn.Module] = []
    if k > 1:
        layers.append(nn.ReflectionPad2d(k // 2))
    layers.append(nn.Conv2d(in_c, out_c, k, stride, bias=True))
    return nn.Sequential(*layers)


def _cbr(in_c: int, out_c: int, k: int, stride: int = 1) -> list[nn.Module]:
    return [_conv(in_c, out_c, k, stride), nn.BatchNorm2d(out_c), nn.LeakyReLU(0.2, inplace=True)]


class _Concat(nn.Module):
    def __init__(self, *branches: nn.Module):
        super().__init__()
        self.branches = nn.ModuleList(branches)

    def forward(self, x):
        return torch.cat([b(x) for b in self.branches], dim=1)


def _scale(i: int, in_c: int, down: Sequence[int], up: Sequence[int], skip: Sequence[int], mode: str) -> nn.Sequential:
    last = i == len(down) - 1
    deeper_layers = _cbr(in_c, down[i], 3, 2) + _cbr(down[i], down[i], 3)
    if last:
        k = down[i]
    else:
        deeper_layers.append(_scale(i + 1, down[i], down, up, skip, mode))
        k = up[i + 1]
    deeper_layers.append(nn.Upsample(scale_factor=2, mode=mode))
    deeper = nn.Sequential(*deeper_layers)

    if skip[i] > 0:
        head: nn.Module = _Concat(nn.Sequential(*_cbr(in_c, skip[i], 1)), deeper)
    else:
        head = deeper
    merged = skip[i] + k
    return nn.Sequential(
        head,
        nn.BatchNorm2d(merged),
        *_cbr(merged, up[i], 3),
        *_cbr(up[i], up[i], 1),
    )


class SkipNet(nn.Module):
    """Input (N, in_channels, H, W) with H and W divisible by 2**scales."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        channels: int = 128,
        scales: int = 5,
        skip_channels: int = 4,
        upsample_mode: str = "bilinear",
    ):
        super().__init__()
        down = [channels] * scales
        up = [channels] * scales
        skip = [skip_channels] * scales
        self.body = _scale(0, in_channels, down, up, skip, upsample_mode)
        self.out = nn.Sequential(_conv(up[0], out_channels, 1), nn.Sigmoid())
        self.divisor = 2**scales

    def forward(self, x):
        return self.out(self.body(x))


def _scale_g(
    i: int,
    in_c: int,
    down: Sequence[int],
    up: Sequence[int],
    skip: Sequence[int],
    f_down: Sequence[int],
    f_up: Sequence[int],
    f_skip: int,
    mode: str,
    need1x1_up: bool,
) -> nn.Sequential:
    last = i == len(down) - 1
    deeper_layers = _cbr(in_c, down[i], f_down[i], 2) + _cbr(down[i], down[i], f_down[i])
    if last:
        k = down[i]
    else:
        deeper_layers.append(_scale_g(i + 1, down[i], down, up, skip, f_down, f_up, f_skip, mode, need1x1_up))
        k = up[i + 1]
    deeper_layers.append(nn.Upsample(scale_factor=2, mode=mode))
    deeper = nn.Sequential(*deeper_layers)

    head: nn.Module = _Concat(nn.Sequential(*_cbr(in_c, skip[i], f_skip)), deeper) if skip[i] > 0 else deeper
    merged = skip[i] + k
    layers: list[nn.Module] = [head, nn.BatchNorm2d(merged), *_cbr(merged, up[i], f_up[i])]
    if need1x1_up:
        layers += _cbr(up[i], up[i], 1)
    return nn.Sequential(*layers)


class ConfigurableSkipNet(nn.Module):
    """The Deep Image Prior `skip` network with per-scale channel counts and filter sizes.

    Matches `models/skip.py` of the reference implementation. Used for the inpainting recipes,
    which differ in depth, skip width (0 = plain encoder-decoder), filter sizes and upsampling.
    Input H and W must be divisible by 2**len(down).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        down: Sequence[int],
        up: Sequence[int],
        skip: Sequence[int],
        filter_down: int = 3,
        filter_up: int = 3,
        filter_skip: int = 1,
        upsample_mode: str = "nearest",
        need1x1_up: bool = True,
    ):
        super().__init__()
        n = len(down)
        self.body = _scale_g(
            0, in_channels, down, up, skip, [filter_down] * n, [filter_up] * n, filter_skip,
            upsample_mode, need1x1_up,
        )
        self.out = nn.Sequential(_conv(up[0], out_channels, 1), nn.Sigmoid())
        self.divisor = 2**n

    def forward(self, x):
        return self.out(self.body(x))
