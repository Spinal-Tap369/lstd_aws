# lstd_core/fsnet_.py

from __future__ import annotations

from typing import Any, Iterator

import torch
from torch import nn
import torch.nn.functional as F

from itertools import chain


def normalize(W: torch.Tensor) -> torch.Tensor:
    W_norm = torch.norm(W)
    W_norm = torch.relu(W_norm - 1) + 1
    W = W / W_norm
    return W


class SamePadConv(nn.Module):
    def __init__(self, args: Any, in_channels: int, out_channels: int, kernel_size: int, dilation: int = 1,
                 groups: int = 1, gamma: float = 0.9):
        super().__init__()
        self.receptive_field = (kernel_size - 1) * dilation + 1
        padding = self.receptive_field // 2
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            padding=padding,
            dilation=dilation,
            groups=groups, bias=False
        )
        self.bias = torch.nn.Parameter(torch.zeros([out_channels]), requires_grad=True)
        self.padding = padding
        self.dilation = dilation
        self.kernel_size = kernel_size

        self.grad_dim, self.shape = [], []
        for p in self.conv.parameters():
            self.grad_dim.append(p.numel())
            self.shape.append(p.size())
        self.dim = sum(self.grad_dim)
        self.in_channels = in_channels
        self.out_features = out_channels

        self.n_chunks = in_channels
        self.chunk_in_d = self.dim // self.n_chunks
        self.chunk_out_d = int(in_channels * kernel_size // self.n_chunks)

        self.grads: torch.Tensor
        self.f_grads: torch.Tensor
        self.register_buffer("grads", torch.zeros(sum(self.grad_dim)))
        self.register_buffer("f_grads", torch.zeros(sum(self.grad_dim)))
        nh = 64
        self.controller = nn.Sequential(nn.Linear(self.chunk_in_d, nh), nn.SiLU())
        self.calib_w = nn.Linear(nh, self.chunk_out_d)
        self.calib_b = nn.Linear(nh, out_channels // in_channels)
        self.calib_f = nn.Linear(nh, out_channels // in_channels)
        dim = self.n_chunks * (self.chunk_out_d + 2 * out_channels // in_channels)
        self.W: nn.Parameter = nn.Parameter(torch.empty(dim, 32), requires_grad=False)
        nn.init.xavier_uniform_(self.W.data)
        self.W.data = normalize(self.W.data)
        self.q_ema: torch.Tensor
        self.register_buffer("q_ema", torch.zeros(dim))

        # self.calib_w = torch.nn.Parameter(torch.ones(out_channels, in_channels,1), requires_grad = True)
        # self.calib_b = torch.nn.Parameter(torch.zeros([out_channels]), requires_grad = True)
        # self.calib_f = torch.nn.Parameter(torch.ones(1,out_channels,1), requires_grad = True)

        self.remove = 1 if self.receptive_field % 2 == 0 else 0
        self.gamma = gamma
        self.f_gamma = 0.3
        self.cos = nn.CosineSimilarity(dim=0, eps=1e-6)
        self.trigger = 0
        self.tau = args.tau

    def ctrl_params(self) -> Iterator[nn.Parameter]:
        c_iter = chain(self.controller.parameters(), self.calib_w.parameters(),
                       self.calib_b.parameters(), self.calib_f.parameters())
        for p in c_iter:
            yield p

    @torch.no_grad()
    def store_grad(self) -> None:
        # print('storing grad')
        if self.conv.weight.grad is None:
            return
        grad = self.conv.weight.grad.detach().clone()
        grad = nn.functional.normalize(grad)
        grad = grad.view(-1)
        self.f_grads.mul_(self.f_gamma).add_((1 - self.f_gamma) * grad)
        if not self.training:
            e = self.cos(self.f_grads, self.grads)

            if bool(e < -self.tau):
                self.trigger = 1
        self.grads.mul_(self.gamma).add_((1 - self.gamma) * grad)

    def fw_chunks(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.grads.view(self.n_chunks, -1)
        rep = self.controller(x)
        w = self.calib_w(rep)
        b = self.calib_b(rep)
        f = self.calib_f(rep)
        q = torch.cat([w.view(-1), b.view(-1), f.view(-1)])
        if torch.count_nonzero(self.q_ema).item() == 0:
            self.q_ema.copy_(q.detach())
        else:
            self.q_ema.mul_(self.f_gamma).add_((1 - self.f_gamma) * q.detach())
            q = self.q_ema
        if self.trigger == 1:
            dim = w.size(0)
            self.trigger = 0
            # read

            att = q @ self.W
            att = F.softmax(att / 0.5, dim=0)

            v, idx = torch.topk(att, 2)
            ww = torch.index_select(self.W, 1, idx)
            idx = idx.unsqueeze(1).float()
            old_w = ww @ idx
            # write memory
            s_att = torch.zeros(att.size(0), device=att.device, dtype=att.dtype)
            s_att[idx.squeeze().long()] = v.squeeze()
            W = old_w @ s_att.unsqueeze(0)
            mask = torch.ones_like(W)
            mask[:, idx.squeeze().long()] = self.tau
            self.W.data = mask * self.W.data + (1 - mask) * W
            self.W.data = normalize(self.W.data)
            # retrieve
            ll = torch.split(old_w, dim)
            nw, nb, nf = w.size(1), b.size(1), f.size(1)
            o_w, o_b, o_f = torch.cat(*[ll[:nw]]), torch.cat(*[ll[nw:nw + nb]]), torch.cat(*[ll[-nf:]])

            w = self.tau * w + (1 - self.tau) * o_w.view(w.size())
            b = self.tau * b + (1 - self.tau) * o_b.view(b.size())
            f = self.tau * f + (1 - self.tau) * o_f.view(f.size())
        f = f.view(-1).unsqueeze(0).unsqueeze(2)

        return w.unsqueeze(0), b.view(-1), f

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w, b, f = self.fw_chunks()

        cw = self.conv.weight * w
        # cw = self.conv.weight
        conv_out = F.conv1d(x, cw, padding=self.padding, dilation=self.dilation, bias=self.bias * b)
        out = f * conv_out
        return out

    def representation(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        if self.remove > 0:
            out = out[:, :, : -self.remove]
        return out

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        if self.remove > 0:
            out = out[:, :, : -self.remove]
        return out


class ConvBlock(nn.Module):
    def __init__(self, args: Any, in_channels: int, out_channels: int, kernel_size: int, dilation: int,
                 final: bool = False, gamma: float = 0.9):
        super().__init__()
        self.conv1 = SamePadConv(args, in_channels, out_channels, kernel_size, dilation=dilation, gamma=gamma)
        self.conv2 = SamePadConv(args, out_channels, out_channels, kernel_size, dilation=dilation, gamma=gamma)
        self.projector = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels or final else None

    def ctrl_params(self) -> Iterator[nn.Parameter]:
        c_iter = chain(self.conv1.controller.parameters(), self.conv1.calib_w.parameters(),
                       self.conv1.calib_b.parameters(), self.conv1.calib_f.parameters(),
                       self.conv2.controller.parameters(), self.conv2.calib_w.parameters(),
                       self.conv2.calib_b.parameters(), self.conv2.calib_f.parameters())

        return c_iter

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x if self.projector is None else self.projector(x)
        x = F.gelu(x)
        x = self.conv1(x)
        x = F.gelu(x)
        x = self.conv2(x)
        return x + residual


class DilatedConvEncoder(nn.Module):
    def __init__(self, args: Any, in_channels: int, channels: list[int], kernel_size: int, gamma: float = 0.9):
        super().__init__()
        self.net = nn.Sequential(*[
            ConvBlock(
                args,
                channels[i - 1] if i > 0 else in_channels,
                channels[i],
                kernel_size=kernel_size,
                dilation=2 ** i,
                final=(i == len(channels) - 1), gamma=gamma
            )
            for i in range(len(channels))
        ])

    def ctrl_params(self) -> Iterator[nn.Parameter]:
        ctrl = []
        for l in self.net:
            ctrl.append(l.ctrl_params())
        c = chain(*ctrl)
        for p in c:
            yield p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
