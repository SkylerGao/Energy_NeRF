import torch
import math

import torch.nn as nn

# 原版NeRF使用的正余弦编码
class SinCosEmbedding(nn.Module):
    def __init__(self, sys_params):
        super(SinCosEmbedding, self).__init__() 
        self.sys_param = sys_params
        self.device = self.sys_param["device_type"]
        self.n_freqs = self.sys_param["emb_freqs_dir"]
        self.in_channels = 3
        self.funcs = [torch.sin, torch.cos]
        self.out_channels = self.in_channels*(len(self.funcs)*self.n_freqs+1)
        self.freq_bands = 2**torch.linspace(0, self.n_freqs-1, self.n_freqs, device=self.device)

    # x: [batch, 1, 1, 3]
    def forward(self, x):
        shape = x.shape
        spectrum = x[...,None]*self.freq_bands
        sin,cos = spectrum.sin(), spectrum.cos()
        input_enc = torch.stack([sin, cos],dim=-2)
        x_enc = input_enc.reshape(shape[:-1] + (-1,))
        x_enc = torch.cat([x, x_enc],dim=-1)
        return x_enc