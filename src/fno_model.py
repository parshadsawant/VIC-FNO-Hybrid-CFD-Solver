#!/usr/bin/env python3
"""
FNO Model for VIC Error Correction
This file is STANDALONE - doesn't depend on vic_validated.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os

class SpectralConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, modes1, modes2):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2

        self.scale = (1 / (in_channels * out_channels))
        self.weights1 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, 
                                                              self.modes1, self.modes2, 
                                                              dtype=torch.cfloat))
        self.weights2 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, 
                                                              self.modes1, self.modes2, 
                                                              dtype=torch.cfloat))

    def compl_mul2d(self, input, weights):
        return torch.einsum("bixy,ioxy->boxy", input, weights)

    def forward(self, x):
        batchsize = x.shape[0]
        x_ft = torch.fft.rfft2(x)
        
        out_ft = torch.zeros(batchsize, self.out_channels, x.size(-2), x.size(-1)//2 + 1, 
                            dtype=torch.cfloat, device=x.device)
        
        out_ft[:, :, :self.modes1, :self.modes2] = \
            self.compl_mul2d(x_ft[:, :, :self.modes1, :self.modes2], self.weights1)
        out_ft[:, :, -self.modes1:, :self.modes2] = \
            self.compl_mul2d(x_ft[:, :, -self.modes1:, :self.modes2], self.weights2)

        x = torch.fft.irfft2(out_ft, s=(x.size(-2), x.size(-1)))
        return x

class VIC_FNO(nn.Module):
    def __init__(self, modes1=12, modes2=12, width=64, n_layers=4):
        super().__init__()
        
        self.modes1 = modes1
        self.modes2 = modes2
        self.width = width
        self.n_layers = n_layers
        
        self.fc0 = nn.Linear(3, self.width)
        
        self.fourier_layers = nn.ModuleList([
            SpectralConv2d(self.width, self.width, self.modes1, self.modes2) 
            for _ in range(n_layers)
        ])
        
        self.conv_layers = nn.ModuleList([
            nn.Conv2d(self.width, self.width, 1) 
            for _ in range(n_layers)
        ])
        
        self.fc1 = nn.Linear(self.width, 128)
        self.fc2 = nn.Linear(128, 1)
        
        self.activation = F.gelu

    def forward(self, x):
        grid = self.get_grid(x.shape, x.device)
        x = torch.cat((x, grid), dim=1)
        
        x = x.permute(0, 2, 3, 1)
        x = self.fc0(x)
        x = x.permute(0, 3, 1, 2)
        
        for fourier_layer, conv_layer in zip(self.fourier_layers, self.conv_layers):
            x1 = fourier_layer(x)
            x2 = conv_layer(x)
            x = self.activation(x1 + x2)
        
        x = x.permute(0, 2, 3, 1)
        x = self.fc1(x)
        x = self.activation(x)
        x = self.fc2(x)
        x = x.permute(0, 3, 1, 2)
        
        return x
    
    def get_grid(self, shape, device):
        batchsize, _, size_x, size_y = shape
        gridx = torch.tensor(np.linspace(0, 1, size_x), dtype=torch.float)
        gridx = gridx.reshape(1, 1, size_x, 1).repeat([batchsize, 1, 1, size_y])
        gridy = torch.tensor(np.linspace(0, 1, size_y), dtype=torch.float)
        gridy = gridy.reshape(1, 1, 1, size_y).repeat([batchsize, 1, size_x, 1])
        return torch.cat((gridx, gridy), dim=1).to(device)

def load_fno_model(checkpoint_path=None, device='cpu'):
    """Helper function to load trained model"""
    model = VIC_FNO(modes1=12, modes2=12, width=64, n_layers=4)
    if checkpoint_path and os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        print(f"✓ Loaded FNO model from {checkpoint_path}")
    model.to(device)
    model.eval()
    return model

if __name__ == "__main__":
    print("Testing FNO model...")
    model = VIC_FNO()
    test_input = torch.randn(2, 1, 64, 64)
    output = model(test_input)
    print(f"✓ Input: {test_input.shape}, Output: {output.shape}")
    print(f"✓ Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print("✓ FNO model ready!")
