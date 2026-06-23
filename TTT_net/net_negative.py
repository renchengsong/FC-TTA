import torch
import torch.nn as nn
import torch.nn.functional as F

class Net(nn.Module):
    def __init__(self, fps=30, max_delta_bpm=7):
        super(Net, self).__init__()
        self.fps = fps
        self.max_f = max_delta_bpm / 60.0

    def forward(self, input):
        B, D, C, H, W = input.shape
        device = input.device

        f = torch.empty(B, device=device).uniform_(-self.max_f, self.max_f)
        s = 1.0 + f
        e = s + s * f
        x = torch.arange(D, dtype=torch.float32, device=device).view(1, -1)

        Px = x * s.view(B, 1) + (x ** 2) * (e - s).view(B, 1) / (2 * D)
        Px = Px - Px[:, :1]
        Px = Px / Px[:, -1:] * (D - 1)
        Px = Px.clamp(0, D - 1)

        Px_norm = Px / (D - 1) * 2 - 1
        grid = Px_norm.view(B, D, 1, 1, 1)
        grid = grid.expand(B, D, H, W, 1)
        grid = grid.expand(B, D, H, W, 3)
        video = input.permute(0, 2, 1, 3, 4)

        modulated = F.grid_sample(
            video, grid, mode='bilinear', padding_mode='border', align_corners=True)

        modulated = modulated.permute(0, 2, 1, 3, 4)
        return modulated
