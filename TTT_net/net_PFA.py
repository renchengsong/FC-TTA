import torch
import torch.nn as nn
import torch.fft as fft

class PeakFrequencyAmplifier(nn.Module):
    def __init__(self, n_fft=None, fps=30.0, hidden=64):
        super().__init__()
        self.n_fft = n_fft
        self.fps = fps
        self.hidden = hidden

        self.conv1 = nn.Conv1d(1, hidden, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(hidden, 1, kernel_size=3, padding=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        B, T = x.shape
        x_in = x.unsqueeze(1)
        h = self.conv1(x_in)
        h = self.relu(h)
        h = self.conv2(h)
        weights = 1 + 0.5 * self.sigmoid(h)
        out = x_in * weights

        return out.squeeze(1)


