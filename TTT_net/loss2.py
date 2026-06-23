import torch
import torch.nn as nn
import torch.fft as fft


# ----------
def compute_psd(x, n_fft=None, fps=30.0):
    B, T = x.shape
    if n_fft is None:
        n_fft = T
    x_centered = x - x.mean(dim=1, keepdim=True)
    rfft_out = fft.rfft(x_centered, n=n_fft, dim=1)
    psd = torch.abs(rfft_out) ** 2
    freqs = fft.rfftfreq(n_fft, 1/fps).to(x.device)
    mask = (freqs >= 0.66) & (freqs <= 3.0)
    return freqs[mask], psd[:, mask]


def bandwidth_loss(x):
    freqs, psd = compute_psd(x)
    use_idx = (freqs >= 0.66) & (freqs <= 3.0)
    use_energy = psd[:, use_idx].sum(dim=1)
    zero_energy = psd[:, ~use_idx].sum(dim=1)
    loss = (zero_energy / (use_energy + zero_energy + 1e-10)).mean()
    return loss


def sparsity_loss(x):
    freqs, psd = compute_psd(x)
    signal_idx = psd.argmax(dim=1)
    signal_freq = freqs[signal_idx].view(-1, 1)
    low_cut = signal_freq - 0.1
    high_cut = signal_freq + 0.1
    freqs_exp = freqs.unsqueeze(0).repeat(psd.shape[0], 1)
    band_mask = (freqs_exp >= low_cut) & (freqs_exp <= high_cut)
    signal_power = (psd * band_mask).sum(dim=1)
    total_power = psd.sum(dim=1)
    noise_power = total_power - signal_power
    loss = (noise_power / (total_power + 1e-10)).mean()
    return loss

class ExtraFreqLoss(nn.Module):
    def __init__(self, Fs=30.0, nfft=None):
        super().__init__()
        self.fps = Fs
        self.nfft = nfft

    def forward(self, pos_rppg1, pos_rppg2):
        # Bandwidth Loss
        lb1 = bandwidth_loss(pos_rppg1)
        lb2 = bandwidth_loss(pos_rppg2)
        lb = (lb1 + lb2) / 2

        # Sparsity Loss
        ls1 = sparsity_loss(pos_rppg1)
        ls2 = sparsity_loss(pos_rppg2)
        ls = (ls1 + ls2) / 2

        return lb, ls

class TAL(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()

    def forward(self, input_signal, amplified_signal):
        input_amp = input_signal.abs().mean(dim=1)
        output_amp = amplified_signal.abs().mean(dim=1)

        loss = self.mse(output_amp, input_amp)
        return loss
