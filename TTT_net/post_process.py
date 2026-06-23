import torch
import numpy as np
from scipy.signal import butter, filtfilt


class Filter:
    def __init__(self, fs=30, lowcut=0.65, highcut=2.5, order=2, filter_type='low'):
        self.fs = fs
        self.lowcut = lowcut
        self.highcut = highcut
        self.order = order
        self.filter_type = filter_type
    def butter_filter(self, data, target_length):
        nyquist = 0.5 * self.fs
        normal_lowcut = self.lowcut / nyquist
        normal_highcut = self.highcut / nyquist
        b, a = butter(self.order, [normal_lowcut, normal_highcut], btype=self.filter_type, analog=False)

        filtered_data = filtfilt(b, a, data)

        if len(filtered_data) < target_length:
            filtered_data = np.pad(filtered_data, (0, target_length - len(filtered_data)), mode='reflect')

        return filtered_data[:target_length]

    def apply(self, data):
        device = data.device
        data = data.cpu().detach().numpy()
        batch_size, time_steps = data.shape
        filtered_pred = []

        for i in range(batch_size):
            filtered_sample = self.butter_filter(data[i, :], target_length=time_steps)
            filtered_pred.append(filtered_sample)

        filtered_pred = np.array(filtered_pred, dtype=np.float32)

        return torch.tensor(filtered_pred, dtype=torch.float32).to(device)


class Smoother:
    def __init__(self, window_size):
        self.window_size = window_size

    def moving_average(self, data, target_length):
        is_tensor = isinstance(data, torch.Tensor)
        device = data.device if is_tensor else None
        data = data.cpu().detach().numpy() if is_tensor else data

        if len(data) < self.window_size:
            raise ValueError(f"window_size ({self.window_size})")

        smoothed_data = np.convolve(data, np.ones(self.window_size) / self.window_size, mode='valid')

        if len(smoothed_data) < target_length:
            smoothed_data = np.pad(smoothed_data, (0, target_length - len(smoothed_data)), mode='reflect')
        smoothed_data = smoothed_data[:target_length]

        if is_tensor:
            return torch.tensor(smoothed_data, dtype=torch.float32).to(device)
        return smoothed_data

    def apply(self, data):
        is_tensor = isinstance(data, torch.Tensor)
        device = data.device if is_tensor else None
        data = data.cpu().detach().numpy() if is_tensor else data

        smoothed_data = self.moving_average(data, target_length=len(data))

        if is_tensor:
            return torch.tensor(smoothed_data, dtype=torch.float32).to(device)
        return smoothed_data




