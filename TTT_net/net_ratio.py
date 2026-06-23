import torch
import torch.nn as nn
import numpy as np

class Net(nn.Module):
    def __init__(self, video_length, num_negative):
        super(Net, self).__init__()

        self.video_length = video_length
        self.num_negative = num_negative

    def frequency_ratio(self):
        ratio_interval1 = np.random.uniform(0.3, 0.8)
        ratio_interval2 = np.random.uniform(1.2, 1.7)
        random_ratio = np.random.choice([ratio_interval1, ratio_interval2])
        return random_ratio

    def generate_ratio_array(self):
        ratio_array = []
        for i in range(self.num_negative):
            ratio = np.repeat(self.frequency_ratio(), self.video_length)
            ratio_array.append(ratio)
        ratio_array = torch.tensor(np.array(ratio_array))
        return ratio_array



