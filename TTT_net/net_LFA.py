import torch
import torch.nn as nn
import torch.nn.functional as F


class Net(nn.Module):
    def __init__(self, base_filter, video_length, in_channels, out_channels):
        super(Net, self).__init__()

        self.conv1 = nn.Conv3d(in_channels, base_filter, kernel_size=3, stride=1, padding=1)

        self.res1 = nn.Sequential(
            nn.Conv3d(base_filter, base_filter, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv3d(base_filter, base_filter, kernel_size=3, stride=1, padding=1)
        )

        self.mod_gap = nn.AdaptiveAvgPool3d((video_length, 1, 1))
        self.mod_conv1d = nn.Conv1d(base_filter, 1, kernel_size=3, stride=1, padding=1)
        self.mod_lstm = nn.LSTM(2, 1, num_layers=1, batch_first=True)
        self.final_conv = nn.Conv3d(base_filter, out_channels, kernel_size=1)

    def forward(self, input, expanded_ratio):
        N, D, C, H, W = input.size()
        input = input.transpose(1, 2)

        feat = self.conv1(input)
        feat = self.res1(feat)

        mod_feat = self.mod_gap(feat)
        mod_feat = mod_feat.squeeze(3).squeeze(3)
        mod_feat = self.mod_conv1d(mod_feat)

        ratio = expanded_ratio.unsqueeze(1)
        fuse_feat = torch.cat((mod_feat, ratio), 1)

        mod_feat = fuse_feat.transpose(1, 2)
        mod_feat, _ = self.mod_lstm(mod_feat)

        mod_feat = mod_feat.view(N, 1, D, 1, 1)
        after_mod = torch.mul(feat, mod_feat)

        output = self.final_conv(after_mod)
        output = output.transpose(1, 2)

        return output
