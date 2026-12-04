"""CRNN-CTC network with a ConvNeXt-Tiny backbone (architecture of the trained Sorani-HWord model).

Input:  (N, 1, 96, W) grayscale images scaled to [-1, 1], W a multiple of 32.
Output: (N, W/2, n_classes) logits; class 0 is the CTC blank.
The backbone is built without ImageNet weights: all weights come from the released checkpoints.
"""
import torch
import torch.nn as nn


def make_backbone():
    """ConvNeXt-Tiny features with a 1-channel stem and downsampling only in height after the stem.

    Width stride is 4 (stem only); height is reduced by 32 in total.
    """
    import torchvision.models as tv
    net = tv.convnext_tiny(weights=None).features
    net[0][0] = nn.Conv2d(1, 96, 4, 4)
    for i in (2, 4, 6):                       # 2x2/2 downsampling -> 2x1/(2,1): keeps the width
        old = net[i][1]
        net[i][1] = nn.Conv2d(old.in_channels, old.out_channels, (2, 1), (2, 1))
    return net[0], nn.Sequential(*net[1:]), 768


class ConvNeXtCRNN(nn.Module):
    def __init__(self, n_classes, height=96):
        super().__init__()
        self.stem, self.layers, ch = make_backbone()
        self.collapse = nn.Sequential(nn.Conv2d(ch, 512, (height // 32, 1), bias=False),
                                      nn.BatchNorm2d(512), nn.ReLU(True))
        self.up = nn.ConvTranspose1d(512, 512, 4, 2, 1)      # x2 time steps
        self.drop = nn.Dropout(0.3)
        self.rnn = nn.LSTM(512, 256, num_layers=2, bidirectional=True, batch_first=True, dropout=0.3)
        self.fc = nn.Linear(512, n_classes)

    def forward(self, x):
        f = self.collapse(self.layers(self.stem(x))).squeeze(2)
        f = torch.relu(self.up(self.drop(f))).permute(0, 2, 1)
        o, _ = self.rnn(self.drop(f))
        return self.fc(self.drop(o))
