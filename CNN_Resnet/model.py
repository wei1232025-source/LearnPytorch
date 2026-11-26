import torch
import torch.nn as nn


class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()

        # 一层卷积
        self.conv1 = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=stride,
            bias=False
        )

        self.bn1 = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU(inplace=True)

        # 二层卷积
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            bias=False
        )

        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride!=1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride = stride
                ),
                nn.BatchNorm2d(in_channels)
            )

        else:
            self.shortcut = nn.Identity()


    def forward(self, x):
        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        # 残差连接
        out = out + identity

        out = self.relu(out)

        return out


class ResNetMNIST(nn.Module):
    def __init__(self):
        super().__init__()

        self.in_channels = 32

        # 初始卷积
        self.