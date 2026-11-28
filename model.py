"""
===========================================================
 File:        model.py

 Description: MobileNetV2 model implementation with weight initialisation
===========================================================
"""

import torch
import torch.nn as nn

class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels,
                 kernel_size=3, stride=1, groups=1):

        padding = (kernel_size - 1) // 2

        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride,
                padding,
                groups=groups,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True)
        )


class InvertedResidual(nn.Module):

    def __init__(self, inp, oup, stride, expand_ratio):
        super().__init__()
        
        hidden_dim = int(inp * expand_ratio)
        
        self.use_res_connect = (stride == 1 and inp == oup)

        layers = []

        # Expansion layer
        if expand_ratio != 1:
            layers.append(ConvBNReLU(inp,hidden_dim,kernel_size=1))

        # Depthwise + Pointwise
        layers.extend([
            ConvBNReLU(hidden_dim,hidden_dim,stride=stride,groups=hidden_dim),
            nn.Conv2d(hidden_dim,oup,kernel_size=1,bias=False),
            nn.BatchNorm2d(oup)
        ])

        self.conv = nn.Sequential(*layers)

    def forward(self, x):

        if self.use_res_connect:
            return x + self.conv(x)

        return self.conv(x)


class MobileNetV2(nn.Module):

    def __init__(self, num_classes=10):
        super().__init__()

        input_channel = 32
        last_channel = 1280

        self.cfgs = [
            # t, c, n, s

            [1, 16, 1, 1],
            [6, 24, 2, 1],  # stride 1 for CIFAR10
            [6, 32, 3, 2],
            [6, 64, 4, 2],
            [6, 96, 3, 1],
            [6, 160, 3, 2],
            [6, 320, 1, 1],
        ]

        features = []

        # CIFAR-10 input: 32x32
        features.append(ConvBNReLU(3,input_channel,stride=1))

        for t, c, n, s in self.cfgs:
            output_channel = c
            for i in range(n):
                stride = s if i == 0 else 1
                features.append(InvertedResidual(input_channel,output_channel,stride,t))
                input_channel = output_channel

        features.append(ConvBNReLU(input_channel,last_channel,kernel_size=1))

        self.features = nn.Sequential(*features)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(last_channel,num_classes)
        self._initialize_weights()

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)

        return x

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight,mode='fan_out')

            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight,0,0.01)
                nn.init.zeros_(m.bias)