"""Small CNN: 2 conv layers + 2 fully connected, configurable filters/dropout."""

import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    def __init__(self, in_channels, img_size, num_classes, num_filters=32, dropout=0.3):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, num_filters, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(num_filters, num_filters * 2, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(dropout)

        # After 2x (conv + pool): spatial dims are img_size/4
        reduced = img_size // 4
        fc_input = num_filters * 2 * reduced * reduced

        self.fc1 = nn.Linear(fc_input, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.dropout(torch.relu(self.fc1(x)))
        x = self.fc2(x)
        return x
