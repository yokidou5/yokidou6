import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        # 定义卷积层
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)  # 输入3个通道，输出32个通道，卷积核大小3x3
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1) # 输入32个通道，输出64个通道，卷积核大小3x3
        self.pool = nn.MaxPool2d(2, 2)               # 最大池化层
        self.fc1 = nn.Linear(64 * 8 * 8, 512)         # 全连接层
        self.fc2 = nn.Linear(512, 10)                 # 输出层，10个类别
        self.dropout = nn.Dropout(0.5)                # Dropout层，防止过拟合

    def forward(self, x):
        # 前向传播
        x = self.pool(F.relu(self.conv1(x)))          # 激活+池化
        x = self.pool(F.relu(self.conv2(x)))          # 激活+池化
        x = x.view(-1, 64 * 8 * 8)                    # 展平
        x = F.relu(self.fc1(x))                       # 激活
        x = self.dropout(x)                           # Dropout
        x = self.fc2(x)                               # 输出
        return x
