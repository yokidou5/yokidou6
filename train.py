import torch

def train_one_epoch(model, trainloader, optimizer, criterion, device):
    model.train()  # 设置为训练模式
    running_loss = 0.0
    for inputs, labels in trainloader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()  # 清除之前的梯度

        outputs = model(inputs)  # 前向传播
        loss = criterion(outputs, labels)  # 计算损失

        loss.backward()  # 反向传播
        optimizer.step()  # 更新权重

        running_loss += loss.item()  # 累计损失

    return running_loss / len(trainloader)  # 返回平均损失
