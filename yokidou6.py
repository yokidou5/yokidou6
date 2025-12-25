import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from models.cnn import CNN
from utils import train, test
import params


def main():
    # 数据预处理
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    # 加载数据集
    trainset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    trainloader = DataLoader(trainset, batch_size=params.batch_size, shuffle=True)

    testset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    testloader = DataLoader(testset, batch_size=params.batch_size, shuffle=False)

    # 模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNN().to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=params.lr)

    # 训练和测试
    for epoch in range(params.num_epochs):
        train_loss = train.train_one_epoch(model, trainloader, optimizer, criterion, device)
        print(f"Epoch [{epoch + 1}/{params.num_epochs}], Loss: {train_loss:.4f}")

        if (epoch + 1) % params.test_interval == 0:
            test_accuracy = test.evaluate(model, testloader, device)
            print(f"Test Accuracy after epoch {epoch + 1}: {test_accuracy:.4f}")


if __name__ == '__main__':
    main()
