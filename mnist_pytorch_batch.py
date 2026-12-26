import torch
import os
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
if __name__ == "__main__":
    #因为加了保护 所以子进程开始运行不会再开子进程 否则子进程过多程序会崩
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    # Compose组合转化成张量和归一化
    # Normalize只处理张量
    # .data 绕过 __getitem__ 切batch,transform才生效
    print("正在加载数据，请稍后...")
    # 训练打乱，是为了让每批里各类样本的分布相近，这样算出来的梯度才接近真实梯度。
    BASE = os.path.dirname(os.path.abspath(__file__))
    ROOT = os.path.join(BASE, "data")
    train_dataset = datasets.MNIST(root=ROOT, train=True, download=False, transform=transform)
    test_dataset = datasets.MNIST(root=ROOT, train=False, download=False, transform=transform)
    train_load = DataLoader(train_dataset, batch_size=120, shuffle=True,num_workers=2)
    test_load = DataLoader(test_dataset, batch_size=1000, shuffle=False,num_workers=2)
    # 开两个子进程读文件和做 transform（ToTensor、Normalize）784字节2个进程就够 再多开也没用
    # 测试不更新参数，批次大小不影响学习，只影响循环了几次。训练要小批次，是因为需要多次更新
    epochs = 100
    torch.manual_seed(42)
    model = nn.Sequential(
        nn.Linear(784, 128),
        nn.ReLU(),
        nn.Linear(128, 10)
    )
    criterion = nn.CrossEntropyLoss()
    opt = optim.SGD(model.parameters(), lr=0.1)
    for epoch in range(epochs):
        for X_batch, y_batch in train_load:
            X_batch = X_batch.view(-1, 784)
            out_train = model(X_batch)
            opt.zero_grad()
            loss = criterion(out_train, y_batch)
            loss.backward()
            opt.step()
        correct, total = 0, 0
        # 不清零的话 total 会变成 70000，分母变了，acc_test 就成了加权平均，不是测试集准确率
        # 评估是把所有样本跑一遍再统计，顺序不影响结果
        with torch.no_grad():
            for X_batch, y_batch in train_load:
                X_batch = X_batch.view(-1, 784)
                out_train = model(X_batch)
                pre = out_train.argmax(dim=1)
                correct = correct + (pre == y_batch).sum().item()
                total = total + y_batch.size(0)
        acc_train = correct / total
        correct,total = 0,0
        with torch.no_grad():
            for X_batch, y_batch in test_load:
                X_batch = X_batch.view(-1, 784)
                out_test = model(X_batch)
                pre = out_test.argmax(dim=1)
                correct = correct + (pre == y_batch).sum().item() #先转成0维张量再转成数
                total = total + y_batch.size(0)
        acc_test = correct / total
        if epoch % 10 == 0 or epoch == epochs - 1:
            print(
                f"Epoch{epoch + 1}/{epochs},loss:{loss.item():.4f},训练集准确率:{acc_train * 100:.2f}%，测试集准确率:{acc_test * 100:.2f}%")

