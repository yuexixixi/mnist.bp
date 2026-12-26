import torch
import os
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets
print("正在加载数据，请稍后...")
BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(BASE, "data")
train_dataset = datasets.MNIST(root=ROOT,train=True,download=False)
test_dataset = datasets.MNIST(root=ROOT,train=False,download=False)
torch.manual_seed(42)
# 因为固定随机种子 所以每次跑到数都一样 否则数对不上
epochs = 100
# -1 是让 PyTorch 自己算那一维 原始形状(batch大小 通道数 高 宽）
X_train = train_dataset.data.float().view(-1,784) /255.0  #归一化:把输入值、隐藏层的输出、loss和梯度都减小
print(X_train.mean(),X_train.std()) #换数据必须重新算
X_train = (X_train - 0.1307) / 0.3081  #标准化：让784个维度波动幅度差不多 均值为0 标准差为1
y_train = train_dataset.targets  #targets:labels（前者范围大）
X_test = test_dataset.data.float().view(-1,784) /255.0  #归一化:把输入值、隐藏层的输出、loss和梯度都减小
X_test = (X_test - 0.1307) / 0.3081  #标准化：让784个维度波动幅度差不多 均值为0 标准差为1
y_test = test_dataset.targets  #targets:labels（前者范围大）
model = nn.Sequential(
    nn.Linear(784,128),
    nn.ReLU(),
    nn.Linear(128,10)
)
criterion = nn.CrossEntropyLoss()
opt = optim.SGD(model.parameters(), lr=0.1)
# lr 太大，loss 会震荡甚至变成 nan；太小，降得慢但稳。 0.1 对全批量 SGD 来说偏大
for epoch in range(epochs):
    out_train = model(X_train)
    # 把数据过一次网络
    opt.zero_grad()  # 清掉上一轮梯度覆盖原始梯度
    loss = criterion(out_train, y_train)  # 转化成概率再算loss
    loss.backward()  # 把每个权重和偏置的梯度算出来
    opt.step()  # 参数更新
    with torch.no_grad():
        #张量运算要不要建图(x->y->z)
        out_train_eval = model(X_train)
        acc_train = (out_train_eval.argmax(dim=1) == y_train).float().mean()
        out_test = model(X_test)
        acc_test = (out_test.argmax(dim=1) == y_test).float().mean()
        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"Epoch {epoch+1}，进度{epoch+1}/{epochs},loss:{loss.item():.4f},训练集准确率:{acc_train*100:.4f}%，测试集准确率:{acc_test*100:.4f}%")
# 全量版：一轮更新 1 次，100 轮共 100 次
# 切批版：60000 张分 500 批，一轮更新 500 次