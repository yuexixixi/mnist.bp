import struct
import numpy as np
import os, gzip, shutil
def load_images(path):
    with open(path, "rb") as f:
        magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
        data = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, rows * cols)
    return data.copy()

def load_labels(path):
    with open(path, "rb") as f:
        magic, num = struct.unpack(">II", f.read(8))
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.copy()
 #数据准备
SAVE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "mnist")
FILES = {
    "train-images-idx3-ubyte.gz": "train-images-idx3-ubyte",
    "train-labels-idx1-ubyte.gz": "train-labels-idx1-ubyte",
    "t10k-images-idx3-ubyte.gz":  "t10k-images-idx3-ubyte",
    "t10k-labels-idx1-ubyte.gz":  "t10k-labels-idx1-ubyte",
}
def ensure_data():
    os.makedirs(SAVE, exist_ok=True)
    for gz, out in FILES.items():
        gzp, out_path = os.path.join(SAVE, gz), os.path.join(SAVE, out)
        if not os.path.exists(gzp):
            raise SystemExit(f"缺少 {gz}\n请把四个 .gz 放到：{SAVE}")
        if not os.path.exists(out_path):
            print("解压", gz)
            with gzip.open(gzp, "rb") as fi, open(out_path, "wb") as fo:
                shutil.copyfileobj(fi, fo)
    return SAVE
DATA = ensure_data()
X_train = load_images(os.path.join(DATA, "train-images-idx3-ubyte"))
y_train = load_labels(os.path.join(DATA, "train-labels-idx1-ubyte"))
X_test  = load_images(os.path.join(DATA, "t10k-images-idx3-ubyte"))
y_test  = load_labels(os.path.join(DATA, "t10k-labels-idx1-ubyte"))
# 1网络结构
input_size = 784
hidden_size = 128
output_size = 10
# 初始化权重和偏置
np.random.seed(42)
W1 = np.random.randn(input_size,hidden_size)*np.sqrt(2/input_size)
b1 = np.zeros(hidden_size)
W2 = np.random.randn(hidden_size,output_size)*np.sqrt(2/hidden_size)
b2 = np.zeros(output_size)
# 定义函数
batch_size = 120
epochs= 10
learning_rate = 0.1
n = 60000
def softmax(x):
    x = x - np.max(x, axis=1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=1, keepdims=True)

# 引入独热编码one_hot_encode生成行号，再标上1
def one_hot_encode(labels, num_classes=10):
    one_hot = np.zeros((labels.size, num_classes))
    one_hot[np.arange(labels.size), labels] = 1
    return one_hot
one_hot_encoded = one_hot_encode(y_train)
m = one_hot_encoded[:n]
# 取训练集里的一个批次的图片除以初始图片像素的最大值255进行归一化处理
X_train_normalized = X_train[:n] / 255.0
X_test_normalized = X_test / 255.0
# 归一化结果验证normalization
print("归一化完成，最大值为:\n", X_train_normalized.max())
print("归一化完成，最大值为:\n", X_test_normalized.max())
# 每个轮次前打乱数据shuffle
for epoch in range(epochs):
    permutation = np.random.permutation(n)
    X_shuffled = X_train_normalized[permutation]
    y_shuffled = m[permutation]
# 内层循环
    for i in range(0, n, batch_size):
        # 小批次batch
        X_batch = X_shuffled[i:i+batch_size]
        y_batch = y_shuffled[i:i+batch_size]
        # 前向传播
        z1 = X_batch @ W1 + b1  # (batch_size,784) (784,128) = (batch_size,128)
        x2 = np.maximum(0, z1)  # (batch_size,128)
        z2 = x2 @ W2 + b2  # (batch_size,128) (128,10) = (batch_size,10)
        # 转成概率
        z3 = softmax(z2)  # (batch_size,10)
        # 算损失
        loss = -np.sum(y_batch * np.log(z3 + 1e-15)) / batch_size
        if i %(100*batch_size) == 0:
            print(f"Epoch{epoch+1},进度{i}/{n},当前batch_loss:{loss:.4f}")
        # 反向传播
        dz2 = (z3 - y_batch) / batch_size  # (batch_size,10)
        dw2 = x2.T @ dz2  # (128,batch_size) (batch_size,10) = (128,10)
        db2 = np.sum(dz2, axis=0, keepdims=True)  # 把所有列的误差相加变成一行
        dz1 = (dz2 @ W2.T) * (z1 > 0)  # (batch_size,10）（10，128） = （batch_size,128)
        dw1 = X_batch.T @ dz1  # (784,batch_size)(batch_size,128) = （784,128)
        db1 = np.sum(dz1, axis=0, keepdims=True)  # 同95
        # 梯度下降 更新参数
        W1 = W1 - learning_rate * dw1
        b1 = b1 - learning_rate * db1
        W2 = W2 - learning_rate * dw2
        b2 = b2 - learning_rate * db2
print("训练完成\n")
# 训练集
z1_train = X_train_normalized@W1 + b1
x2_train = np.maximum(0,z1_train)
z2_train = (x2_train@W2+b2)
z3_train = softmax(z2_train)
# 测试集
z1_test = X_test_normalized@W1+b1
x2_test = np.maximum(0,z1_test)
z2_test = (x2_test@W2+b2)
z3_test = softmax(z2_test)
# 计算准确率
pd_train = np.argmax(z3_train, axis=1)
pd_test = np.argmax(z3_test,axis = 1)
acc_train = np.mean(pd_train == y_train)
acc_test = np.mean(pd_test == y_test)
print(f"\n训练准确率:{acc_train*100:.2f}%,测试准确率:{acc_test*100:.2f}%")
