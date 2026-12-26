# MNIST 手写数字识别（NumPy 手写 BP + PyTorch）

用 NumPy 从零实现两层 BP 神经网络完成 MNIST 手写数字识别，并用 PyTorch 以全批量 / 小批量两种方式复现对比。

## 文件

| 文件 | 说明 |
|---|---|
| `mnist_numpy.py` | 纯 NumPy：手写前向、反向传播、SGD，batch=120，10 轮 |
| `mnist_pytorch_all.py` | PyTorch 全批量版本（一轮更新 1 次） |
| `mnist_pytorch_batch.py` | PyTorch 小批量版本（DataLoader，batch=120，一轮更新 500 次） |

## 运行

```bash
conda activate pytorch_env
python mnist_numpy.py
python mnist_pytorch_all.py
python mnist_pytorch_batch.py
