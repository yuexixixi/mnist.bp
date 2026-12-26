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

## 结果（固定随机种子 42）
```
| 版本 | 训练准确率 | 测试准确率 |
|---|---:|---:|
| NumPy 手写 BP（batch=120，10 轮） | 97.83% | 97.14% |
| PyTorch 全批量（100 轮） | 90.70% | 91.25% |
| PyTorch 小批量（batch=120，100 轮） | 100.00% | 98.04% |

小批量每轮 500 次参数更新，全批量每轮 1 次——数据一样、轮数一样，更新次数多 500 倍，准确率差 7 个点。
