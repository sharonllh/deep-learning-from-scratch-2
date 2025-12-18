# 基于dezero，使用神经网络解决非线性回归问题（原始版本）
# 目标：对非线性数据集y = sin(2 * pi * x) + rand，训练神经网络，使预测值和实际值的均方误差最小

import _setup_path
import numpy as np
import matplotlib.pyplot as plt
from dezero import Variable # core
import dezero.functions as F


# 非线性数据集
np.random.seed(0)
x = np.random.rand(100, 1)
y = np.sin(2 * np.pi * x) + np.random.rand(100, 1)

# 权重的初始化
I, H, O = 1, 10, 1 # I: 输入层维度, H: 隐藏层维度, O: 输出层维度
W1 = Variable(0.01 * np.random.randn(I, H))
b1 = Variable(np.zeros(H))
W2 = Variable(0.01 * np.random.randn(H, O))
b2 = Variable(np.zeros(O))

# 神经网络的推理
def predict(x):
    y = F.linear(x, W1, b1)
    y = F.sigmoid(y)
    y = F.linear(y, W2, b2)
    return y

# 神经网络的训练：用梯度下降法，求解使损失函数最小的权重
lr = 0.2
iters = 10000

for i in range(iters):
    y_pred = predict(x)
    loss = F.mean_squared_error(y, y_pred)
    
    W1.clear_grad()
    b1.clear_grad()
    W2.clear_grad()
    b2.clear_grad()
    loss.backward()
    
    W1.data -= lr * W1.grad.data
    b1.data -= lr * b1.grad.data
    W2.data -= lr * W2.grad.data
    b2.data -= lr * b2.grad.data
    
    # 每隔1000次输出一次信息
    if i % 1000 == 0:
        print(loss) # 最后一次输出：variable(0.07722132399559316)


# 绘制曲线
sorted_indices = np.argsort(x[:, 0]) # 将x, y, y_pred按照x从小到大排序
x_sorted = x[sorted_indices]
y_sorted = y[sorted_indices]
y_pred_sorted = y_pred.data[sorted_indices]

plt.plot(x_sorted, y_sorted, linestyle='none', marker='o', label='y')
plt.plot(x_sorted, y_pred_sorted, label='y_pred')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.show()