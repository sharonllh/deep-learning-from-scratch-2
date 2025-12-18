# 基于dezero，使用神经网络解决非线性回归问题（优化版1）——使用dezero.layers来管理权重
# 目标：对非线性数据集y = sin(2 * pi * x) + rand，训练神经网络，使预测值和实际值的均方误差最小

import _setup_path
import numpy as np
import matplotlib.pyplot as plt
from dezero import Variable
import dezero.functions as F
import dezero.layers as L


class TwoLayerNet(L.Layer):
    def __init__(self, hidden_size, out_size):
        super().__init__()
        self.l1 = L.Linear(hidden_size)
        self.l2 = L.Linear(out_size)
    
    def forward(self, x):
        y = self.l1(x)
        y = F.sigmoid(y)
        y = self.l2(y)
        return y


# 数据集
np.random.seed(0)
x = np.random.rand(100, 1)
y = np.sin(2 * np.pi * x) + np.random.rand(100, 1)

# 创建Linear层，此时会初始化权重
# l1 = L.Linear(10) # 指定输出大小
# l2 = L.Linear(1)

# 创建Layer层，其中嵌套了l1和l2，从而可以统一管理所有层的参数
# model = L.Layer()
# model.l1 = l1
# model.l2 = l2

# 创建TwoLayerNet，统一管理所有参数
net = TwoLayerNet(10, 1)

# 神经网络的推理
def predict(x):
    # # y = l1(x)
    # y = model.l1(x)
    
    # y = F.sigmoid(y)
    
    # # y = l2(y)
    # y = model.l2(y)
    # return y
    
    y = net.forward(x)
    return y

# 神经网络的训练
lr = 0.2
iters = 10000

for i in range(iters):
    y_pred = predict(x)
    loss = F.mean_squared_error(y, y_pred)
    
    # 重置权重的梯度
    # # l1.clear_grads()
    # # l2.clear_grads()
    # model.clear_grads()
    net.clear_grads()
    
    loss.backward()
    
    # 更新权重的值
    # # for l in [l1, l2]:
    # #     for p in l.params():
    # #         p.data -= lr * p.grad.data
    # for p in model.params():
    #     p.data -= lr * p.grad.data
    for p in net.params():
        p.data -= lr * p.grad.data
    
    # 每隔1000次输出一次信息
    if i % 1000 == 0:
        print(loss) # 最后输出：variable(0.07619374494842987)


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