# 基于dezero，使用神经网络解决非线性回归问题（优化版2）——使用dezero.models来管理权重
# 目标：对非线性数据集y = sin(2 * pi * x) + rand，训练神经网络，使预测值和实际值的均方误差最小

import _setup_path
import numpy as np
import matplotlib.pyplot as plt
from dezero import Variable, Model
import dezero.layers as L
import dezero.functions as F

# 创建数据集
np.random.seed(0)
x = np.random.rand(100, 1)
y = np.sin(2 * np.pi * x) + np.random.rand(100, 1)

# 定义模型
class TwoLayerNet(Model):
    def __init__(self, hidden_size, out_size):
        super().__init__()
        self.l1 = L.Linear(hidden_size)
        self.l2 = L.Linear(out_size)
        
    def forward(self, x):
        y = self.l1(x)
        y = F.sigmoid(y)
        y = self.l2(y)
        return y

model = TwoLayerNet(10, 1)

# 训练神经网络
lr = 0.2
iters = 10000

for i in range(iters):
    y_pred = model(x)
    loss = F.mean_squared_error(y, y_pred)
    
    model.clear_grads()
    loss.backward()
    
    for p in model.params():
        p.data -= lr * p.grad.data
    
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