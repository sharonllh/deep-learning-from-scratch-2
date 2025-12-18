# 基于dezero，使用神经网络解决非线性回归问题（优化版3）——使用dezero.optimizers来更新权重
# 目标：对非线性数据集y = sin(2 * pi * x) + rand，训练神经网络，使预测值和实际值的均方误差最小

import _setup_path
import numpy as np
import matplotlib.pyplot as plt
from dezero import Variable
from dezero import optimizers
from dezero.models import MLP
import dezero.functions as F


# 数据集
np.random.seed(0)
x = np.random.rand(100, 1)
y = np.sin(2 * np.pi * x) + np.random.rand(100, 1)

# 超参数
lr = 0.2
max_iter = 10000
hidden_size = 10

# 创建模型
model = MLP((hidden_size, 1)) # 有两个Linear层，输出大小分别为hidden_size和1

# 创建优化器
# # optimizer = optimizers.SGD(lr)
# # optimizer.setup(model)
# optimizer = optimizers.SGD(lr).setup(model)
optimizer = optimizers.MomentumSGD(lr).setup(model)

# 神经网络的训练
for i in range(max_iter):
    y_pred = model(x)
    loss = F.mean_squared_error(y, y_pred)
    
    model.clear_grads()
    loss.backward()
    
    optimizer.update()
    
    if i % 1000 == 0:
        print(loss) # 最后输出：variable(0.07619374494842987)

# 绘制曲线
sorted_indices = np.argsort(x[:,0])
sorted_x = x[sorted_indices]
sorted_y = y[sorted_indices]
sorted_y_pred = y_pred.data[sorted_indices]

plt.plot(sorted_x, sorted_y, linestyle='none', marker='o', label='y')
plt.plot(sorted_x, sorted_y_pred, label='y_pred')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.show()