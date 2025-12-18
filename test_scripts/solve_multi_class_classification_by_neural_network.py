# 基于dezero，使用神经网络解决多分类问题（原始版本）
# 目标：将螺旋数据集进行分类，总共有3类

import _setup_path
import math
import numpy as np
import matplotlib.pyplot as plt
import dezero # core
from dezero.models import MLP
from dezero import optimizers
import dezero.functions as F


# 设置超参数
max_epoch = 300 # 使用完所有数据为1轮（1个epoch）
batch_size = 30 # 一次处理30个数据
hidden_size = 10
lr = 1.0

# 读入数据集
# x, t = dezero.datasets.get_spiral(train=True)
train_set = dezero.datasets.Spiral(train=True)
# print(len(train_set), train_set[0]) # 300 (array([-0.13981389, -0.00721657], dtype=float32), np.int32(1))

# 创建模型和优化器
model = MLP((hidden_size, 3))
optimizer = optimizers.SGD(lr).setup(model)

# data_size = len(x)
data_size = len(train_set)
max_iter = math.ceil(data_size / batch_size)

# 数据集会被使用300轮，在每一轮中，每次处理30个数据，共处理10次
for epoch in range(max_epoch):
    # 数据集索引重排
    index = np.random.permutation(data_size)
    sum_loss = 0
    
    for i in range(max_iter):
        # 创建小批量数据
        batch_index = index[i * batch_size : (i+1) * batch_size]
        # batch_x = x[batch_index]
        # batch_t = t[batch_index]
        batch = [train_set[i] for i in batch_index]
        batch_x = np.array([example[0] for example in batch])
        batch_t = np.array([example[1] for example in batch])
        
        # 计算梯度，更新参数
        y = model(batch_x)
        loss = F.softmax_cross_entropy(y, batch_t)
        
        model.clear_grads()
        loss.backward()
        
        optimizer.update()
        
        # 更新损失
        sum_loss += float(loss.data) * len(batch_t)
    
    # 输出每轮的训练情况
    avg_loss = sum_loss / data_size
    print('epoch %d, loss %.2f' % (epoch + 1, avg_loss)) # 最后输出：epoch 300, loss 0.13


# 可视化决策边界
# 生成网格点
x0, x1 = np.meshgrid(
    np.arange(-1, 1.01, 0.01),
    np.arange(-1, 1.01, 0.01)
)

# 把网格展平为N×2数组，适配模型输入
X = np.c_[x0.ravel(), x1.ravel()]
# print(X.shape) # (40401, 2)
# print(X[100]) # [ 8.8817842e-16 -1.0000000e+00]

# 预测每个网格点的类别
Y = F.softmax(model(X)).data
# print(Y.shape) # (40401, 3)
# print(Y[100]) # [9.98284199e-01 1.50106816e-09 1.71579977e-03]

y = np.argmax(Y, axis=1)
# print(y.shape) # (40401,)
# print(y[100]) # 0

# 重塑为网格形状
y = y.reshape(x0.shape)

# 绘制决策区域
plt.contourf(
    x0, x1, y,
    alpha=0.3, # 透明度
    cmap=plt.cm.Spectral, # 配色方案
    levels=[-0.5, 0.5, 1.5, 2.5] # 类别分割边界，把y的取值范围切成多个区间（-0.5~0.5, 0.5~1.5, 1.5~2.5），每个区间填充一种颜色
)

# 绘制边界线
plt.contour(
    x0, x1, y,
    colors='k', # 黑色边界线
    linewidths=1, # 线宽
    levels=[-0.5, 0.5, 1.5, 2.5]
)

# 叠加原始数据点
# x_0 = x[t == 0]
# x_1 = x[t == 1]
# x_2 = x[t == 2]
x_0 = np.array([item[0] for item in train_set if item[1] == 0])
x_1 = np.array([item[0] for item in train_set if item[1] == 1])
x_2 = np.array([item[0] for item in train_set if item[1] == 2])
plt.plot(x_0[:,0], x_0[:,1], linestyle='none', marker='o')
plt.plot(x_1[:,0], x_1[:,1], linestyle='none', marker='x')
plt.plot(x_2[:,0], x_2[:,1], linestyle='none', marker='^')

# 显示图像
plt.xlabel('x0', fontsize=12)
plt.ylabel('x1', fontsize=12)
plt.show()
    