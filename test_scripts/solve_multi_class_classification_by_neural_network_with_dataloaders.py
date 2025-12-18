# 基于dezero，使用神经网络解决多分类问题（优化版1）——使用DataLoader类取出小批量数据，使用accuracy函数计算识别精度
# 目标：将螺旋数据集进行分类，总共有3类

import _setup_path
import math
import numpy as np
import matplotlib.pyplot as plt
import dezero # core
from dezero.models import MLP
from dezero import optimizers
from dezero import DataLoader
import dezero.functions as F


# 设置超参数
max_epoch = 300 # 使用完所有数据为1轮（1个epoch）
batch_size = 30 # 一次处理30个数据
hidden_size = 10
lr = 1.0

# 读入数据集
train_set = dezero.datasets.Spiral(train=True)
test_set = dezero.datasets.Spiral(train=False)

# 创建DataLoader
train_loader = DataLoader(train_set, batch_size, shuffle=True)
test_loader = DataLoader(test_set, batch_size, shuffle=False)

# 创建模型和优化器
model = MLP((hidden_size, 3))
optimizer = optimizers.SGD(lr).setup(model)

# 保留每一轮的平均损失和识别精度，绘制曲线用
train_loss = []
train_acc = []
test_loss = []
test_acc = []

# 数据集会被使用300轮，在每一轮中，每次处理30个数据，共处理10次
for epoch in range(max_epoch):
    sum_loss = 0
    sum_acc = 0
    
    # 获取用于训练的小批量数据
    for x, t in train_loader:        
        # 计算梯度，更新参数
        y = model(x)
        loss = F.softmax_cross_entropy(y, t)        
        acc = F.accuracy(y, t) # 训练数据的识别精度
        
        model.clear_grads()
        loss.backward()
        
        optimizer.update()
        
        # 更新损失和识别精度
        sum_loss += float(loss.data) * len(t)
        sum_acc += float(acc.data) * len(t)
    
    # 输出每轮的训练情况
    avg_loss = sum_loss / len(train_set)
    avg_acc = sum_acc / len(train_set)
    train_loss.append(avg_loss)
    train_acc.append(avg_acc)
    print('epoch %d, train loss %.2f, accuracy: %.4f' % (epoch + 1, avg_loss, avg_acc)) # 最后输出：epoch 300, train loss 0.11, accuracy: 0.9667

    # 用测试数据计算损失和识别精度
    sum_loss = 0
    sum_acc = 0

    # 使用无梯度模式
    with dezero.no_grad():
        # 获取用于测试的小批量数据
        for x, t in test_loader:
            y = model(x)
            loss = F.softmax_cross_entropy(y, t)
            acc = F.accuracy(y, t) # 训练数据的识别精度
            
            sum_loss += float(loss.data) * len(t)
            sum_acc += float(acc.data) * len(t)

    avg_loss = sum_loss / len(test_set)
    avg_acc = sum_acc / len(test_set)
    test_loss.append(avg_loss)
    test_acc.append(avg_acc)
    print('test loss %.2f, accuracy: %.4f' % (avg_loss, avg_acc)) # 最后输出：test loss 0.15, accuracy: 0.9
    
# 绘制损失和识别精度的曲线
epochs = np.arange(max_epoch)
fig, (ax1, ax2) = plt.subplots(1, 2)

ax1.plot(epochs, train_loss, label='train')
ax1.plot(epochs, test_loss, label='test')
ax1.set_xlabel('epoch')
ax1.set_ylabel('loss')
ax1.legend()

ax2.plot(epochs, train_acc, label='train')
ax2.plot(epochs, test_acc, label='test')
ax2.set_xlabel('epoch')
ax2.set_ylabel('accuracy')
ax2.legend()

plt.show() # 训练数据和测试数据的损失和识别精度相差很小，说明模型没有过拟合