# 基于dezero，使用神经网络解决多分类问题（优化版2）——使用MNIST数据集
# 目标：将MNIST数据集进行分类，总共有10类（数字0~9）

import _setup_path
import time
import os
import numpy as np
import matplotlib.pyplot as plt
import dezero # core
from dezero.dataloaders import DataLoader
from dezero.models import MLP
from dezero import optimizers
from dezero import datasets
import dezero.functions as F

# 是否对神经网络进行优化
optimize_enable = True

# 设置超参数
max_epoch = 5
batch_size = 100
hidden_size = 1000

# 加载MNIST数据集
train_set = datasets.MNIST(train=True)
test_set = datasets.MNIST(train=False)

# 创建DataLoader
train_loader = DataLoader(train_set, batch_size, shuffle=True)
test_loader = DataLoader(test_set, batch_size, shuffle=False)

# 创建神经网络的模型
if not optimize_enable:
    model = MLP((hidden_size, 10))
else:
    model = MLP((hidden_size, hidden_size, 10), activation=F.relu) # 优化1：神经网络由两层变为三层，激活函数变为ReLU

# 创建优化器
if not optimize_enable:
    optimizer = optimizers.SGD().setup(model)
else:
    optimizer = optimizers.Adam().setup(model) # 优化2：优化方法从SGD改为Adam

# 从外部文件加载参数
file_name = 'test_scripts/mnist_mlp.npz'
if os.path.exists(file_name):
    model.load_weights(file_name)
    print('神经网络的参数已加载')

# 是否使用GPU模式
if dezero.cuda.gpu_enable:
    train_loader.to_gpu()
    test_loader.to_gpu()
    model.to_gpu()
    print('使用GPU模式')

# 保存每一轮训练的平均损失和识别精确度
train_loss = []
train_acc = []
test_loss = []
test_acc = []

# 进行5轮训练
for epoch in range(max_epoch):
    start = time.time()
    sum_loss = 0
    sum_acc = 0
    
    # 每次取小批量的训练数据
    for x, t in train_loader:
        # 正向传播计算损失
        y = model(x)
        loss = F.softmax_cross_entropy(y, t)
        acc = F.accuracy(y, t)
        
        # 反向传播计算梯度
        model.clear_grads()
        loss.backward()
        
        # 更新神经网络的参数
        optimizer.update()
        
        # 更新损失和识别精确度
        sum_loss += float(loss.data) * len(t)
        sum_acc += float(acc.data) * len(t)
    
    elapsed_time = time.time() - start
    avg_loss = sum_loss / len(train_set)
    avg_acc = sum_acc / len(train_set)
    train_loss.append(avg_loss)
    train_acc.append(avg_acc)
    print('epoch: {}, train loss: {:.4f}, accuracy: {:.4f}, time: {:.4f}[sec]'.format(epoch+1, avg_loss, avg_acc, elapsed_time))
    # 最后输出（optimize_enable=False, dezero.cuda.gpu_enable=True）：epoch: 5, train loss: 0.6340, accuracy: 0.8547, time: 4.0782[sec]
    # 最后输出（optimize_enable=True, dezero.cuda.gpu_enable=True）：epoch: 5, train loss: 0.0286, accuracy: 0.9906, time: 8.6220[sec]
    # 最后输出（optimize_enable=True, dezero.cuda.gpu_enable=False）: epoch: 5, train loss: 0.0276, accuracy: 0.9908, time: 30.2596[sec]
    
    sum_loss = 0
    sum_acc = 0
    
    # 每次取小批量的测试数据
    for x, t in test_loader:
        # 只需要正向传播计算损失，不需要反向传播计算梯度
        with dezero.no_grad():
            y = model(x)
            loss = F.softmax_cross_entropy(y, t)
            acc = F.accuracy(y, t)
            
            sum_loss += float(loss.data) * len(t)
            sum_acc += float(acc.data) * len(t)
    
    avg_loss = sum_loss / len(test_set)
    avg_acc = sum_acc / len(test_set)
    test_loss.append(avg_loss)
    test_acc.append(avg_acc)
    print('epoch: {}, test loss: {:.4f}, accuracy: {:.4f}'.format(epoch+1, avg_loss, avg_acc))
    # 最后输出（optimize_enable=False, dezero.cuda.gpu_enable=True）：epoch: 5, test loss: 0.5765, accuracy: 0.8695
    # 最后输出（optimize_enable=True, dezero.cuda.gpu_enable=True）：epoch: 5, test loss: 0.0825, accuracy: 0.9782


# 将神经网络的参数保存到外部文件中
model.save_weights(file_name)
print('神经网络的参数已保存')

# 绘制损失和识别精确度的曲线
fig, (ax1, ax2) = plt.subplots(1, 2)
epochs = np.arange(max_epoch)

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

plt.show()