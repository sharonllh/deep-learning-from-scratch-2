# 使用LSTM模型进行时间序列预测（优化版：使用LSTM层）
# 目标：预测正弦波

import _setup_path
import os
import numpy as np
import matplotlib.pyplot as plt
from dezero import utils
from dezero.models import BetterRNN
from dezero.datasets import SinCurve
from dezero.dataloaders import SeqDataLoader
from dezero import optimizers
from dezero import no_grad
import dezero.layers as L
import dezero.functions as F


# 设置超参数
max_epoch = 100
hidden_size = 100
bptt_length = 30 # BPTT：Backpropagation Through Time，基于时间的反向传播，即在一系列的输入数据组成的计算图上继续宁的反向传播
batch_size = 30

# 加载正弦波数据集
# 共999个数据，每个数据是一个元组，第一个元素是输入数据，第二个元素是训练数据（标签）
# 训练数据是输入数据的下一个时间步的数据
train_set = SinCurve(train=True)
seqlen = len(train_set)

# 创建数据加载器
dataloader = SeqDataLoader(train_set, batch_size=batch_size)

# 创建模型和优化器
model = BetterRNN(hidden_size, 1)
optimizer = optimizers.Adam().setup(model)

file_name = 'test_scripts/lstm.npz'
if os.path.exists(file_name):
    # 从外部文件加载参数
    model.load_weights(file_name)
    print('神经网络的参数已加载')
else:
    # 训练模型
    for epoch in range(max_epoch):
        model.reset_state()
        loss = 0
        count = 0
        
        for x, t in dataloader:
            y = model(x)
            loss += F.mean_squared_error(y, t)
            count += 1
            
            # 数据每流转30次，进行反向传播
            if count % bptt_length == 0 or count == seqlen:
                model.clear_grads()
                loss.backward()
                loss.unchain_backward() # 从loss开始回溯，切断所有变量的连接，包括RNN隐藏状态的连接
                optimizer.update()
        
        avg_loss = float(loss.data) / count
        print('epoch %d | loss %f' % (epoch+1, avg_loss)) # 最后输出：epoch 100 | loss 0.007194

    # 将神经网络的参数保存到外部文件中
    model.save_weights(file_name)
    print('神经网络的参数已保存')

# 使用训练后的模型来预测余弦波
xs = np.cos(np.linspace(0, 4*np.pi, 1000))
model.reset_state()
pred_list = []

with no_grad():
    for x in xs:
        x = np.array(x).reshape(1, 1)
        y = model(x)
        pred_list.append(float(y.data[0][0]))

plt.plot(np.arange(len(xs)), xs, label='y=cos(x)')
plt.plot(np.arange(len(xs)), pred_list, label='predict')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.show() # 比SimpleRNN的结果精度更高