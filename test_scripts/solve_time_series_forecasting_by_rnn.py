# 使用RNN模型进行时间序列预测（基于历史时间序列数据，预测下一个时间步的数据）
# 目标：预测正弦波

import _setup_path
import os
import numpy as np
import matplotlib.pyplot as plt
from dezero import utils
from dezero.models import SimpleRNN
from dezero.datasets import SinCurve
from dezero import optimizers
from dezero import no_grad
import dezero.layers as L
import dezero.functions as F


# rnn = L.RNN(10)
# x = np.random.rand(1, 1)
# h = rnn(x)
# print(h.shape) # (1, 10)
# utils.plot_dot_graph(h, to_file='test_scripts/rnn1.png')

# h = rnn(np.random.rand(1, 1))
# print(h.shape) # (1, 10)
# utils.plot_dot_graph(h, to_file='test_scripts/rnn2.png')


# 加载正弦波数据集
# 共999个数据，每个数据是一个元组，第一个元素是输入数据，第二个元素是训练数据（标签）
# 训练数据是输入数据的下一个时间步的数据
train_set = SinCurve(train=True)
seqlen = len(train_set)

# print(len(train_set)) # 999
# print(train_set[0]) # (array([0.02510928]), array([-0.02692432]))
# print(train_set[1]) # (array([-0.02692432]), array([0.01866717]))
# print(train_set[2]) # (array([0.01866717]), array([0.02823131]))

# xs = [example[0] for example in train_set]
# ts = [example[1] for example in train_set]
# plt.plot(np.arange(len(xs)), xs, label='xs')
# plt.plot(np.arange(len(ts)), ts, label='ts')
# plt.legend()
# plt.show() # 两条曲线几乎重叠，ts是xs下一个时间步的数据

# 设置超参数
max_epoch = 100
hidden_size = 100
bptt_length = 30 # BPTT：Backpropagation Through Time，基于时间的反向传播，即在一系列的输入数据组成的计算图上继续宁的反向传播

# 创建模型和优化器
model = SimpleRNN(hidden_size, 1)
optimizer = optimizers.Adam().setup(model)

file_name = 'test_scripts/rnn.npz'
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
        
        for x, t in train_set:
            # print(x) # [-0.03585612]
            # print(t) # [-0.03647381]
            x = x.reshape(1, 1)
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
        print('epoch %d | loss %f' % (epoch+1, avg_loss)) # 最后输出：epoch 100 | loss 0.001960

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
        # print(y.data) # [[1.03734081]]
        pred_list.append(float(y.data[0][0]))

plt.plot(np.arange(len(xs)), xs, label='y=cos(x)')
plt.plot(np.arange(len(xs)), pred_list, label='predict')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.show()