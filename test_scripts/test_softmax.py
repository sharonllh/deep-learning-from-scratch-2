# 测试dezero.functions中的softmax和softmax_cross_entropy函数

import _setup_path
import numpy as np
from dezero import Variable, as_variable # core
from dezero.models import MLP
import dezero.functions as F

# 只有一个样本数据时的softmax函数
def softmax1d(x):
    x = as_variable(x)
    y = F.exp(x)
    sum_y = F.sum(y)
    return y / sum_y

# 创建神经网络，包含两个全连接层，第1个输出大小为10，第2个输出大小为3
model = MLP((10, 3))

# 输入数据的维度为2，将数据分为3类
x = np.array([[0.2, -0.4]])
y = model(x)
print(y) # variable([[ 0.49297723 -0.06174523  0.02908761]])

# 调用softmax函数
print("softmax1d:")
p = softmax1d(y)
print(p) # variable([[0.45391316 0.26065128 0.28543556]])

print("softmax_simple:")
p = F.softmax_simple(y)
print(p) # 输出同上

print("softmax:")
p = F.softmax(y)
print(p) # 输出同上

# 调用softmax_cross_entropy函数
x = np.array([[0.2, -0.4], [0.3, 0.5], [1.3, -3.2], [2.1, 0.3]])
t = np.array([2, 0, 1, 0])
y = model(x)

print("softmax_cross_entropy_simple:")
loss = F.softmax_cross_entropy_simple(y, t)
print(loss) # variable(1.1863057563453716)

print("softmax_cross_entropy:")
loss = F.softmax_cross_entropy(y, t)
print(loss) # 输出同上