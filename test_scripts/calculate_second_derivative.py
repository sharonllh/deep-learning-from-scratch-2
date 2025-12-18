# 基于dezero.core，计算二阶导数

import _setup_path
import numpy as np
from dezero import Variable  # core


def f(x):
    y = x ** 4 - 2 * x ** 2
    return y


x = Variable(np.array(2.0))
y = f(x)

# 一阶导数
y.backward(create_graph=True)
gx = x.grad
print('一阶导数：' + str(gx))  # 4x^3 - 4x -> variable(24.0)

# 二阶导数
# 计算二阶导数前，必须重置x的导数，否则结果会是一阶导数和二阶导数的和
x.clear_grad()
gx.backward(create_graph=True)
g2x = x.grad
print('二阶导数：' + str(g2x))  # 12x^2 - 4 -> variable(44.0)

# 三阶导数
x.clear_grad()
g2x.backward(create_graph=True)
g3x = x.grad
print('三阶导数：' + str(g3x))  # 24x -> variable(48.0)

# 四阶导数
x.clear_grad()
g3x.backward(create_graph=True)
g4x = x.grad
print('四阶导数：' + str(g4x))  # variable(24.0)

# 五阶导数
x.clear_grad()
g4x.backward(create_graph=True)
g5x = x.grad
print('五阶导数：' + str(g5x))  # variable(0.0)
