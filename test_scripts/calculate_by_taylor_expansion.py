# 用泰勒展开计算sin(x)

import _setup_path
import math
import datetime
import numpy as np
from dezero import Variable  # core_simple
from dezero.functions_simple import sin
from dezero.utils import plot_dot_graph


# 基于泰勒展开计算sin(x)
def my_sin(x, threshold=1e-4):
    y = 0
    for i in range(10000):
        c = (-1)**i / math.factorial(2*i + 1)
        t = c * x**(2*i + 1)
        y += t
        if abs(t.data) < threshold:
            break

    return y


print("-----sin函数-----")
x = Variable(np.array(np.pi/4))
y = sin(x)
y.backward()
print(y.data, x.grad)  # 0.7071067811865476 0.7071067811865476

print("-----泰勒展开计算sin函数----")
x = Variable(np.array(np.pi/4))
y = my_sin(x)
y.backward()
print(y.data, x.grad)  # 0.7071064695751781 0.7071032148228457

now = datetime.datetime.now()
timeStr = now.strftime("%Y-%m-%d-%H-%M-%S")
fileName = f'test_scripts\\my_sin_{timeStr}.png'
print(f"计算图的可视化：{fileName}")
plot_dot_graph(y, verbose=False, to_file=fileName)
