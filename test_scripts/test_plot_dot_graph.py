# 测试用于绘制计算图的方法

import _setup_path
import datetime
import numpy as np
from dezero import Variable  # core_simple和core都可以
from dezero.utils import _dot_var, _dot_func, plot_dot_graph
from test_scripts.calculate_gradient_of_benchmark_functions import goldstein

print("-----_dot_var-----")
x = Variable(np.random.randn(2, 3))
x.name = 'x'
print(_dot_var(x))  # 3236249248704 [label="x", color=orange, style=filled]
print(_dot_var(x, verbose=True)) # 3236249248704 [label="x: (2, 3) float64", color=orange, style=filled]

print("-----_dot_func_-----")
x0 = Variable(np.array(1.0))
x1 = Variable(np.array(1.0))
y = x0 + x1
txt = _dot_func(y.creator)

# 3236249249040 [label="Add", color=lightblue, style=filled, shape=box]
# 3236249156368 -> 3236249249040
# 3236249156688 -> 3236249249040
# 3236249249040 -> 3236249066096
print(txt)

print("-----plot_dot_graph-----")
x = Variable(np.array(1.0))
y = Variable(np.array(1.0))
z = goldstein(x, y)
z.backward()

x.name = 'x'
y.name = 'y'
z.name = 'z'

now = datetime.datetime.now()
timeStr = now.strftime("%Y-%m-%d-%H-%M-%S")
fileName = f'test_scripts\\goldstein_{timeStr}.png'
plot_dot_graph(z, verbose=False, to_file=fileName)
